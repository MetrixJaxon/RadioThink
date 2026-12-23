"""Evaluate Open-Weight RF/General MLLMs strictly on Locked RadioThink Panels:
  - MERLIN (Official CVPR 2026 pretrained EMind + Qwen3-4B, kind='MERLIN')
  - MERLIN-AMC (LoRA fine-tuned MERLIN, kind='MERLIN_AMC')
  - Qwen3_4B_Text (Textualized IQ + [PHY] Zero-Shot Qwen3-4B-Instruct-2507, kind='QWEN3_TEXT')
"""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ext_common import (
    AMC_PYTHON_FILE,
    MERLIN_AMC_DELIVERY,
    MERLIN_BASE,
    ORDER_BINS,
    VP_DIR,
    apply_group_derotation_filter,
    atomic_json,
    binary_roc_auc_and_eer,
    evaluate_task1_arrays,
    macro_f1_score,
    measure_quasi_demod_recovery,
    r2_and_mae,
    safe_acc,
)
from iq_text_protocol import (
    build_task_instruction,
    parse_t1_response,
    parse_t3a_response,
    parse_t3b_response,
    parse_t5_response,
)


def _load_lowrank_cls():
    amc_py = Path(os.environ.get("EXT_AMC_PY", str(AMC_PYTHON_FILE)))
    tree = ast.parse(amc_py.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LowRank")
    ns = dict(torch=torch, nn=nn, F=F)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "amc_LowRank", "exec"), ns)
    return ns["LowRank"]


class MerlinWrapper:
    def __init__(self, kind: str, log_dir: Path):
        m_base = Path(os.environ.get("EXT_MERLIN_BASE", str(MERLIN_BASE)))
        amc_del = Path(os.environ.get("EXT_MERLIN_AMC_DELIVERY", str(MERLIN_AMC_DELIVERY)))
        sys.path.insert(0, str(m_base))
        import run_eval as official
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        official.R = log_dir
        official.R.mkdir(parents=True, exist_ok=True)
        self.model, _ = official.load_model()
        self.lm = self.model.lm.model
        self.tok = self.model.lm.tokenizer
        if kind == "MERLIN_AMC":
            for n, module in [("encoder", self.model.em_encoder), ("projector", self.model.projector)]:
                w = load_file(str(amc_del / f"{n}.safetensors"))
                module.load_state_dict(w, strict=True)
            LR = _load_lowrank_cls()
            for block in self.lm.model.layers:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(block.self_attn, name, LR(getattr(block.self_attn, name)))
            w_lora = load_file(str(amc_del / "lora.safetensors"))
            params = {"net." + n: p for n, p in self.model.named_parameters() if ".self_attn." in n and n.endswith((".a.weight", ".b.weight"))}
            assert set(w_lora) == set(params)
            with torch.no_grad():
                for name, p in params.items():
                    p.copy_(w_lora[name])
            self.tok = AutoTokenizer.from_pretrained(amc_del / "tokenizer", use_fast=False, local_files_only=True, trust_remote_code=False)
        self.model.eval().requires_grad_(False)
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.token_cache = {}

    def _encode_prompt(self, prompt: str, n_patches: int) -> List[int]:
        key = (prompt, n_patches)
        if key not in self.token_cache:
            span = "<IQ_START>" + ("<EM>" * n_patches) + "<IQ_END>"
            user = prompt.replace("<iq_data>", span) if "<iq_data>" in prompt else (span + "\n" + prompt)
            prefix = "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            self.token_cache[key] = self.tok.encode(prefix, add_special_tokens=False)
        return self.token_cache[key]

    @torch.inference_mode()
    def generate_batch(self, prompts: List[str], iqs_b2l: np.ndarray, max_new_tokens: int = 56, batch_size: int = 24) -> List[str]:
        n_patches = iqs_b2l.shape[2] // 8
        out_texts: List[str] = []
        for s0 in range(0, len(prompts), batch_size):
            pr_sub = prompts[s0 : s0 + batch_size]
            iq_sub = iqs_b2l[s0 : s0 + batch_size]
            toks = [self._encode_prompt(p, n_patches) for p in pr_sub]
            maxlen = max(len(t) for t in toks)
            ids = torch.tensor([[self.tok.pad_token_id] * (maxlen - len(t)) + t for t in toks], device="cuda", dtype=torch.long)
            mask = torch.arange(maxlen, device="cuda")[None] >= torch.tensor([maxlen - len(t) for t in toks], device="cuda")[:, None]
            raw_emb = self.lm.get_input_embeddings()(ids)
            x = torch.from_numpy(np.ascontiguousarray(iq_sub, dtype=np.float32)).cuda()
            with torch.autocast("cuda", enabled=False):
                scaled = (x / (x.abs().amax((1, 2), keepdim=True) + 1e-6)).clamp(-5.0, 5.0)
                patches = F.pad(scaled.reshape(len(x), 2, n_patches, 8).transpose(1, 2).reshape(len(x), n_patches, 16), (0, 0, 1, 0))
                pos = torch.arange(n_patches + 1, device="cuda").expand(len(x), -1)
                feats = self.model.em_encoder(patches, pos, list(torch.zeros_like(pos).unbind()))[:, 1:]
                z = self.model.projector(feats).to(self.lm.dtype)
                raw_emb = self.model._merge_text_em(ids, raw_emb, z, pos[:, 1:], list(range(len(pr_sub))))
            with torch.autocast("cuda", dtype=torch.float16):
                gen = self.lm.generate(
                    inputs_embeds=raw_emb.to(self.lm.dtype),
                    attention_mask=mask.long(),
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    use_cache=True,
                    eos_token_id=self.end,
                    pad_token_id=self.tok.pad_token_id,
                )
            for row in gen.tolist():
                toks_out = row[: row.index(self.end)] if self.end in row else row
                out_texts.append(self.tok.decode(toks_out, skip_special_tokens=True).strip())
        return out_texts


class QwenTextWrapper:
    def __init__(self):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.modeling_utils import no_init_weights

        w_dir = MERLIN_BASE / "weights"
        self.tok = AutoTokenizer.from_pretrained(w_dir / "merlin", use_fast=False, local_files_only=True, trust_remote_code=False)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.tok.padding_side = "left"
        cfg = AutoConfig.from_pretrained(w_dir / "Qwen3-4B-Instruct-2507", local_files_only=True)
        raw_w = torch.load(w_dir / "merlin/pytorch_model.bin", mmap=True, weights_only=True, map_location="cpu")
        lm_sd = {k[len("lm.model."):]: v for k, v in raw_w.items() if k.startswith("lm.model.")}
        cfg.vocab_size = lm_sd["model.embed_tokens.weight"].shape[0]
        with no_init_weights():
            self.lm = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16, attn_implementation="sdpa")
        self.lm.load_state_dict(lm_sd, strict=True, assign=True)
        del raw_w, lm_sd
        self.lm = self.lm.cuda().eval()
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>") or self.tok.eos_token_id

    @torch.inference_mode()
    def generate_batch(self, prompts: List[str], iqs_b2l: np.ndarray, max_new_tokens: int = 56, batch_size: int = 24) -> List[str]:
        out_texts: List[str] = []
        for s0 in range(0, len(prompts), batch_size):
            pr_sub = prompts[s0 : s0 + batch_size]
            wrapped = ["<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" for p in pr_sub]
            enc = self.tok(wrapped, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.autocast("cuda", dtype=torch.float16):
                gen = self.lm.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    num_beams=1,
                    use_cache=True,
                    eos_token_id=self.end,
                    pad_token_id=self.tok.pad_token_id,
                )
            for row in gen[:, in_len:].tolist():
                toks_out = row[: row.index(self.end)] if self.end in row else row
                out_texts.append(self.tok.decode(toks_out, skip_special_tokens=True).strip())
        return out_texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["MERLIN", "MERLIN_AMC", "QWEN3_TEXT"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (not args.smoke) and (out_dir / f"{args.kind}_summary.json").is_file():
        print(f"[SKIP] {args.kind}_summary.json already exists.", flush=True)
        return
    use_text_iq = (args.kind == "QWEN3_TEXT")

    runner = QwenTextWrapper() if use_text_iq else MerlinWrapper(args.kind, out_dir / f"logs_{args.kind}")

    # Task 1
    with np.load(VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False) as d1:
        ev1 = np.flatnonzero(d1["role"] == 1)
        if args.smoke:
            ev1 = ev1[::250]
        iq1 = d1["iq"][ev1]
        fs1, fsk1, len1, rms1 = d1["fs_eff_hz"][ev1], d1["fs_known"][ev1], d1["clean_len"][ev1], d1["pre_rms"][ev1]
        ev_sch, ev_fam, ev_snr, ev_held = d1["scheme_id"][ev1], d1["family_id"][ev1], d1["snr_db"][ev1], d1["held_out_order"][ev1]
        ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
        ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][ev1]], dtype=np.int64)

    if use_text_iq:
        pr1 = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i]) for i in range(len(ev1))]
    else:
        proto_p = Path(os.environ.get("EXT_AMC_PROTO", "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/protocol.json"))
        native_amc_p = json.loads(proto_p.read_text(encoding="utf-8"))["prompt"]
        pr1 = [native_amc_p] * len(ev1)
    t1_max_tok = 48 if use_text_iq else 24
    t_10 = time.perf_counter()
    dec1 = runner.generate_batch(pr1, iq1, max_new_tokens=t1_max_tok, batch_size=args.batch_size)
    lat_t1 = round(1000.0 * (time.perf_counter() - t_10) / max(len(ev1), 1), 2)

    pr_sch = np.full(len(ev1), -1, dtype=np.int64)
    pr_fam = np.full(len(ev1), -1, dtype=np.int64)
    pr_ord = np.zeros(len(ev1), dtype=np.int64)
    pr_defer = np.zeros(len(ev1), dtype=bool)
    json_ok1 = np.zeros(len(ev1), dtype=bool)
    for i, txt in enumerate(dec1):
        sc, fm, od, df, ok = parse_t1_response(txt)
        pr_sch[i], pr_fam[i], pr_ord[i], pr_defer[i], json_ok1[i] = sc, fm, od, df, ok

    # Counterfactual IQ mismatch check
    iq1_mm = np.roll(iq1, 7 if args.smoke else 317, axis=0)
    if use_text_iq:
        pr1_mm = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1_mm[i]) for i in range(len(ev1))]
    else:
        pr1_mm = [native_amc_p] * len(ev1)
    dec1_mm = runner.generate_batch(pr1_mm, iq1_mm, max_new_tokens=t1_max_tok, batch_size=args.batch_size)
    pr_fam_mm = np.array([parse_t1_response(txt)[1] for txt in dec1_mm], dtype=np.int64)
    t1_metrics, t1_curves = evaluate_task1_arrays(pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm, ev_sch, ev_fam, ev_ord, ev_snr, ev_held)

    # Task 3A & Task 3B/4
    with np.load(VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False) as p34:
        ne_c = 24 if args.smoke else len(p34["cspb_eval_iq"])
        iq_c, rms_c = p34["cspb_eval_iq"][:ne_c], p34["cspb_eval_rms"][:ne_c]
        yt_sym, yt_cfo, yt_rol = p34["cspb_eval_sym_rate"][:ne_c], p34["cspb_eval_cfo"][:ne_c], p34["cspb_eval_rolloff"][:ne_c]
        rv_c, yt_snr = p34["cspb_eval_rolloff_valid"][:ne_c] == 1, p34["cspb_eval_snr_db"][:ne_c]

        ne_b = 24 if args.smoke else len(p34["bridge_eval_cor_iq"])
        cor_ev, ref_ev = p34["bridge_eval_cor_iq"][:ne_b], p34["bridge_eval_ref_iq"][:ne_b]
        fs_b, fsk_b, len_b, rms_b = p34["bridge_eval_fs_hz"][:ne_b], p34["bridge_eval_fs_known"][:ne_b], p34["bridge_eval_len"][:ne_b], p34["bridge_eval_rms"][:ne_b]
        yt_fc, yt_bw = p34["bridge_eval_fc_norm"][:ne_b], p34["bridge_eval_bw_norm"][:ne_b]

    pr_c = [build_task_instruction("T3A", 0.0, 0, 32768, rms_c[i], use_text_iq, iq_c[i]) for i in range(ne_c)]
    t_30 = time.perf_counter()
    dec_c = runner.generate_batch(pr_c, iq_c, max_new_tokens=56, batch_size=args.batch_size)
    lat_t3a = round(1000.0 * (time.perf_counter() - t_30) / max(ne_c, 1), 2)
    p3a = np.array([parse_t3a_response(tx) for tx in dec_c], dtype=np.float64)
    sym_r2, sym_mae = r2_and_mae(yt_sym, p3a[:, 0])
    snr_r2, snr_mae = r2_and_mae(yt_snr, p3a[:, 1])
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv_c], p3a[rv_c, 2]) if np.any(rv_c) else (0.0, 0.0)
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, p3a[:, 3])

    pr_b = [build_task_instruction("T3B", fs_b[i], fsk_b[i], len_b[i], rms_b[i], use_text_iq, cor_ev[i]) for i in range(ne_b)]
    t_40 = time.perf_counter()
    dec_b = runner.generate_batch(pr_b, cor_ev, max_new_tokens=48, batch_size=args.batch_size)
    p3b = np.array([parse_t3b_response(tx) for tx in dec_b], dtype=np.float64)
    fc_hat, bw_hat = p3b[:, 0], p3b[:, 1]
    s_hat = apply_group_derotation_filter(cor_ev, fc_hat, bw_hat)
    lat_t4 = round(1000.0 * (time.perf_counter() - t_40) / max(ne_b, 1), 2)

    br_fc_r2, br_fc_mae = r2_and_mae(yt_fc, fc_hat)
    br_bw_r2, _ = r2_and_mae(yt_bw, bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - yt_fc) * fs_b) / 1e3)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_ev, ref_ev, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat, ref_ev, block_len=64)

    # Task 5
    with np.load(VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        ev5 = np.flatnonzero(d5["role"] == 1)
        if args.smoke:
            ev5 = ev5[::70]
        iq5 = d5["iq"][ev5]
        fs5, fsk5, len5, rms5 = d5["fs_eff_hz"][ev5], d5["fs_known"][ev5], d5["clean_len"][ev5], d5["pre_rms"][ev5]
        y5 = d5["label"][ev5]

    pr5_prompts = [build_task_instruction("T5", fs5[i], fsk5[i], len5[i], rms5[i], use_text_iq, iq5[i]) for i in range(len(ev5))]
    t_50 = time.perf_counter()
    dec5 = runner.generate_batch(pr5_prompts, iq5, max_new_tokens=40, batch_size=args.batch_size)
    lat_t5 = round(1000.0 * (time.perf_counter() - t_50) / max(len(ev5), 1), 2)
    parsed5 = [parse_t5_response(tx) for tx in dec5]
    pr5 = np.array([p[0] for p in parsed5], dtype=np.int64)
    json_ok5 = np.array([p[1] for p in parsed5], dtype=bool)
    coll_sub = np.isin(y5, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y5[coll_sub] == 3).astype(np.int64), (pr5[coll_sub] == 3).astype(np.float64))

    res = {
        "model": args.kind,
        "T1_json_valid_pct": round(100.0 * float(np.mean(json_ok1)), 2),
        **t1_metrics,
        "T1_latency_ms_per_sample": lat_t1,
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_rolloff_MAE": round(rol_mae, 5),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_cspb_snr_MAE_db": round(snr_mae, 3),
        "T3_latency_ms_per_sample": lat_t3a,
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
        "T4_latency_ms_per_sample": lat_t4,
        "T5_json_valid_pct": round(100.0 * float(np.mean(json_ok5)), 2),
        "T5_adjudication_5way_acc_pct": safe_acc(pr5, y5),
        "T5_adjudication_5way_macro_f1_pct": round(100.0 * macro_f1_score(y5, pr5, 5), 2),
        "T5_real_collision_recall_pct": safe_acc(pr5, y5, y5 == 3),
        "T5_thermal_noise_empty_recall_pct": safe_acc(pr5, y5, y5 == 4),
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_real_collision_eer_pct": round(coll_eer, 2),
        "T5_clock_identifiability_acc_pct": safe_acc(pr5, y5, np.isin(y5, [0, 2])),
        "T5_latency_ms_per_sample": lat_t5,
        "sample_outputs": {"T1_ex": dec1[:4], "T3A_ex": dec_c[:3], "T3B_ex": dec_b[:3], "T5_ex": dec5[:4]},
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / f"{args.kind}_curves.json", t1_curves)
    atomic_json(out_dir / f"{args.kind}_summary.json", res)
    print(f"[{args.kind}] COMPLETE in {res['wall_seconds']}s: T1_fam_snr4={res['T1_family_acc_snr4_pct']}%, T3_symR2={res['T3_cspb_symrate_R2']}, T5={res['T5_adjudication_5way_acc_pct']}%", flush=True)


if __name__ == "__main__":
    main()
