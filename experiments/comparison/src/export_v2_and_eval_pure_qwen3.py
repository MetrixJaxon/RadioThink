"""Export Unbiased Textbook-DSP N=900 Stratified Panel (`agi_eval_panel_v2.jsonl`)
and Evaluate Pure Untouched Official `qwen3-4b-instruct-2507` on `node06` Idle GPU.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from ext_common import ORDER_BINS, VP_DIR, atomic_json, r2_and_mae, safe_acc
from iq_text_protocol import build_task_instruction, parse_t1_response
from run_agi_api_eval import score_predictions

PURE_QWEN3_DIR = Path(
    "./model/runtime/base/weights/Qwen3-4B-Instruct-2507"
)


def _pick(rng: np.random.Generator, mask: np.ndarray, k: int) -> np.ndarray:
    ix = np.flatnonzero(mask)
    if len(ix) <= k:
        return ix
    return np.sort(rng.choice(ix, size=k, replace=False))


def export_v2_panel(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261214)
    records: List[Dict] = []

    # 1. Task 1 (300 items + mismatched-IQ prompt for counterfactual grounding check)
    with np.load(VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False) as d1:
        ev1 = np.flatnonzero(d1["role"] == 1)
        iq1 = d1["iq"][ev1]
        fs1, fsk1, len1, rms1 = d1["fs_eff_hz"][ev1], d1["fs_known"][ev1], d1["clean_len"][ev1], d1["pre_rms"][ev1]
        sch1, fam1, snr1, held1 = d1["scheme_id"][ev1], d1["family_id"][ev1], d1["snr_db"][ev1], d1["held_out_order"][ev1]
        ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
        ord1 = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][ev1]], dtype=np.int64)

    ix_a = _pick(rng, (held1 == 0) & (snr1 >= 4.0), 150)
    ix_b = _pick(rng, (held1 == 1) & (snr1 >= 0.0), 75)
    ix_c = _pick(rng, (held1 == 0) & (snr1 < 4.0), 75)
    sel1 = np.unique(np.r_[ix_a, ix_b, ix_c])
    sel1_mm = np.roll(sel1, 73)
    for k_i, idx in enumerate(sel1):
        i = int(idx)
        i_mm = int(sel1_mm[k_i])
        records.append({
            "qid": f"T1_{i}",
            "task": "T1",
            "ev_idx": i,
            "prompt": build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i]),
            "prompt_mm": build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i_mm]),
            "truth": {
                "scheme": int(sch1[i]),
                "family": int(fam1[i]),
                "order": int(ord1[i]),
                "snr_db": float(snr1[i]),
                "held_out_order": int(held1[i]),
            },
        })

    # 2. Task 3A (150 items) & Task 3B/T4 (150 items)
    with np.load(VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False) as p34:
        nc = len(p34["cspb_eval_iq"])
        ix3a = _pick(rng, np.ones(nc, dtype=bool), 150)
        for idx in ix3a:
            i = int(idx)
            records.append({
                "qid": f"T3A_{i}",
                "task": "T3A",
                "ev_idx": i,
                "prompt": build_task_instruction("T3A", 0.0, 0, 32768, p34["cspb_eval_rms"][i], True, p34["cspb_eval_iq"][i]),
                "truth": {
                    "sym_rate": float(p34["cspb_eval_sym_rate"][i]),
                    "snr_db": float(p34["cspb_eval_snr_db"][i]),
                    "rolloff": float(p34["cspb_eval_rolloff"][i]),
                    "rolloff_valid": int(p34["cspb_eval_rolloff_valid"][i]),
                    "cfo_fine": float(p34["cspb_eval_cfo"][i]),
                },
            })

        nb = len(p34["bridge_eval_cor_iq"])
        ix3b = _pick(rng, np.ones(nb, dtype=bool), 150)
        for k_pos, idx in enumerate(ix3b):
            i = int(idx)
            records.append({
                "qid": f"T3B_{i}",
                "task": "T3B",
                "ev_idx": i,
                "sub_pos": k_pos,
                "prompt": build_task_instruction(
                    "T3B", p34["bridge_eval_fs_hz"][i], p34["bridge_eval_fs_known"][i],
                    p34["bridge_eval_len"][i], p34["bridge_eval_rms"][i], True, p34["bridge_eval_cor_iq"][i]
                ),
                "truth": {
                    "fc_norm": float(p34["bridge_eval_fc_norm"][i]),
                    "bw_norm": float(p34["bridge_eval_bw_norm"][i]),
                    "fs_hz": float(p34["bridge_eval_fs_hz"][i]),
                },
            })

    # 3. Task 5 (300 items: 60 per coexistence state)
    with np.load(VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        ev5 = np.flatnonzero(d5["role"] == 1)
        iq5, fs5, fsk5, len5, rms5, y5 = d5["iq"][ev5], d5["fs_eff_hz"][ev5], d5["fs_known"][ev5], d5["clean_len"][ev5], d5["pre_rms"][ev5], d5["label"][ev5]
    for cls_id in range(5):
        ix5 = _pick(rng, y5 == cls_id, 60)
        for idx in ix5:
            i = int(idx)
            records.append({
                "qid": f"T5_{i}",
                "task": "T5",
                "ev_idx": i,
                "prompt": build_task_instruction("T5", fs5[i], fsk5[i], len5[i], rms5[i], True, iq5[i]),
                "truth": {"label": int(y5[i])},
            })

    out_jsonl = out_dir / "agi_eval_panel_v2.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[Export v2] Wrote {len(records)} items -> {out_jsonl}", flush=True)
    return out_jsonl


def eval_pure_qwen3(out_dir: Path, batch_size: int = 32) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    panel_p = out_dir / "agi_eval_panel_v2.jsonl"
    if not panel_p.is_file():
        export_v2_panel(out_dir)
    records = [json.loads(ln) for ln in panel_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    t0 = time.perf_counter()
    print(f"[Pure Qwen3] Loading untouched {PURE_QWEN3_DIR} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(PURE_QWEN3_DIR), local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(
        str(PURE_QWEN3_DIR),
        torch_dtype=torch.float16,
        local_files_only=True,
        trust_remote_code=False,
    ).cuda().eval()

    sys_msg = (
        "You are an expert RF physical-layer signal analyst. "
        "Output ONLY a single compact valid JSON object matching the requested [TASK] schema, with no extra prose."
    )

    def run_prompts(p_list: List[str]) -> List[str]:
        outs: List[str] = []
        for s0 in range(0, len(p_list), batch_size):
            sub = p_list[s0 : s0 + batch_size]
            chats = [
                tok.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in sub
            ]
            enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                gen = lm.generate(
                    **enc,
                    do_sample=False,
                    max_new_tokens=160,
                    num_beams=1,
                    use_cache=True,
                    eos_token_id=tok.eos_token_id,
                    pad_token_id=tok.pad_token_id,
                )
            for row in gen[:, in_len:].tolist():
                outs.append(tok.decode(row, skip_special_tokens=True).strip())
            print(f"  generated {min(s0 + batch_size, len(p_list))}/{len(p_list)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return outs

    raw_outs = run_prompts([r["prompt"] for r in records])
    preds = {records[i]["qid"]: raw_outs[i] for i in range(len(records))}
    raw_cache = out_dir / "agi_raw_qwen3_4b_v2.jsonl"
    raw_cache.write_text(
        "\n".join(json.dumps({"qid": r["qid"], "raw": preds[r["qid"]]}, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    # Counterfactual mismatched-IQ check on T1 (300 items)
    t1_recs = [r for r in records if r["task"] == "T1"]
    mm_outs = run_prompts([r["prompt_mm"] for r in t1_recs])
    pr_fam_mm = np.array([parse_t1_response(txt)[1] for txt in mm_outs], dtype=np.int64)
    ev_fam = np.array([r["truth"]["family"] for r in t1_recs], dtype=np.int64)

    summary = score_predictions(records, preds, out_dir / "agi_bridge_subset.npz", "Qwen3-4B-Instruct")
    summary["T1_mismatch_iq_family_acc_pct"] = safe_acc(pr_fam_mm, ev_fam)
    u_pol = float(summary.get("T5_bayes_information_utility", 0.0))
    u_frc = float(summary.get("T5_bayes_utility_forced_baseline", 0.0))
    summary["T5_bayes_utility_delta"] = round(u_pol - u_frc, 4)
    summary["sample_outputs"] = {
        "T1": [preds[r["qid"]] for r in t1_recs[:3]],
        "T3A": [preds[r["qid"]] for r in records if r["task"] == "T3A"][:3],
        "T3B": [preds[r["qid"]] for r in records if r["task"] == "T3B"][:3],
        "T5": [preds[r["qid"]] for r in records if r["task"] == "T5"][:3],
    }
    atomic_json(out_dir / "AGI_qwen3_4b_v2_summary.json", summary)
    print("[Pure Qwen3 DONE]:")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["export", "eval_qwen3", "both"])
    ap.add_argument("--out-dir", default="./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/results")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    out_d = Path(args.out_dir)
    if args.mode in ("export", "both"):
        export_v2_panel(out_d)
    if args.mode in ("eval_qwen3", "both"):
        eval_pure_qwen3(out_d, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
