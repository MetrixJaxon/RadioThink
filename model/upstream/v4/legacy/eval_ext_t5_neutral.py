"""Server-side open-weight baselines on the metadata-neutral coexistence protocol (T5 only).

--kind QWEN3_4B_AGI : untouched Qwen3-4B-Instruct on the 300 T5 items of agi_eval_panel_v3.jsonl -> raw cache jsonl
--kind MERLIN | MERLIN_AMC | QWEN3_TEXT : wrappers from eval_merlin_and_qwen_locked on the archival T5 panel (role==1)
                                          with identical neutral metadata for every class -> {kind}_t5neu.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

EXT_SRC = "./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/src"
if EXT_SRC not in sys.path:
    sys.path.insert(0, EXT_SRC)


def neutral(fs, fsk, ln, rms):
    fs = np.where(fsk > 0.5, 2.0e6, 0.0)
    return fs, fsk, np.full_like(ln, 4096.0, dtype=np.float64), np.full_like(rms, 0.05, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["QWEN3_4B_AGI", "MERLIN", "MERLIN_AMC", "QWEN3_TEXT"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--panel", default="")
    ap.add_argument("--batch-size", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.kind == "QWEN3_4B_AGI":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from export_v2_and_eval_pure_qwen3 import PURE_QWEN3_DIR
        recs = [json.loads(l) for l in Path(a.panel).read_text(encoding="utf-8").splitlines() if l.strip()]
        t5 = [r for r in recs if r["task"] == "T5"]
        tok = AutoTokenizer.from_pretrained(str(PURE_QWEN3_DIR), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        tok.padding_side = "left"
        lm = AutoModelForCausalLM.from_pretrained(str(PURE_QWEN3_DIR), torch_dtype=torch.float16, local_files_only=True).cuda().eval()
        sys_msg = ("You are an expert RF physical-layer signal analyst. "
                   "Output ONLY a single compact valid JSON object matching the requested [TASK] schema, with no extra prose.")
        outs = []
        for s0 in range(0, len(t5), 32):
            sub = t5[s0:s0 + 32]
            chats = [tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": r["prompt"]}],
                                             tokenize=False, add_generation_prompt=True) for r in sub]
            enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1536).to("cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                gen = lm.generate(**enc, do_sample=False, max_new_tokens=160, num_beams=1, use_cache=True,
                                  eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            for row in gen[:, enc["input_ids"].shape[1]:].tolist():
                outs.append(tok.decode(row, skip_special_tokens=True).strip())
        with open(out / "agi_raw_qwen3_4b_v2_t5neu.jsonl", "w", encoding="utf-8") as f:
            for r, o in zip(t5, outs):
                f.write(json.dumps({"qid": r["qid"], "raw": o}, ensure_ascii=False) + "\n")
        print(f"[QWEN3_4B_AGI] done {len(outs)} in {time.time()-t0:.0f}s", flush=True)
        return

    from ext_common import VP_DIR, binary_roc_auc_and_eer, macro_f1_score, safe_acc
    from iq_text_protocol import build_task_instruction, parse_t5_response
    from eval_merlin_and_qwen_locked import MerlinWrapper, QwenTextWrapper
    use_text_iq = a.kind == "QWEN3_TEXT"
    runner = QwenTextWrapper() if use_text_iq else MerlinWrapper(a.kind, out / f"logs_{a.kind}")
    with np.load(VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        ev5 = np.flatnonzero(d5["role"] == 1)
        iq5 = d5["iq"][ev5]
        fs5, fsk5, len5, rms5 = neutral(d5["fs_eff_hz"][ev5], d5["fs_known"][ev5], d5["clean_len"][ev5], d5["pre_rms"][ev5])
        y5 = d5["label"][ev5]
    prompts = [build_task_instruction("T5", fs5[i], fsk5[i], len5[i], rms5[i], use_text_iq, iq5[i]) for i in range(len(ev5))]
    dec5 = runner.generate_batch(prompts, iq5, max_new_tokens=40, batch_size=a.batch_size)
    pr5 = np.array([parse_t5_response(t)[0] for t in dec5], dtype=np.int64)
    sub = np.isin(y5, [0, 2, 3])
    auc, eer = binary_roc_auc_and_eer((y5[sub] == 3).astype(np.int64), (pr5[sub] == 3).astype(np.float64))
    res = {"model": a.kind, "T5_protocol": "neutral_metadata",
           "T5_adjudication_5way_acc_pct": safe_acc(pr5, y5),
           "T5_adjudication_5way_macro_f1_pct": round(100.0 * macro_f1_score(y5, pr5, 5), 2),
           "T5_real_collision_recall_pct": safe_acc(pr5, y5, y5 == 3),
           "T5_thermal_noise_empty_recall_pct": safe_acc(pr5, y5, y5 == 4),
           "T5_clean_false_collision_pct": round(100.0 * float(np.mean(pr5[y5 == 0] == 3)), 2),
           "T5_real_collision_auroc": round(auc, 4),
           "T5_recall_per_state_pct": [safe_acc(pr5, y5, y5 == k) for k in range(5)],
           "wall_seconds": round(time.time() - t0, 1)}
    (out / f"{a.kind}_t5neu.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{a.kind}] {res}", flush=True)


if __name__ == "__main__":
    main()
