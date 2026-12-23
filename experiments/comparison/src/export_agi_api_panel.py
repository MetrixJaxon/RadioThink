"""Export Stratified Locked AGI/API Evaluation Panel (N=900 across T1/T3A/T3B/T5)
with identical [PHY] + [IQ_SUMMARY] textualization for ChatGPT/Codex, DeepSeek, and Gemini.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from ext_common import ORDER_BINS, VP_DIR
from iq_text_protocol import build_task_instruction


def _pick(rng: np.random.Generator, mask: np.ndarray, k: int) -> np.ndarray:
    ix = np.flatnonzero(mask)
    if len(ix) <= k:
        return ix
    return np.sort(rng.choice(ix, size=k, replace=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261214)
    records = []

    # 1. Task 1 (300 items: 150 seen snr>=4, 75 unseen_order snr>=0, 75 seen low-SNR <4)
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
    for idx in np.unique(np.r_[ix_a, ix_b, ix_c]):
        i = int(idx)
        records.append({
            "qid": f"T1_{i}",
            "task": "T1",
            "ev_idx": i,
            "prompt": build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i]),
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
        np.savez_compressed(
            out_dir / "agi_bridge_subset.npz",
            ev_idx=ix3b,
            cor_iq=p34["bridge_eval_cor_iq"][ix3b],
            ref_iq=p34["bridge_eval_ref_iq"][ix3b],
            fs_hz=p34["bridge_eval_fs_hz"][ix3b],
            fc_true=p34["bridge_eval_fc_norm"][ix3b],
            bw_true=p34["bridge_eval_bw_norm"][ix3b],
        )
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

    # 3. Task 5 (300 items: 60 per adjudication state)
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

    out_jsonl = out_dir / "agi_eval_panel.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[Export AGI Panel] Wrote {len(records)} stratified items -> {out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
