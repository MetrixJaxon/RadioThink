"""Export Stratified N=360 USRP B210 Frontier-LLM Evaluation Panel (unbiased v2 DSP textualization)
and score cached Frontier LLM predictions with identical `b210_eval_metrics.py` metrics & 95% CIs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

B210_ROOT = Path("./workspace_data/RadioThink_Full_v1/usrp_b210_ota_20261215")
EXT_SRC = Path("./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/src")
for _p in (str(B210_ROOT / "src"), str(EXT_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b210_eval_metrics import (
    ORDER_BINS,
    TIER_ORDER,
    apply_group_derotation_filter,
    atomic_json,
    bootstrap_mean_ci,
    evaluate_b210_h1_h3,
    evaluate_b210_h4,
    measure_quasi_demod_per_sample,
    r2_and_mae,
)
from iq_text_protocol import (
    build_task_instruction,
    parse_t1_response,
    parse_t3a_response,
    parse_t3b_response,
    parse_t5_response,
)


def _pick(rng: np.random.Generator, mask: np.ndarray, k: int) -> np.ndarray:
    ix = np.flatnonzero(mask)
    if len(ix) <= k:
        return ix
    return np.sort(rng.choice(ix, size=k, replace=False))


def export_panel(vp_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261215)
    records: List[Dict] = []

    # 1. H1 & H3: 20 bursts per gain tier across all 8 tiers = 160 bursts (stratified seen + open order)
    with np.load(vp_dir / "task1_hierarchy_panel.npz", allow_pickle=False) as d1:
        ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
        ord1 = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)
        chosen1 = []
        for t_name in TIER_ORDER:
            mt = d1["gain_tier"] == t_name
            ix_seen = _pick(rng, mt & (d1["held_out_order"] == 0), 15)
            ix_uns = _pick(rng, mt & (d1["held_out_order"] == 1), 5)
            chosen1.extend(np.sort(np.r_[ix_seen, ix_uns]).tolist())
        for i in chosen1:
            records.append({
                "qid": f"T1_{i}",
                "task": "T1",
                "ev_idx": int(i),
                "prompt": build_task_instruction("T1", d1["fs_eff_hz"][i], d1["fs_known"][i], d1["clean_len"][i], d1["pre_rms"][i], True, d1["iq"][i]),
                "truth": {
                    "scheme": int(d1["scheme_id"][i]),
                    "family": int(d1["family_id"][i]),
                    "order": int(ord1[i]),
                    "snr_db": float(d1["snr_db"][i]),
                    "held_out_order": int(d1["held_out_order"][i]),
                    "gain_tier": str(d1["gain_tier"][i]),
                    "is_pa_compression": int(d1["is_pa_compression"][i]),
                },
            })

    # 2. H2-A (50 items) & H2-B (50 items)
    with np.load(vp_dir / "task3_4_param_recovery_panel.npz", allow_pickle=False) as p34:
        ix3a = _pick(rng, np.ones(len(p34["cspb_eval_iq"]), dtype=bool), 50)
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

        ix3b = _pick(rng, np.ones(len(p34["bridge_eval_cor_iq"]), dtype=bool), 50)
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

    # 3. H4: 20 bursts per coexistence state = 100 observations
    with np.load(vp_dir / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        for cls_id in range(5):
            ix5 = _pick(rng, d5["label"] == cls_id, 20)
            for idx in ix5:
                i = int(idx)
                records.append({
                    "qid": f"T5_{i}",
                    "task": "T5",
                    "ev_idx": i,
                    "prompt": build_task_instruction("T5", d5["fs_eff_hz"][i], d5["fs_known"][i], d5["clean_len"][i], d5["pre_rms"][i], True, d5["iq"][i]),
                    "truth": {
                        "label": int(d5["label"][i]),
                        "subkind": str(d5["subkind"][i]),
                    },
                })

    out_p = out_dir / "b210_agi_panel_v2.jsonl"
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    print(f"[B210 Frontier Panel] Exported {len(records)} stratified B210 hardware items -> {out_p}", flush=True)


def score_frontier_tag(panel_dir: Path, out_results_dir: Path, raw_tag: str, display_name: str, out_tag: str) -> None:
    records = [json.loads(ln) for ln in (panel_dir / "b210_agi_panel_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    preds: Dict[str, str] = {}
    cache_p = panel_dir / f"agi_raw_{raw_tag}.jsonl"
    for ln in cache_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            if obj.get("qid") and str(obj.get("raw", "")).strip():
                preds[obj["qid"]] = str(obj["raw"])

    # H1 & H3
    t1_recs = [r for r in records if r["task"] == "T1"]
    pr_sch = np.full(len(t1_recs), -1, dtype=np.int64)
    pr_fam = np.full(len(t1_recs), -1, dtype=np.int64)
    pr_ord = np.zeros(len(t1_recs), dtype=np.int64)
    pr_defer = np.zeros(len(t1_recs), dtype=bool)
    for i, r in enumerate(t1_recs):
        sc, fm, od, df, _ = parse_t1_response(preds.get(r["qid"], ""))
        pr_sch[i], pr_fam[i], pr_ord[i], pr_defer[i] = sc, fm, od, df

    ev_sch = np.array([r["truth"]["scheme"] for r in t1_recs], dtype=np.int64)
    ev_fam = np.array([r["truth"]["family"] for r in t1_recs], dtype=np.int64)
    ev_ord = np.array([r["truth"]["order"] for r in t1_recs], dtype=np.int64)
    ev_snr = np.array([r["truth"]["snr_db"] for r in t1_recs], dtype=np.float32)
    ev_held = np.array([r["truth"]["held_out_order"] for r in t1_recs], dtype=np.int64)
    g_tier = np.array([r["truth"]["gain_tier"] for r in t1_recs])
    is_pa = np.array([r["truth"]["is_pa_compression"] for r in t1_recs], dtype=np.int64)

    h1_m, h1_curves = evaluate_b210_h1_h3(pr_sch, pr_fam, pr_ord, pr_defer, None, ev_sch, ev_fam, ev_ord, ev_snr, ev_held, g_tier, is_pa)

    # H2-A
    t3a_recs = [r for r in records if r["task"] == "T3A"]
    p3a = np.array([parse_t3a_response(preds.get(r["qid"], "")) for r in t3a_recs], dtype=np.float64)
    yt_sym = np.array([r["truth"]["sym_rate"] for r in t3a_recs], dtype=np.float64)
    yt_snr = np.array([r["truth"]["snr_db"] for r in t3a_recs], dtype=np.float64)
    yt_rol = np.array([r["truth"]["rolloff"] for r in t3a_recs], dtype=np.float64)
    yt_cfo = np.array([r["truth"]["cfo_fine"] for r in t3a_recs], dtype=np.float64)
    sym_r2, sym_mae = r2_and_mae(yt_sym, p3a[:, 0])
    snr_r2, snr_mae = r2_and_mae(yt_snr, p3a[:, 1])
    rol_r2, rol_mae = r2_and_mae(yt_rol, p3a[:, 2])
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, p3a[:, 3])

    # H2-B
    t3b_recs = sorted([r for r in records if r["task"] == "T3B"], key=lambda x: x["sub_pos"])
    p3b = np.array([parse_t3b_response(preds.get(r["qid"], "")) for r in t3b_recs], dtype=np.float64)
    bsub = np.load(panel_dir / "agi_bridge_subset.npz", allow_pickle=False)
    cor_ev, ref_ev, fs_b, yt_fc, yt_bw = bsub["cor_iq"], bsub["ref_iq"], bsub["fs_hz"], bsub["fc_true"], bsub["bw_true"]
    fc_c = np.clip(p3b[:, 0], -0.25, 0.25)
    bw_c = np.clip(p3b[:, 1], 0.03, 0.46)
    s_hat = apply_group_derotation_filter(cor_ev, fc_c, bw_c)
    rho_bef, evm_bef, snr_bef = measure_quasi_demod_per_sample(cor_ev, ref_ev, block_len=64)
    rho_aft, evm_aft, snr_aft = measure_quasi_demod_per_sample(s_hat, ref_ev, block_len=64)
    fc_r2, fc_mae = r2_and_mae(yt_fc, fc_c)
    bw_r2, bw_mae = r2_and_mae(yt_bw, bw_c)
    fc_err_khz = np.abs(fc_c - yt_fc) * fs_b / 1e3

    h2_m = {
        "H2A_symrate_R2": round(sym_r2, 4),
        "H2A_symrate_MAE": round(sym_mae, 5),
        "H2A_symrate_MAE_ci95": bootstrap_mean_ci(np.abs(p3a[:, 0] - yt_sym), digits=5),
        "H2A_rolloff_R2": round(rol_r2, 4),
        "H2A_rolloff_MAE": round(rol_mae, 5),
        "H2A_inband_snr_R2": round(snr_r2, 4),
        "H2A_inband_snr_MAE_db": round(snr_mae, 3),
        "H2A_cfo_R2": round(cfo_r2, 4),
        "H2A_cfo_MAE": round(cfo_mae, 5),
        "H2B_fc_R2": round(fc_r2, 4),
        "H2B_fc_MAE_cps": round(fc_mae, 5),
        "H2B_fc_MAE_kHz": round(float(np.mean(fc_err_khz)), 2),
        "H2B_fc_MAE_kHz_ci95": bootstrap_mean_ci(fc_err_khz, digits=2),
        "H2B_bw_R2": round(bw_r2, 4),
        "H2B_bw_MAE": round(bw_mae, 5),
        "H2B_corr_before": round(float(np.mean(rho_bef)), 4),
        "H2B_corr_after": round(float(np.mean(rho_aft)), 4),
        "H2B_corr_after_ci95": bootstrap_mean_ci(rho_aft, digits=4),
        "H2B_evm_before_pct": round(float(np.median(evm_bef)), 2),
        "H2B_evm_after_pct": round(float(np.median(evm_aft)), 2),
        "H2B_snr_gain_db": round(float(np.mean(snr_aft - snr_bef)), 2),
    }

    # H4
    t5_recs = [r for r in records if r["task"] == "T5"]
    pr5 = np.array([parse_t5_response(preds.get(r["qid"], ""))[0] for r in t5_recs], dtype=np.int64)
    y5 = np.array([r["truth"]["label"] for r in t5_recs], dtype=np.int64)
    subk = np.array([r["truth"]["subkind"] for r in t5_recs])
    h4_m, h4_curves = evaluate_b210_h4(pr5, y5, subk)

    summary = {
        "model": display_name,
        "evaluated_items": f"{len(preds)}/{len(records)}",
        **h1_m,
        **h2_m,
        **h4_m,
    }
    atomic_json(out_results_dir / f"B210_{out_tag}_summary.json", summary)
    atomic_json(out_results_dir / f"B210_{out_tag}_curves.json", {**h1_curves, **h4_curves})
    print(f"[B210 Frontier Score] {display_name} -> H1_fam={h1_m['H1_linear_snr4_family_acc_pct']}%, H2B_rho={h2_m['H2B_corr_after']}, H4_F1={h4_m['H4_5way_macro_f1_pct']}%", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["export", "score"])
    ap.add_argument("--raw-tag", default="")
    ap.add_argument("--display-name", default="")
    ap.add_argument("--out-tag", default="")
    args = ap.parse_args()

    vp = B210_ROOT / "val_panels"
    f_dir = B210_ROOT / "results" / "frontier_api"
    res_dir = B210_ROOT / "results"
    if args.mode == "export":
        export_panel(vp, f_dir)
    else:
        score_frontier_tag(f_dir, res_dir, args.raw_tag, args.display_name, args.out_tag)
