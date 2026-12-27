#!/usr/bin/env python3
"""Compute benchmark metrics, paired bootstrap intervals, demodulation tables, and queue statistics."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from radiothink.dsp import SUBBAND_CENTERS, reconstruct_and_correlate
from radiothink.model import FAMILY_NAMES, SCHEME_NAMES
from radiothink.queue_sim import simulate_dynamic_batch_queue

ROOT = Path(__file__).resolve().parent

CONTROLLERS = [
    ("open_loop", "Open-Loop (0 Probes)"),
    ("uncert_cascade_50", "Uncertainty Cascade (50%)"),
    ("sup_gain_50", "1-Step Sup. Gain (50%)"),
    ("sup_gain_100", "1-Step Sup. Gain (100%)"),
    ("grpo_forced_1p", "GRPO Turn-0 Forced 1-Probe"),
    ("topk_seq", "Top-k Sequential (Matched)"),
    ("sft_2step_bc", "2-Step SFT Behav. Cloning"),
    ("sft_3step_bc", "3-Step SFT BC (Matched)"),
    ("verif_thresh_cascade", "Verif.-Threshold Cascade"),
    ("grpo_4b", "RadioThink-4B (GRPO)"),
    ("exhaustive_4subband", "Exhaustive 4-Subband"),
]

BACKBONE_SCALES = [
    ("film_mcldnn", "Conditioned FiLM-MCLDNN"),
    ("signal_transformer", "Conditioned Signal Transformer"),
    ("compact_mt", "Compact-MT (4L)"),
    ("radiothink_0p6b", "RadioThink-0.6B"),
    ("radiothink_1p7b", "RadioThink-1.7B"),
    ("grpo_4b", "RadioThink-4B"),
]

ABLATIONS = [
    ("grpo_4b", "Full RadioThink-4B"),
    ("no_time_masked", "Mask temporal branch"),
    ("no_cyclic_masked", "Mask cyclostationary branch"),
    ("no_psd_masked", "Mask spectral PSD branch"),
    ("time_only_masked", "Temporal branch only"),
    ("skip_think", "Skip reasoning at test time"),
    ("dummy_think", "10-token placeholder reasoning"),
    ("retrain_no_think", "Retrained without reasoning"),
    ("no_anchors", "Mask wideband subband anchors"),
    ("no_carrier_bank", "Disable 16-candidate carrier bank"),
    ("no_fine_cfo", "Disable sub-bin fine-CFO residual"),
]

SIM300_METHODS = [
    ("Conditioned_FiLM_MCLDNN", "Conditioned FiLM-MCLDNN"),
    ("RadioThink_4B_OpenLoop", "RadioThink-4B (Open-Loop)"),
    ("SFT_3Step_BC", "3-Step SFT Behavioral Cloning"),
    ("RadioThink_4B_GRPO", "RadioThink-4B (GRPO)"),
    ("Exhaustive_4Subband", "Exhaustive 4-Subband"),
]


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    scale: float = 1.0,
    clusters: Optional[np.ndarray] = None,
    n_boot: int = 10000,
    seed: int = 20261225,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = (a.astype(np.float64) - b.astype(np.float64)) * scale
    n = len(diff)
    if clusters is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        means = diff[idx].mean(axis=1)
    else:
        u_cl = np.unique(clusters)
        k_cl = len(u_cl)
        cl_sums = np.array([diff[clusters == c].sum() for c in u_cl], dtype=np.float64)
        cl_cnts = np.array([np.sum(clusters == c) for c in u_cl], dtype=np.float64)
        pick = rng.integers(0, k_cl, size=(n_boot, k_cl))
        means = cl_sums[pick].sum(axis=1) / np.maximum(cl_cnts[pick].sum(axis=1), 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "diff": round(float(diff.mean()), 4),
        "half_width": round(0.5 * float(hi - lo), 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
    }


def load_transcript_map(path: Path) -> Dict[str, str]:
    rmap: Dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        qid = str(rec["qid"])
        if qid in rmap:
            raise ValueError(f"Duplicate qid {qid} in {path.name}")
        rmap[qid] = str(rec["raw"])
    return rmap


def parse_llm_response(raw_s: str, wf_i: np.ndarray):
    sch_map = {s.lower(): i for i, s in enumerate(SCHEME_NAMES)}
    fam_map = {s.lower(): i for i, s in enumerate(FAMILY_NAMES)}
    try:
        i0, i1 = raw_s.find("{"), raw_s.rfind("}")
        obj = json.loads(raw_s[i0 : i1 + 1]) if (i0 >= 0 and i1 > i0) else {}
        ok = bool(isinstance(obj, dict) and "band" in obj)
    except Exception:
        obj, ok = {}, False
    k = int(np.clip(int(obj.get("band", int(np.argmax(wf_i[:, 2])))), 0, 3))
    sch = sch_map.get(str(obj.get("scheme", "Single_Carrier")).strip().lower(), 0)
    f_raw = str(obj.get("family", "PSK")).strip().lower()
    fam = fam_map.get(f_raw, 1)
    for fk, fi in fam_map.items():
        if fk in f_raw or f_raw in fk:
            fam = fi
            break
    try:
        ord_v = int(obj.get("order", 4))
    except Exception:
        ord_v = 4
    sym_r = float(np.clip(float(obj.get("sym_rate", 0.10)), 0.03, 0.35))
    snr_v = float(np.clip(float(obj.get("snr_db", 10.0)), -5.0, 28.0))
    rol_v = float(np.clip(float(obj.get("rolloff", 0.35)), 0.0, 0.65))
    fc_v = float(np.clip(float(obj.get("fc_norm", float(wf_i[k, 0]))), -0.44, 0.44))
    bw_v = float(np.clip(float(obj.get("bw_norm", float(wf_i[k, 1]))), 0.035, 0.175))
    cfo_rel = float(np.clip(fc_v - float(SUBBAND_CENTERS[k]), -0.025, 0.025))
    return ok, k, sch, fam, ord_v, [sym_r, snr_v, rol_v, cfo_rel], fc_v, bw_v


def save_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title: str, headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    str_rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(str(h)), *(len(r[j]) for r in str_rows)) for j, h in enumerate(headers)]
    sep = "  ".join("-" * w for w in widths)
    print(f"\n{title}")
    print("  ".join(str(h).ljust(widths[0]) if j == 0 else str(h).rjust(widths[j]) for j, h in enumerate(headers)))
    print(sep)
    for r in str_rows:
        print("  ".join(r[0].ljust(widths[0]) if j == 0 else r[j].rjust(widths[j]) for j in range(len(headers))))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RadioThink benchmark splits and export summary tables.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--queue-config", type=Path, default=ROOT / "configs/queue_v100.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--quiet", action="store_true", help="Write CSVs without printing tables to stdout.")
    args = parser.parse_args()

    pred_dir = args.data_dir / "predictions"
    eval_dir = args.data_dir / "evaluation"
    llm_dir = args.data_dir / "llm_200_panel"
    scale4 = np.load(ROOT / "radiothink/config/feature_normalization_stats.npz", allow_pickle=False)["scale4"].astype(np.float64)

    arc = np.load(pred_dir / "frozen_eval_archive.npz", allow_pickle=False)
    b210_ota = np.load(eval_dir / "test_b210_ota_1000.npz", allow_pickle=False)
    canon = json.loads((pred_dir / "canonical_metrics.json").read_text(encoding="utf-8"))
    lat = json.loads((pred_dir / "v100_runtime_latency.json").read_text(encoding="utf-8"))
    sim_ps = np.load(pred_dir / "simultaneous_300_per_sample.npz", allow_pickle=False)
    sim_meta = np.load(eval_dir / "test_b210_simultaneous_300_demod_meta.npz", allow_pickle=False)

    if not np.array_equal(arc["b210__is_unseen_nl"], b210_ota["is_unseen_nl"]):
        raise ValueError("Row-level indirect prompt mask mismatch between frozen_eval_archive.npz and test_b210_ota_1000.npz")

    pub_uns = arc["public__is_unseen_nl"] == 1
    b210_uns = b210_ota["is_unseen_nl"] == 1
    b210_cl40 = arc["b210__frame_cluster_id"]

    t4_rows = []
    for m_k, mv in canon["dedicated_baselines_table4"].items():
        t4_rows.append({
            "method": m_k,
            "public_lock_pct": round(float(mv["public"]["lock_pct"]), 2),
            "public_unseen_nl_pct": round(float(mv["public"]["lock_unseen_nl_pct"]), 2),
            "public_family_pct": round(float(mv["public"]["family_acc_pct"]), 2),
            "public_param_err": round(float(mv["public"]["param4_norm_mae"]), 4),
            "public_rho64": round(float(mv["public"]["rho64"]), 4),
            "public_rho1024": round(float(mv["public"]["rho1024"]), 4),
            "stress_lock_pct": round(float(mv["stress"]["lock_pct"]), 2),
            "stress_rho64": round(float(mv["stress"]["rho64"]), 4),
            "b210_lock_pct": round(float(mv["b210"]["lock_pct"]), 2),
            "b210_family_pct": round(float(mv["b210"]["family_acc_pct"]), 2),
            "b210_param_err": round(float(mv["b210"]["param4_norm_mae"]), 4),
            "b210_rho64": round(float(mv["b210"]["rho64"]), 4),
            "b210_rho1024": round(float(mv["b210"]["rho1024"]), 4),
        })
    t4_rows.append({
        "method": "RadioThink_4B_GRPO",
        "public_lock_pct": round(float(arc["public__grpo_4b__lock"].mean() * 100.0), 2),
        "public_unseen_nl_pct": round(float(arc["public__grpo_4b__lock"][pub_uns].mean() * 100.0), 2),
        "public_family_pct": round(float(arc["public__grpo_4b__fam"].mean() * 100.0), 2),
        "public_param_err": round(float(arc["public__grpo_4b__err"].mean()), 4),
        "public_rho64": round(float(arc["public__grpo_4b__rho64"].mean()), 4),
        "public_rho1024": round(float(arc["public__grpo_4b__rho1024"].mean()), 4),
        "stress_lock_pct": round(float(arc["stress__grpo_4b__lock"].mean() * 100.0), 2),
        "stress_rho64": round(float(arc["stress__grpo_4b__rho64"].mean()), 4),
        "b210_lock_pct": round(float(arc["b210__grpo_4b__lock"].mean() * 100.0), 2),
        "b210_family_pct": round(float(arc["b210__grpo_4b__fam"].mean() * 100.0), 2),
        "b210_param_err": round(float(arc["b210__grpo_4b__err"].mean()), 4),
        "b210_rho64": round(float(arc["b210__grpo_4b__rho64"].mean()), 4),
        "b210_rho1024": round(float(arc["b210__grpo_4b__rho1024"].mean()), 4),
    })

    t5_rows = []
    for key, label in CONTROLLERS:
        t5_rows.append({
            "controller": label,
            "public_probes": round(float(arc[f"public__{key}__probes"].mean()), 2),
            "public_lock_pct": round(float(arc[f"public__{key}__lock"].mean() * 100.0), 2),
            "public_rho64": round(float(arc[f"public__{key}__rho64"].mean()), 4),
            "public_rho1024": round(float(arc[f"public__{key}__rho1024"].mean()), 4),
            "public_return": round(float(arc[f"public__{key}__ret"].mean()), 4),
            "stress_probes": round(float(arc[f"stress__{key}__probes"].mean()), 2),
            "stress_lock_pct": round(float(arc[f"stress__{key}__lock"].mean() * 100.0), 2),
            "stress_rho64": round(float(arc[f"stress__{key}__rho64"].mean()), 4),
            "stress_return": round(float(arc[f"stress__{key}__ret"].mean()), 4),
            "b210_probes": round(float(arc[f"b210__{key}__probes"].mean()), 2),
            "b210_lock_pct": round(float(arc[f"b210__{key}__lock"].mean() * 100.0), 2),
            "b210_rho64": round(float(arc[f"b210__{key}__rho64"].mean()), 4),
            "b210_rho1024": round(float(arc[f"b210__{key}__rho1024"].mean()), 4),
            "b210_return": round(float(arc[f"b210__{key}__ret"].mean()), 4),
        })

    flip_pub = canon["paired_flip_table_s4b"]["public_n600"]
    flip_b210 = canon["paired_flip_table_s4b"]["b210_n500"]
    flip_key_map = {
        "film_mcldnn": "Conditioned_FiLM_MCLDNN",
        "signal_transformer": "Conditioned_Signal_Transformer",
        "compact_mt": "Compact_MT_4L",
        "radiothink_0p6b": "RadioThink_0p6B",
        "radiothink_1p7b": "RadioThink_1p7B",
        "grpo_4b": "RadioThink_4B",
    }
    t7_rows = []
    for key, label in BACKBONE_SCALES:
        fk = flip_key_map[key]
        t7_rows.append({
            "backbone": label,
            "public_lock_pct": round(float(arc[f"public__{key}__lock"].mean() * 100.0), 2),
            "public_unseen_nl_pct": round(float(arc[f"public__{key}__lock"][pub_uns].mean() * 100.0), 2),
            "public_flip_pct": round(float(flip_pub[fk]["both_ok"]) / 600.0 * 100.0, 2),
            "public_rho64": round(float(arc[f"public__{key}__rho64"].mean()), 4),
            "b210_lock_pct": round(float(arc[f"b210__{key}__lock"].mean() * 100.0), 2),
            "b210_unseen_nl_pct": round(float(arc[f"b210__{key}__lock"][b210_uns].mean() * 100.0), 2),
            "b210_flip_pct": round(float(flip_b210[fk]["both_ok"]) / 500.0 * 100.0, 2),
            "b210_rho64": round(float(arc[f"b210__{key}__rho64"].mean()), 4),
        })

    t8_rows = []
    for key, label in ABLATIONS:
        t8_rows.append({
            "variant": label,
            "public_lock_pct": round(float(arc[f"public__{key}__lock"].mean() * 100.0), 2),
            "public_unseen_nl_pct": round(float(arc[f"public__{key}__lock"][pub_uns].mean() * 100.0), 2),
            "public_param_err": round(float(arc[f"public__{key}__err"].mean()), 4),
            "public_rho64": round(float(arc[f"public__{key}__rho64"].mean()), 4),
            "b210_lock_pct": round(float(arc[f"b210__{key}__lock"].mean() * 100.0), 2),
            "b210_param_err": round(float(arc[f"b210__{key}__err"].mean()), 4),
            "b210_rho64": round(float(arc[f"b210__{key}__rho64"].mean()), 4),
        })

    t9_rows = []
    for m_key, label in SIM300_METHODS:
        lk = sim_ps[f"{m_key}__lock"] == 1
        pr = sim_ps[f"{m_key}__probes"]
        r64 = sim_ps[f"{m_key}__corr64"]
        r1024 = sim_ps[f"{m_key}__corr1024"]
        evm = sim_ps[f"{m_key}__evm"]
        ser = sim_ps[f"{m_key}__ser"]
        lk_lin = lk & (~np.isnan(evm))
        t9_rows.append({
            "method": label,
            "probes": round(float(pr.mean()), 2),
            "lock_pct": round(float(lk.mean() * 100.0), 2),
            "rho64": round(float(r64.mean()), 4),
            "rho1024": round(float(r1024.mean()), 4),
            "locked_linear_n": int(lk_lin.sum()),
            "locked_all_n": int(lk.sum()),
            "locked_evm_pct": round(float(evm[lk_lin].mean()), 2),
            "locked_ser_pct": round(float(ser[lk].mean()), 2),
            "all_ser_pct": round(float(ser.mean()), 2),
        })

    s3_rows = []
    for suite_k, fn_stem in [("public", "public_100"), ("b210", "b210_100")]:
        d_sub = np.load(llm_dir / f"{fn_stem}_subset.npz", allow_pickle=False)
        panel_recs = [
            json.loads(ln)
            for ln in (llm_dir / f"{fn_stem}_panel.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        n_sub = len(panel_recs)
        for tf in sorted((llm_dir / "transcripts").glob(f"raw_{suite_k}_*.jsonl")):
            tag = tf.stem[len(f"raw_{suite_k}_") :]
            rmap = load_transcript_map(tf)
            ks, scs, fms, ors, p4s, fcs, bws = [], [], [], [], [], [], []
            for idx, r in enumerate(panel_recs):
                _, k, sch, fm, ov, p4, fc, bw = parse_llm_response(rmap[r["qid"]], d_sub["wide_feats"][idx])
                ks.append(k); scs.append(sch); fms.append(fm); ors.append(ov); p4s.append(p4); fcs.append(fc); bws.append(bw)
            lock_ok = np.array(ks) == d_sub["soi_slot"]
            fam_ok = np.array(fms) == d_sub["soi_family"]
            mod_ok = (np.array(scs) == d_sub["soi_scheme"]) & fam_ok & (np.array(ors) == d_sub["soi_order"])
            uns_m = d_sub["is_unseen_nl"] == 1
            y4 = d_sub["soi_params4"][:, :4].astype(np.float64)
            msk = np.ones((n_sub, 4), dtype=np.float64)
            msk[:, 2] = d_sub["soi_params4"][:, 4]
            err_v = (np.abs(np.array(p4s) - y4) * msk / scale4[None, :]).sum(1) / msk.sum(1)
            c1024, c64 = reconstruct_and_correlate(d_sub["obs_iq"], d_sub["ref_iq"], np.array(fcs), np.array(bws))
            s3_rows.append({
                "suite": suite_k,
                "model": tag,
                "lock_pct": round(float(lock_ok.mean() * 100.0), 1),
                "unseen_nl_lock_pct": round(float(lock_ok[uns_m].mean() * 100.0), 1),
                "family_pct": round(float(fam_ok.mean() * 100.0), 1),
                "mod_pct": round(float(mod_ok.mean() * 100.0), 1),
                "param_err": round(float(err_v.mean()), 4),
                "rho64": round(float(c64.mean()), 4),
                "rho1024": round(float(c1024.mean()), 4),
            })
        ev_idx = np.array([int(r["ev_idx"]) for r in panel_recs], dtype=np.int64)
        uns_ev = arc[f"{suite_k}__is_unseen_nl"][ev_idx] == 1
        for pol_k, pol_tag in [("open_loop", "radiothink_4b_open_loop"), ("grpo_4b", "radiothink_4b_grpo")]:
            s3_rows.append({
                "suite": suite_k,
                "model": pol_tag,
                "lock_pct": round(float(arc[f"{suite_k}__{pol_k}__lock"][ev_idx].mean() * 100.0), 1),
                "unseen_nl_lock_pct": round(float(arc[f"{suite_k}__{pol_k}__lock"][ev_idx][uns_ev].mean() * 100.0), 1),
                "family_pct": round(float(arc[f"{suite_k}__{pol_k}__fam"][ev_idx].mean() * 100.0), 1),
                "mod_pct": round(float(arc[f"{suite_k}__{pol_k}__mod"][ev_idx].mean() * 100.0), 1),
                "param_err": round(float(arc[f"{suite_k}__{pol_k}__err"][ev_idx].mean()), 4),
                "rho64": round(float(arc[f"{suite_k}__{pol_k}__rho64"][ev_idx].mean()), 4),
                "rho1024": round(float(arc[f"{suite_k}__{pol_k}__rho1024"][ev_idx].mean()), 4),
            })

    q_cfg = json.loads(args.queue_config.read_text(encoding="utf-8"))
    pol_t = q_cfg["policies"]
    cl_meta_p = eval_dir / "b210_40frame_clusters.json"
    stream_ord = np.arange(len(b210_ota["is_unseen_nl"]), dtype=np.int64)
    if cl_meta_p.is_file():
        cl_meta = json.loads(cl_meta_p.read_text(encoding="utf-8"))
        if "capture_stream_order" in cl_meta:
            stream_ord = np.asarray(cl_meta["capture_stream_order"], dtype=np.int64)
    ol_lk_b = arc["b210__open_loop__lock"][stream_ord]
    gr_lk_b = arc["b210__grpo_4b__lock"][stream_ord]
    ex_lk_b = arc["b210__exhaustive_4subband__lock"][stream_ord]
    ol_pr_b = arc["b210__open_loop__probes"][stream_ord]
    gr_pr_b = arc["b210__grpo_4b__probes"][stream_ord]
    ex_pr_b = arc["b210__exhaustive_4subband__probes"][stream_ord]
    q_rows = []
    for lam in q_cfg["arrival_rates_scenes_per_s"]:
        r_ol = simulate_dynamic_batch_queue(
            lam, ol_lk_b, ol_pr_b,
            pol_t["open_loop"]["batch1_mean_s"], pol_t["open_loop"]["frame16_mean_s"], pol_t["open_loop"]["frame16_p95_s"],
            n_arrivals=q_cfg["num_arrivals"], b_max=q_cfg["max_micro_batch_size"], seed=q_cfg["seed"],
        )
        r_gr = simulate_dynamic_batch_queue(
            lam, gr_lk_b, gr_pr_b,
            pol_t["grpo_4b"]["batch1_mean_s"], pol_t["grpo_4b"]["frame16_mean_s"], pol_t["grpo_4b"]["frame16_p95_s"],
            n_arrivals=q_cfg["num_arrivals"], b_max=q_cfg["max_micro_batch_size"], seed=q_cfg["seed"],
        )
        r_ex = simulate_dynamic_batch_queue(
            lam, ex_lk_b, ex_pr_b,
            pol_t["exhaustive_4subband"]["batch1_mean_s"], pol_t["exhaustive_4subband"]["frame16_mean_s"], pol_t["exhaustive_4subband"]["frame16_p95_s"],
            n_arrivals=q_cfg["num_arrivals"], b_max=q_cfg["max_micro_batch_size"], seed=q_cfg["seed"],
        )
        q_rows.append({
            "lambda_scenes_s": lam,
            "open_loop_util_pct": r_ol["utilization_pct"],
            "open_loop_wait_s": r_ol["mean_wait_s"],
            "open_loop_p95_s": r_ol["p95_resp_s"],
            "open_loop_lq": r_ol["mean_lq_time_avg"],
            "open_loop_locks_s": r_ol["locked_targets_per_s"],
            "grpo_util_pct": r_gr["utilization_pct"],
            "grpo_wait_s": r_gr["mean_wait_s"],
            "grpo_p95_s": r_gr["p95_resp_s"],
            "grpo_lq": r_gr["mean_lq_time_avg"],
            "grpo_locks_s": r_gr["locked_targets_per_s"],
            "exhaustive_util_pct": r_ex["utilization_pct"],
            "exhaustive_wait_s": r_ex["mean_wait_s"],
            "exhaustive_p95_s": r_ex["p95_resp_s"],
            "exhaustive_lq": r_ex["mean_lq_time_avg"],
            "exhaustive_locks_s": r_ex["locked_targets_per_s"],
        })

    s8_rows = []
    grpo_sim_lk = sim_ps["RadioThink_4B_GRPO__lock"] == 1
    grpo_sim_ser = sim_ps["RadioThink_4B_GRPO__ser"]
    grpo_sim_evm = sim_ps["RadioThink_4B_GRPO__evm"]
    mods = np.array([str(m) for m in sim_meta["mod_name"]])
    for mod_k in ("BPSK", "QPSK", "2-FSK", "16-QAM", "64-QAM"):
        m_sub = mods == mod_k
        lk_sub = grpo_sim_lk & m_sub
        evm_val = float(np.mean(grpo_sim_evm[lk_sub])) if mod_k != "2-FSK" and np.any(lk_sub) else float("nan")
        s8_rows.append({
            "modulation": mod_k,
            "scenes": int(m_sub.sum()),
            "locked": int(lk_sub.sum()),
            "lock_pct": round(float(grpo_sim_lk[m_sub].mean() * 100.0), 2),
            "locked_evm_pct": "" if np.isnan(evm_val) else round(evm_val, 2),
            "locked_ser_pct": round(float(grpo_sim_ser[lk_sub].mean()), 2),
            "all_ser_pct": round(float(grpo_sim_ser[m_sub].mean()), 2),
        })

    ci_rows = [
        {"comparison": "B210 (40-frame cluster): GRPO vs Open-Loop", **paired_bootstrap_ci(arc["b210__grpo_4b__lock"], arc["b210__open_loop__lock"], 100.0, clusters=b210_cl40)},
        {"comparison": "B210 (40-frame cluster): GRPO vs 3-Step SFT BC", **paired_bootstrap_ci(arc["b210__grpo_4b__lock"], arc["b210__sft_3step_bc__lock"], 100.0, clusters=b210_cl40)},
        {"comparison": "B210 (40-frame cluster): GRPO vs FiLM-MCLDNN", **paired_bootstrap_ci(arc["b210__grpo_4b__lock"], arc["b210__film_mcldnn__lock"], 100.0, clusters=b210_cl40)},
        {"comparison": "Public RF: GRPO vs Retrained No-Reasoning", **paired_bootstrap_ci(arc["public__grpo_4b__lock"], arc["public__retrain_no_think__lock"], 100.0)},
    ]

    if not args.quiet:
        print_table(
            "Subband Probing Controllers (Public N=1200 | SIR Stress N=1200 | USRP B210 OTA Mixtures N=1000)",
            ["Controller", "Pub Prb", "Pub Lock%", "Pub rho64", "Str Lock%", "Str rho64", "B210 Prb", "B210 Lock%", "B210 rho64"],
            [
                [
                    r["controller"], f"{r['public_probes']:.2f}", f"{r['public_lock_pct']:.2f}", f"{r['public_rho64']:.4f}",
                    f"{r['stress_lock_pct']:.2f}", f"{r['stress_rho64']:.4f}",
                    f"{r['b210_probes']:.2f}", f"{r['b210_lock_pct']:.2f}", f"{r['b210_rho64']:.4f}",
                ]
                for r in t5_rows
            ],
        )
        print_table(
            "Unified Backbone Scaling & Paired Opposite-Instruction Flips",
            ["Backbone", "Pub Lock%", "Pub UnsNL%", "Pub Flip%", "B210 Lock%", "B210 UnsNL%", "B210 Flip%", "B210 rho64"],
            [
                [
                    r["backbone"], f"{r['public_lock_pct']:.2f}", f"{r['public_unseen_nl_pct']:.2f}", f"{r['public_flip_pct']:.2f}",
                    f"{r['b210_lock_pct']:.2f}", f"{r['b210_unseen_nl_pct']:.2f}", f"{r['b210_flip_pct']:.2f}", f"{r['b210_rho64']:.4f}",
                ]
                for r in t7_rows
            ],
        )
        print_table(
            "Simultaneous Dual-TX USRP B210 Over-the-Air Reception & Demodulation (N=300, 60 Cells)",
            ["Method", "Probes", "Lock%", "rho64", "rho1024", "Locked EVM%", "Locked SER%", "All SER%"],
            [
                [
                    r["method"], f"{r['probes']:.2f}", f"{r['lock_pct']:.2f}", f"{r['rho64']:.4f}",
                    f"{r['rho1024']:.4f}", f"{r['locked_evm_pct']:.2f}", f"{r['locked_ser_pct']:.2f}", f"{r['all_ser_pct']:.2f}",
                ]
                for r in t9_rows
            ],
        )
        print_table(
            "Single-V100 Dynamic-Batching Poisson Queue Replay (10,000 Arrivals)",
            ["Lambda (/s)", "Open Wait(s)", "Open Locks/s", "GRPO Wait(s)", "GRPO L_q", "GRPO Locks/s", "Exh Wait(s)", "Exh Locks/s"],
            [
                [
                    f"{r['lambda_scenes_s']:.1f}", f"{r['open_loop_wait_s']:.2f}", f"{r['open_loop_locks_s']:.3f}",
                    f"{r['grpo_wait_s']:.2f}", f"{r['grpo_lq']:.2f}", f"{r['grpo_locks_s']:.3f}",
                    f"{r['exhaustive_wait_s']:.2f}", f"{r['exhaustive_locks_s']:.3f}",
                ]
                for r in q_rows
            ],
        )

    if args.output_dir is not None:
        out_d = args.output_dir
        save_csv(out_d / "table4_open_loop_baselines.csv", t4_rows)
        save_csv(out_d / "table5_probing_controllers.csv", t5_rows)
        save_csv(out_d / "table7_backbone_scaling.csv", t7_rows)
        save_csv(out_d / "table8_component_ablations.csv", t8_rows)
        save_csv(out_d / "table9_simultaneous_b210_ota.csv", t9_rows)
        save_csv(out_d / "supp_table_s3_text_llms.csv", s3_rows)
        save_csv(out_d / "supp_table_s7_bootstrap_ci.csv", ci_rows)
        save_csv(out_d / "supp_table_s8_Simultaneous_by_mod.csv".lower(), s8_rows)
        save_csv(out_d / "supp_table_s9_queue_replay.csv", q_rows)
        (out_d / "v100_runtime_latency.json").write_text(json.dumps(lat, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
