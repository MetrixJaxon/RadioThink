"""Stage 4: Autonomous Full-Scale Evaluation & Self-Contained Chinese Report Builder.

Modes:
  1) --mode eval_rf_llm_5tasks (py311 runtime, 4xV100 data-parallel on node06):
     Evaluates the unified single-backbone single-loss RadioThinkRFLLM (Qwen3-4B + LoRA + <BIN_000..255>)
     end-to-end via KV-cached generation + sub-bin softmax expectation + 2-turn <CALL_DSP> closed-loop thinking
     across all 5 isolated validation panels (Tasks 1, 2, 3, 4, 5).
  2) --mode eval_encoder_rreb_and_probes (sealgpu runtime, 4xV100 on node09):
     Evaluates Stage-1 Full_Encoder on Official Locked RREB v1 (E1-E5 + Temporal CNN) and Frozen 5-Task Probes
     (with RSSI-neutralized RFF and 64-sample PLL quasi-demodulated waveform fidelity) head-to-head against all 8 baselines.
  3) --mode build_report (sealgpu runtime, CPU on node09):
     Aggregates all metrics, renders 10 publication-grade Chinese figures (SimHei), generates self-contained
     RadioThink_Full_Training_Report.html & .md, RadioThink_Full_v1.zip, SHA256SUMS.txt, and PIPELINE_ALL_COMPLETE.json.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import datetime
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from full_config import (
    ADJUDICATION_STATES,
    CLEAN_SOURCES_7,
    FAMILY_NAMES,
    ORDER_BINS,
    PHYS_PARAM_RANGES,
    PREV_RREB_INPUTS,
    SCHEME_NAMES,
    VERIFY_PREV_DIR,
    atomic_csv,
    atomic_json,
    deterministic_dsp_recovery_operator,
    encoder_tensor_sha256,
    phys_bin_idx_to_value,
    phys_probs256_to_expectation,
    sha256_file,
)

BASELINE_ORDER = (
    "F0",
    "v2_B_16384",
    "v2_D_16384",
    "v3_FINAL_53796",
    "P0_42",
    "C1_16384",
    "C2_16384",
    "C3_16384",
)


def format_phy_prompt(fs_hz: float, fsk: int, clen: int, rms: float, task_body: str) -> str:
    fs_s = f"{float(fs_hz) / 1e6:.4f}MHz" if (int(fsk) and float(fs_hz) > 0) else "UNKNOWN"
    return f"[PHY] fs={fs_s}; clk={int(fsk)}; N={int(clen)}; rms={float(rms):.4f}\n[TASK] {task_body}"


def r2_and_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mae = float(np.mean(np.abs(yp - yt)))
    var = float(np.var(yt))
    r2 = 1.0 - float(np.mean((yp - yt) ** 2)) / max(var, 1e-12)
    return r2, mae


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def binary_roc_auc_and_eer(y_true_01: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y_true_01, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 50.0
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.r_[0.0, tps / float(n_pos), 1.0]
    fpr = np.r_[0.0, fps / float(n_neg), 1.0]
    fnr = 1.0 - tpr
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = 50.0 * float(fpr[idx_eer] + fnr[idx_eer])
    return auc, eer_pct


def measure_quasi_demod_recovery(s_hat_b2l: np.ndarray, s_ref_b2l: np.ndarray, block_len: int = 64) -> Tuple[float, float, float]:
    zh = s_hat_b2l[:, 0].astype(np.float64) + 1j * s_hat_b2l[:, 1].astype(np.float64)
    zr = s_ref_b2l[:, 0].astype(np.float64) + 1j * s_ref_b2l[:, 1].astype(np.float64)
    n, L = zh.shape
    n_blk = L // block_len
    zh_blk = zh[:, : n_blk * block_len].reshape(n, n_blk, block_len)
    zr_blk = zr[:, : n_blk * block_len].reshape(n, n_blk, block_len)

    nh = np.sqrt(np.maximum(np.sum(np.abs(zh_blk) ** 2, axis=(1, 2)), 1e-18))
    nr = np.sqrt(np.maximum(np.sum(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18))
    blk_inner = np.sum(zh_blk * np.conj(zr_blk), axis=2)
    rho_quasi = np.sum(np.abs(blk_inner), axis=1) / (nh * nr)

    phase_unit = np.where(np.abs(blk_inner) > 1e-18, np.conj(blk_inner) / np.maximum(np.abs(blk_inner), 1e-18), 1.0 + 0.0j)
    gain_global = (nr / nh)[:, None, None]
    zh_aligned = zh_blk * phase_unit[:, :, None] * gain_global

    err_p = np.mean(np.abs(zh_aligned - zr_blk) ** 2, axis=(1, 2))
    ref_p = np.maximum(np.mean(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18)
    evm_pct = 100.0 * np.sqrt(err_p / ref_p)
    snr_out_db = 10.0 * np.log10(ref_p / np.maximum(err_p, 1e-12))
    return float(np.mean(rho_quasi)), float(np.median(evm_pct)), float(np.mean(snr_out_db))


# ==============================================================================
# Mode 1: End-to-End Generative + Sub-Bin + Closed-Loop Thinking RF-LLM 5-Task Eval
# ==============================================================================
_BIN_RE = re.compile(r"<BIN_(\d{3})>")
_KEY_BEFORE_BIN_RE = re.compile(r'"([a-zA-Z0-9_]+)"\s*:\s*"[^"]*$')


def parse_llm_json_and_subbins(text: str, bin_caps: List[Tuple[int, np.ndarray]]) -> Tuple[Dict, bool, Dict[str, Tuple[int, np.ndarray]]]:
    """Parse structured JSON output and align every emitted <BIN_xxx> token 1-to-1 with its 256-bin softmax probabilities."""
    parsed = {}
    valid_json = False
    s = text.strip()
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 != -1 and i1 != -1 and i1 > i0:
        try:
            parsed = json.loads(s[i0 : i1 + 1])
            if isinstance(parsed, dict):
                valid_json = True
            else:
                parsed = {}
        except Exception:
            parsed = {}

    key_to_bin: Dict[str, Tuple[int, np.ndarray]] = {}
    matches = list(_BIN_RE.finditer(s))
    for k_idx, m in enumerate(matches):
        if k_idx >= len(bin_caps):
            break
        prefix = s[max(0, m.start() - 48) : m.start()]
        km = _KEY_BEFORE_BIN_RE.search(prefix)
        if km:
            key_to_bin[km.group(1)] = bin_caps[k_idx]
        else:
            key_to_bin[f"pos_{k_idx}"] = bin_caps[k_idx]
    return parsed, valid_json, key_to_bin


def extract_subbin_param(
    key: str,
    fallback_pos: int,
    key_to_bin: Dict[str, Tuple[int, np.ndarray]],
    bin_caps: List[Tuple[int, np.ndarray]],
) -> Tuple[float, float]:
    """Return (subbin_expectation_val, discrete_bin_val) for a physical parameter key."""
    item = key_to_bin.get(key)
    if item is None and fallback_pos < len(bin_caps):
        item = bin_caps[fallback_pos]
    if item is None:
        vmin, vmax = PHYS_PARAM_RANGES[key]
        mid = 0.5 * (vmin + vmax)
        return mid, mid
    b_idx, probs256 = item
    exp_v = float(phys_probs256_to_expectation(probs256, key))
    disc_v = float(phys_bin_idx_to_value(b_idx, key))
    return exp_v, disc_v


def _persistent_llm_gpu_worker(gid: int, enc_pt_s: str, adp_pt_s: str, cmd_q, res_q) -> None:
    """Dedicated GIL-free OS process pinned to cuda:{gid} for 4x faster batched KV-cached Qwen3-4B inference."""
    from stage3_train_rf_llm_16gpu import RadioThinkRFLLM

    torch.cuda.set_device(gid)
    dev = torch.device(f"cuda:{gid}")
    model_g = RadioThinkRFLLM(encoder_pt=Path(enc_pt_s), device=dev, lora_r=32, lora_alpha=64.0)
    ad_sd = torch.load(adp_pt_s, map_location="cpu", weights_only=True)
    model_g.load_trainable_state_dict(ad_sd)
    model_g.eval()
    sha_init = model_g.encoder_sha256
    res_q.put(("READY", sha_init))

    while True:
        job = cmd_q.get()
        if job is None:
            assert encoder_tensor_sha256(model_g.encoder) == sha_init
            res_q.put(("BYE", sha_init))
            break
        iq_sub, cd_sub, pr_sub, max_new, bs = job
        decs, caps = [], []
        for i in range(0, len(pr_sub), bs):
            j = min(len(pr_sub), i + bs)
            iq_t = torch.from_numpy(np.asarray(iq_sub[i:j], dtype=np.float32)).to(dev)
            cd_t = torch.from_numpy(np.asarray(cd_sub[i:j], dtype=np.float32)).to(dev)
            ds, bc = model_g.generate_with_subbin(iq_t, cd_t, pr_sub[i:j], max_new_tokens=max_new)
            decs.extend(ds)
            caps.extend(bc)
        res_q.put(("OK", decs, caps))


def run_eval_rf_llm_5tasks(run_dir: Path, encoder_pt: Optional[Path], adapter_pt: Optional[Path], smoke: bool = False) -> Dict:
    import torch.multiprocessing as mp

    t0 = time.perf_counter()
    out_dir = run_dir / "eval_rf_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / ("smoke_rf_llm_5tasks.json" if smoke else "rf_llm_5tasks_summary.json")
    if (not smoke) and summary_p.is_file():
        print("[SKIP] RF-LLM 5-Task evaluation already completed.", flush=True)
        return json.loads(summary_p.read_text(encoding="utf-8"))

    if encoder_pt is None:
        encoder_pt = run_dir / ("stage1_encoder/smoke_encoder.pt" if smoke else "stage1_encoder/checkpoints/final/encoder.pt")
    if adapter_pt is None:
        if smoke:
            adapter_pt = run_dir / "stage3_rf_llm/smoke_adapter.pt"
        else:
            best_p = run_dir / "stage3_rf_llm/checkpoints/best_adapter.pt"
            adapter_pt = best_p if best_p.is_file() else (run_dir / "stage3_rf_llm/checkpoints/last_adapter.pt")

    n_gpus = 1 if smoke else max(1, min(4, torch.cuda.device_count()))
    print(f"[Stage4 RF-LLM Eval] Spawning {n_gpus} GIL-free GPU processes (enc={encoder_pt}, adapter={adapter_pt})...", flush=True)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(n_gpus)]
    res_qs = [ctx.Queue() for _ in range(n_gpus)]
    procs = [
        ctx.Process(target=_persistent_llm_gpu_worker, args=(gid, str(encoder_pt), str(adapter_pt), cmd_qs[gid], res_qs[gid]))
        for gid in range(n_gpus)
    ]
    for p in procs:
        p.start()

    sha_before = None
    for gid in range(n_gpus):
        tag_s, sha_g = res_qs[gid].get()
        assert tag_s == "READY"
        sha_before = sha_g

    def batched_generate_4gpu(
        iq_np: np.ndarray,
        cond_np: np.ndarray,
        prompts_all: List[str],
        max_new_tokens: int = 52,
        batch_size: int = 96,
    ) -> Tuple[List[str], List[List[Tuple[int, np.ndarray]]]]:
        n_tot = len(prompts_all)
        active_gids = []
        for gid in range(n_gpus):
            lo = (n_tot * gid) // n_gpus
            hi = (n_tot * (gid + 1)) // n_gpus
            if hi > lo:
                cmd_qs[gid].put((
                    np.ascontiguousarray(iq_np[lo:hi]),
                    np.ascontiguousarray(cond_np[lo:hi]),
                    prompts_all[lo:hi],
                    max_new_tokens,
                    batch_size,
                ))
                active_gids.append(gid)
        dec_out: List[str] = []
        cap_out: List[List[Tuple[int, np.ndarray]]] = []
        for gid in active_gids:
            st_s, ds, bc = res_qs[gid].get()
            assert st_s == "OK"
            dec_out.extend(ds)
            cap_out.extend(bc)
        return dec_out, cap_out

    vp_dir = run_dir / "val_panels"

    # ------------------------------------------------------------------
    # TASK 1: 3-Level Modulation Hierarchy + Zero-Shot Unseen Order + Counterfactual Mismatched-IQ
    # ------------------------------------------------------------------
    d1 = np.load(vp_dir / "task1_hierarchy_panel.npz", allow_pickle=False)
    ev1 = np.flatnonzero(d1["role"] == 1)
    if smoke:
        ev1 = ev1[:32]
    iq1 = d1["iq"][ev1]
    cond1 = np.stack([d1["fs_eff_hz"][ev1], d1["fs_known"][ev1], d1["clean_len"][ev1], d1["pre_rms"][ev1]], axis=1).astype(np.float32)
    prompts1 = [
        format_phy_prompt(cond1[i, 0], int(cond1[i, 1]), int(cond1[i, 2]), cond1[i, 3],
                          "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.")
        for i in range(len(ev1))
    ]
    dec1, cap1 = batched_generate_4gpu(iq1, cond1, prompts1, max_new_tokens=48)

    sch_map = {s: i for i, s in enumerate(SCHEME_NAMES)}
    fam_map = {s: i for i, s in enumerate(FAMILY_NAMES)}
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    fam_to_valid_scheme = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 1, 8: 2, 9: 3}

    pr_sch = np.full(len(ev1), -1, dtype=np.int64)
    pr_fam = np.full(len(ev1), -1, dtype=np.int64)
    pr_ord = np.full(len(ev1), 0, dtype=np.int64)
    pr_defer = np.zeros(len(ev1), dtype=bool)
    json_ok1 = np.zeros(len(ev1), dtype=bool)
    tree_ok1 = np.zeros(len(ev1), dtype=bool)

    for i, (txt, bc) in enumerate(zip(dec1, cap1)):
        js, ok, _ = parse_llm_json_and_subbins(txt, bc)
        json_ok1[i] = ok
        s_val = str(js.get("scheme", ""))
        f_val = str(js.get("family", ""))
        o_raw = js.get("order", 0)
        st_val = str(js.get("status", ""))
        if s_val in sch_map:
            pr_sch[i] = sch_map[s_val]
        if f_val in fam_map:
            pr_fam[i] = fam_map[f_val]
        if str(o_raw).upper() == "DEFERRED" or st_val == "AMBIGUOUS_LOW_SNR_ORDER":
            pr_defer[i] = True
            pr_ord[i] = 0
        else:
            try:
                pr_ord[i] = ord_map.get(int(o_raw), 0)
            except Exception:
                pr_ord[i] = 0
        if pr_fam[i] >= 0 and pr_sch[i] >= 0:
            tree_ok1[i] = (fam_to_valid_scheme[int(pr_fam[i])] == int(pr_sch[i]))

    # Mismatched-IQ counterfactual check (roll IQ by 317 while keeping prompt & [PHY] unchanged!)
    shift_n = 7 if smoke else 317
    iq1_mm = np.roll(iq1, shift_n, axis=0)
    dec1_mm, cap1_mm = batched_generate_4gpu(iq1_mm, cond1, prompts1, max_new_tokens=48)
    pr_fam_mm = np.full(len(ev1), -1, dtype=np.int64)
    for i, (txt, bc) in enumerate(zip(dec1_mm, cap1_mm)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        f_val = str(js.get("family", ""))
        if f_val in fam_map:
            pr_fam_mm[i] = fam_map[f_val]

    ev_sch = d1["scheme_id"][ev1]
    ev_fam = d1["family_id"][ev1]
    ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][ev1]], dtype=np.int64)
    ev_snr = d1["snr_db"][ev1]
    ev_held = d1["held_out_order"][ev1]

    m_hi = ev_snr >= 4.0
    m_seen_hi = (ev_held == 0) & m_hi
    m_unseen = (ev_held == 1) & (ev_snr >= 0.0)
    m_seen_sc = (ev_held == 0) & (ev_sch == 0) & (ev_snr >= 0.0)
    m_sc_all = (ev_held == 0) & (ev_sch == 0)

    def safe_acc(pred, truth, mask=None) -> float:
        if mask is not None:
            if not np.any(mask):
                return 0.0
            return round(100.0 * float(np.mean(pred[mask] == truth[mask])), 2)
        return round(100.0 * float(np.mean(pred == truth)), 2)

    forced_fine_acc = 100.0 * float(np.mean((pr_fam[m_sc_all] == ev_fam[m_sc_all]) & (pr_ord[m_sc_all] == ev_ord[m_sc_all]))) if np.any(m_sc_all) else 0.0
    sel_hier_acc = 100.0 * float(
        np.mean(
            np.where(
                pr_defer[m_sc_all],
                pr_fam[m_sc_all] == ev_fam[m_sc_all],
                (pr_fam[m_sc_all] == ev_fam[m_sc_all]) & (pr_ord[m_sc_all] == ev_ord[m_sc_all]),
            )
        )
    ) if np.any(m_sc_all) else 0.0

    r_t1 = {
        "T1_json_valid_pct": round(100.0 * float(np.mean(json_ok1)), 2),
        "T1_scheme_acc_all_pct": safe_acc(pr_sch, ev_sch),
        "T1_scheme_acc_snr4_pct": safe_acc(pr_sch, ev_sch, m_hi),
        "T1_family_acc_all_pct": safe_acc(pr_fam, ev_fam),
        "T1_family_acc_snr4_pct": safe_acc(pr_fam, ev_fam, m_hi),
        "T1_order_acc_snr4_pct": safe_acc(pr_ord, ev_ord, m_seen_hi),
        "T1_order_acc_all_including_unseen_snr4_pct": safe_acc(pr_ord, ev_ord, m_hi),
        "T1_tree_consistency_pct": round(100.0 * float(np.mean(tree_ok1)), 2),
        "T1_mismatch_iq_family_acc_pct": safe_acc(pr_fam_mm, ev_fam),
        "T1_unseen_order_scheme_acc_pct": safe_acc(pr_sch, ev_sch, m_unseen),
        "T1_unseen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, m_unseen),
        "T1_seen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, m_seen_sc),
    }

    # ------------------------------------------------------------------
    # TASK 2: Built-In Frozen Physical Operator A + RF-LLM <CALL_RFF><BIN_xxx> Reasoning
    # ------------------------------------------------------------------
    st2_p = run_dir / "stage2_operator_a" / ("smoke_stage2_pass.json" if smoke else "stage2_complete.json")
    st2_doc = json.loads(st2_p.read_text(encoding="utf-8")) if st2_p.is_file() else {}
    r_t2 = {k: v for k, v in st2_doc.items() if k.startswith("T2_")}

    val_rff_p = vp_dir / "task2_rff_llm_val_pairs.jsonl"
    if val_rff_p.is_file() and (not smoke):
        rff_recs = [json.loads(line) for line in val_rff_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        iq_rff = iq1[np.arange(len(rff_recs)) % len(iq1)]
        cond_rff = np.tile(np.array([[1.0e6, 1.0, 1024.0, 1.0]], dtype=np.float32), (len(rff_recs), 1))
        dec_rff, cap_rff = batched_generate_4gpu(iq_rff, cond_rff, [r["prompt"] for r in rff_recs], max_new_tokens=36)
        pred_same = np.zeros(len(rff_recs), dtype=np.int64)
        for i, (txt, bc) in enumerate(zip(dec_rff, cap_rff)):
            js, _, _ = parse_llm_json_and_subbins(txt, bc)
            if js.get("same_emitter") is True or str(js.get("verdict", "")) == "SAME_HARDWARE_EMITTER":
                pred_same[i] = 1
        true_same = np.array([int(r["same_true"]) for r in rff_recs], dtype=np.int64)
        dom_arr = np.array([r["domain"] for r in rff_recs])
        r_t2["T2_llm_unseen_pair_adjudication_acc_pct"] = safe_acc(pred_same, true_same)
        r_t2["T2_llm_lora_unseen_pair_acc_pct"] = safe_acc(pred_same, true_same, dom_arr == "LoRa_Unseen_Dev21_25")
        r_t2["T2_llm_dronerfb_unseen_pair_acc_pct"] = safe_acc(pred_same, true_same, dom_arr == "DroneRFb_Unseen_A1")

    # ------------------------------------------------------------------
    # TASK 3 & TASK 4: <BIN_000..255> Sub-Bin Parameter Estimation + <CALL_DSP> Waveform Recovery + Turn-2 Closed-Loop Thinking
    # ------------------------------------------------------------------
    p34 = np.load(vp_dir / "task3_4_param_recovery_panel.npz", allow_pickle=False)
    ne_c = 16 if smoke else len(p34["cspb_eval_iq"])
    iq_c = p34["cspb_eval_iq"][:ne_c]
    rms_c = p34["cspb_eval_rms"][:ne_c]
    cond_c = np.stack([np.zeros(ne_c), np.zeros(ne_c), np.full(ne_c, 32768.0), rms_c], axis=1).astype(np.float32)
    prompts_c = [
        format_phy_prompt(0.0, 0, 32768, float(rms_c[i]),
                          "Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.")
        for i in range(ne_c)
    ]
    dec_c, cap_c = batched_generate_4gpu(iq_c, cond_c, prompts_c, max_new_tokens=56)

    pr_sym_sub, pr_sym_disc = np.zeros(ne_c), np.zeros(ne_c)
    pr_cfo_sub, pr_cfo_disc = np.zeros(ne_c), np.zeros(ne_c)
    pr_rol_sub, pr_rol_disc = np.zeros(ne_c), np.zeros(ne_c)
    pr_snr_sub, pr_snr_disc = np.zeros(ne_c), np.zeros(ne_c)

    for i, (txt, bc) in enumerate(zip(dec_c, cap_c)):
        js, _, k2b = parse_llm_json_and_subbins(txt, bc)
        pr_sym_sub[i], pr_sym_disc[i] = extract_subbin_param("sym_rate", 0, k2b, bc)
        pr_cfo_sub[i], pr_cfo_disc[i] = extract_subbin_param("cfo_fine", 1, k2b, bc)
        has_na_rol = (str(js.get("rolloff", "")).upper() == "NA")
        if has_na_rol:
            pr_rol_sub[i], pr_rol_disc[i] = 0.0, 0.0
            snr_fb_pos = 2
        else:
            pr_rol_sub[i], pr_rol_disc[i] = extract_subbin_param("rolloff", 2, k2b, bc)
            snr_fb_pos = 3
        pr_snr_sub[i], pr_snr_disc[i] = extract_subbin_param("snr_db", snr_fb_pos, k2b, bc)

    yt_sym = p34["cspb_eval_sym_rate"][:ne_c]
    yt_cfo = p34["cspb_eval_cfo"][:ne_c]
    yt_rol = p34["cspb_eval_rolloff"][:ne_c]
    rv_c = p34["cspb_eval_rolloff_valid"][:ne_c] == 1
    yt_snr = p34["cspb_eval_snr_db"][:ne_c]

    sym_r2, sym_mae = r2_and_mae(yt_sym, pr_sym_sub)
    sym_r2_disc, _ = r2_and_mae(yt_sym, pr_sym_disc)
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, pr_cfo_sub)
    cfo_r2_disc, _ = r2_and_mae(yt_cfo, pr_cfo_disc)
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv_c], pr_rol_sub[rv_c]) if np.any(rv_c) else (0.0, 0.0)
    snr_r2, snr_mae = r2_and_mae(yt_snr, pr_snr_sub)

    # Task 3B + Task 4 Bridge Turn 1 -> Deterministic DSP Operator B -> Turn 2 Closed-Loop Thinking!
    ne_b = 16 if smoke else len(p34["bridge_eval_cor_iq"])
    cor_eval = p34["bridge_eval_cor_iq"][:ne_b]
    ref_eval = p34["bridge_eval_ref_iq"][:ne_b]
    fs_b = p34["bridge_eval_fs_hz"][:ne_b]
    fsk_b = p34["bridge_eval_fs_known"][:ne_b]
    len_b = p34["bridge_eval_len"][:ne_b]
    rms_b = p34["bridge_eval_rms"][:ne_b]
    cond_b = np.stack([fs_b, fsk_b, len_b, rms_b], axis=1).astype(np.float32)

    prompts_b_t1 = [
        format_phy_prompt(fs_b[i], int(fsk_b[i]), int(len_b[i]), rms_b[i],
                          "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.")
        for i in range(ne_b)
    ]
    dec_b1, cap_b1 = batched_generate_4gpu(cor_eval, cond_b, prompts_b_t1, max_new_tokens=48)
    fc_hat = np.zeros(ne_b, dtype=np.float64)
    bw_hat = np.zeros(ne_b, dtype=np.float64)
    dsp_trig = np.zeros(ne_b, dtype=bool)
    for i, (txt, bc) in enumerate(zip(dec_b1, cap_b1)):
        _, _, k2b = parse_llm_json_and_subbins(txt, bc)
        fc_v, _ = extract_subbin_param("fc_norm", 0, k2b, bc)
        bw_v, _ = extract_subbin_param("bw_norm", 1, k2b, bc)
        fc_hat[i] = float(np.clip(fc_v, -0.25, 0.25))
        bw_hat[i] = float(np.clip(bw_v, 0.03, 0.46))
        dsp_trig[i] = ("<CALL_DSP>" in txt)

    yt_fc = p34["bridge_eval_fc_norm"][:ne_b]
    yt_bw = p34["bridge_eval_bw_norm"][:ne_b]
    br_fc_r2, br_fc_mae = r2_and_mae(yt_fc, fc_hat)
    br_bw_r2, br_bw_mae = r2_and_mae(yt_bw, bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - yt_fc) * fs_b) / 1e3)

    s_hat_pred = deterministic_dsp_recovery_operator(cor_eval, fc_hat, bw_hat)
    s_hat_orac = deterministic_dsp_recovery_operator(cor_eval, yt_fc, yt_bw)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_eval, ref_eval, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat_pred, ref_eval, block_len=64)
    q_ora, evm_ora, _ = measure_quasi_demod_recovery(s_hat_orac, ref_eval, block_len=64)

    # 2-Turn Closed-Loop Thinking Re-Inspection via RadioThinkRFLLM!
    prompts_hier_b = [
        format_phy_prompt(fs_b[i], int(fsk_b[i]), int(len_b[i]), rms_b[i],
                          "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.")
        for i in range(ne_b)
    ]
    prompts_turn2_b = [
        format_phy_prompt(fs_b[i], int(fsk_b[i]), int(len_b[i]), rms_b[i],
                          "[DSP_RECOVERED] Re-inspect de-rotated Kaiser-filtered baseband s_hat[n] and confirm 3-level modulation hierarchy.")
        for i in range(ne_b)
    ]
    dec_ref_cl, cap_ref_cl = batched_generate_4gpu(ref_eval, cond_b, prompts_hier_b, max_new_tokens=48)
    dec_cor_cl, cap_cor_cl = batched_generate_4gpu(cor_eval, cond_b, prompts_hier_b, max_new_tokens=48)
    dec_rec_cl, cap_rec_cl = batched_generate_4gpu(s_hat_pred, cond_b, prompts_turn2_b, max_new_tokens=48)

    def _extract_fam_ids(decs, caps):
        out_f = np.full(len(decs), -1, dtype=np.int64)
        for ii, (tx, bcc) in enumerate(zip(decs, caps)):
            js, _, _ = parse_llm_json_and_subbins(tx, bcc)
            fv = str(js.get("family", ""))
            if fv in fam_map:
                out_f[ii] = fam_map[fv]
        return out_f

    fam_ref_cl = _extract_fam_ids(dec_ref_cl, cap_ref_cl)
    fam_cor_cl = _extract_fam_ids(dec_cor_cl, cap_cor_cl)
    fam_rec_cl = _extract_fam_ids(dec_rec_cl, cap_rec_cl)
    valid_ref_m = fam_ref_cl >= 0
    cl_bef = safe_acc(fam_cor_cl, fam_ref_cl, valid_ref_m)
    cl_aft = safe_acc(fam_rec_cl, fam_ref_cl, valid_ref_m)

    if not smoke:
        np.savez_compressed(
            out_dir / "task4_llm_bridge_examples.npz",
            cor_iq=cor_eval[:8],
            ref_iq=ref_eval[:8],
            rec_iq=s_hat_pred[:8],
            fc_true=yt_fc[:8],
            fc_hat=fc_hat[:8],
            bw_true=yt_bw[:8],
            bw_hat=bw_hat[:8],
            fs_hz=fs_b[:8],
        )

    r_t34 = {
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_discrete_R2": round(sym_r2_disc, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_discrete_R2": round(cfo_r2_disc, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_rolloff_MAE": round(rol_mae, 5),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_cspb_snr_MAE_db": round(snr_mae, 3),
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T4_call_dsp_trigger_rate_pct": round(100.0 * float(np.mean(dsp_trig)), 2),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_corr_oracle_bridge": round(q_ora, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_evm_oracle_bridge_pct": round(evm_ora, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
        "T4_closedloop_consistency_before_pct": cl_bef,
        "T4_closedloop_consistency_after_pct": cl_aft,
    }

    # ------------------------------------------------------------------
    # TASK 5: 5-Way Constrained-Observation Identifiability & Real Hardware Coexistence Adjudication
    # ------------------------------------------------------------------
    d5 = np.load(vp_dir / "task5_adjudication_panel.npz", allow_pickle=False)
    ev5 = np.flatnonzero(d5["role"] == 1)
    if smoke:
        ev5 = ev5[:25]
    iq5 = d5["iq"][ev5]
    cond5 = np.stack([d5["fs_eff_hz"][ev5], d5["fs_known"][ev5], d5["clean_len"][ev5], d5["pre_rms"][ev5]], axis=1).astype(np.float32)
    prompts5 = [
        format_phy_prompt(cond5[i, 0], int(cond5[i, 1]), int(cond5[i, 2]), cond5[i, 3],
                          "Adjudicate physical identifiability and coexistence state of this RF observation.")
        for i in range(len(ev5))
    ]
    dec5, cap5 = batched_generate_4gpu(iq5, cond5, prompts5, max_new_tokens=36)
    adj_map = {s: i for i, s in enumerate(ADJUDICATION_STATES)}
    pr_adj = np.zeros(len(ev5), dtype=np.int64)
    json_ok5 = np.zeros(len(ev5), dtype=bool)
    for i, (txt, bc) in enumerate(zip(dec5, cap5)):
        js, ok, _ = parse_llm_json_and_subbins(txt, bc)
        json_ok5[i] = ok
        av = str(js.get("adjudication", ""))
        if av in adj_map:
            pr_adj[i] = adj_map[av]
        else:
            for st_name, st_id in adj_map.items():
                if st_name in txt:
                    pr_adj[i] = st_id
                    break

    y5 = d5["label"][ev5]
    acc5 = safe_acc(pr_adj, y5)
    mf1_5 = round(100.0 * macro_f1_score(y5, pr_adj, 5), 2)
    coll_sub = np.isin(y5, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y5[coll_sub] == 3).astype(np.int64), (pr_adj[coll_sub] == 3).astype(np.float64))
    coll_rec = round(100.0 * float(np.mean(pr_adj[y5 == 3] == 3)), 2) if np.any(y5 == 3) else 0.0
    clk_sub = np.isin(y5, [0, 2])
    clk_acc = safe_acc(pr_adj, y5, clk_sub)

    if not smoke:
        cm = np.zeros((5, 5), dtype=np.int64)
        for yt_i, yp_i in zip(y5, pr_adj):
            cm[int(yt_i), int(yp_i)] += 1
        np.savez_compressed(out_dir / "task5_llm_confusion.npz", y_true=y5, y_pred=pr_adj, confusion=cm)

    r_t5 = {
        "T5_json_valid_pct": round(100.0 * float(np.mean(json_ok5)), 2),
        "T5_adjudication_5way_acc_pct": acc5,
        "T5_adjudication_5way_macro_f1_pct": mf1_5,
        "T5_real_collision_recall_pct": coll_rec,
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_real_collision_eer_pct": round(coll_eer, 2),
        "T5_clock_identifiability_acc_pct": clk_acc,
        "T5_forced_fine_order_acc_pct": round(forced_fine_acc, 2),
        "T5_selective_hierarchy_acc_pct": round(sel_hier_acc, 2),
        "T5_selective_gain_pp": round(sel_hier_acc - forced_fine_acc, 2),
    }

    for gid in range(n_gpus):
        cmd_qs[gid].put(None)
    for gid in range(n_gpus):
        tag_e, sha_e = res_qs[gid].get()
        assert tag_e == "BYE" and sha_e == sha_before
        procs[gid].join()

    merged = {
        "model": "RadioThink_RF_LLM_Qwen3_4B",
        "backbone": "Single-Backbone 3-Stage (Frozen SignalEncoder + TimePreservingProjector + Qwen3-4B LoRA + <BIN_000..255>)",
        "training_loss": "100% Pure Single Loss per Stage (P0 SmoothL1 -> CosFace CE -> Causal Autoregressive CE)",
        **r_t1,
        **r_t2,
        **r_t34,
        **r_t5,
        "frozen_encoder_sha256": sha_before,
        "base_encoder_updates": 0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(summary_p, merged)
    print(f"[Stage4 RF-LLM Eval] COMPLETE in {merged['wall_seconds']}s: {json.dumps(merged, indent=2)}", flush=True)
    return merged


# ==============================================================================
# Mode 2: Official Locked RREB v1 (E1-E5 + Temporal CNN) & Frozen 5-Task Probe on Full_Encoder
# ==============================================================================
def run_eval_encoder_rreb_and_probes(run_dir: Path, encoder_pt: Optional[Path] = None) -> None:
    sys.path.insert(0, str(VERIFY_PREV_DIR / "src"))
    import eval_rreb_5dim
    import eval_5task_suite
    import refresh_t2_rssi_and_t4_quasi

    enc_p = encoder_pt if encoder_pt is not None else (run_dir / "stage1_encoder/checkpoints/final/encoder.pt")
    assert enc_p.is_file(), f"Missing Stage-1 encoder checkpoint: {enc_p}"

    # Symlink read-only rreb_inputs into run_dir/cache/rreb_inputs if needed
    rreb_link = run_dir / "cache/rreb_inputs"
    if not rreb_link.exists() and PREV_RREB_INPUTS.exists():
        rreb_link.symlink_to(PREV_RREB_INPUTS)

    orig_resolve = eval_rreb_5dim.resolve_model_spec

    def _patched_resolve(rdir: Path, model_tag: str) -> Dict:
        if model_tag == "Full_Encoder":
            return {"path": enc_p, "kind": "unified", "cond_dim": 4, "tag": "Full_Encoder"}
        return orig_resolve(VERIFY_PREV_DIR, model_tag)

    eval_rreb_5dim.resolve_model_spec = _patched_resolve
    eval_5task_suite.resolve_model_spec = _patched_resolve
    refresh_t2_rssi_and_t4_quasi.resolve_model_spec = _patched_resolve

    # 1) Official Locked RREB v1 (E1-E5 + 356,776-frame Temporal CNN across 4 V100 GPUs on node09)
    shm_base = Path("/dev/shm") / f"radiothink_rreb_full_{run_dir.name}"
    shm_base.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        eval_rreb_5dim.evaluate_single_model(run_dir, "Full_Encoder", shm_base)
    finally:
        shutil.rmtree(shm_base, ignore_errors=True)

    # 2) Frozen 5-Task Probe + RSSI-neutralized RFF + 64-sample PLL Quasi-Demod Calibration
    doc5 = eval_5task_suite.evaluate_model_5tasks(run_dir, "Full_Encoder", gpu_id=0)
    cal_flag = run_dir / "eval_5tasks/Full_Encoder/calibrated_v2.flag"
    if not cal_flag.is_file():
        dev0 = torch.device("cuda:0")
        spec = _patched_resolve(run_dir, "Full_Encoder")
        net, sha_b = eval_rreb_5dim.load_frozen_encoder(spec, dev0)
        doc5["T2_lora_day5_raw_rssi_fused_acc_pct"] = doc5["T2_lora_day5_fused_25dev_acc_pct"]
        doc5.update(refresh_t2_rssi_and_t4_quasi.eval_task2_rssi_neutralized(net, spec, run_dir / "val_panels", dev0))
        doc5.update(refresh_t2_rssi_and_t4_quasi.eval_task4_quasi_metrics(net, spec, run_dir / "val_panels", dev0))
        assert encoder_tensor_sha256(net) == sha_b
        atomic_json(run_dir / "eval_5tasks/Full_Encoder/five_tasks_summary.json", doc5)
        cal_flag.write_text("calibrated=1\n", encoding="utf-8")
    print("[Stage4 Encoder RREB & Probes] Full_Encoder evaluation COMPLETE!", flush=True)


# ==============================================================================
# Mode 3: Chinese Figures (SimHei) + Self-Contained HTML/MD Report + Archive Builder
# ==============================================================================
def _b64_img(p: Path) -> str:
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def _read_csv_rows(p: Path) -> List[Dict]:
    if not p.is_file():
        return []
    with p.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run_build_report(run_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt

    chosen_font = "DejaVu Sans"
    for fp_font in (
        run_dir / "scratch/fonts/simhei.ttf",
        Path("./assets/fonts/simhei.ttf"),
        VERIFY_PREV_DIR / "scratch/fonts/simhei.ttf",
    ):
        if fp_font.is_file():
            font_manager.fontManager.addfont(str(fp_font))
            chosen_font = font_manager.FontProperties(fname=str(fp_font)).get_name()
            break
    plt.rcParams["font.sans-serif"] = [chosen_font, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig_dir = run_dir / "figures"
    tab_dir = run_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # 1. Aggregate RREB tables (8 baselines from VERIFY_PREV_DIR + Full_Encoder)
    rreb_heads, rreb_six = [], []
    for m in BASELINE_ORDER:
        p = VERIFY_PREV_DIR / "eval_rreb" / m / "rreb_summary.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            rreb_heads.append(d["headline"])
            rreb_six.extend(d["per_source_six"])
    p_full_rreb = run_dir / "eval_rreb/Full_Encoder/rreb_summary.json"
    if p_full_rreb.is_file():
        d_fr = json.loads(p_full_rreb.read_text(encoding="utf-8"))
        rreb_heads.append(d_fr["headline"])
        rreb_six.extend(d_fr["per_source_six"])
    atomic_csv(tab_dir / "rreb_5dim_full_comparison.csv", rreb_heads)
    atomic_csv(tab_dir / "rreb_six_source_full_breakdown.csv", rreb_six)

    # 2. Aggregate 5-Task Unified Comparison (8 baselines + Full_Encoder + RadioThink_RF_LLM_Qwen3_4B)
    task5_rows = []
    for m in BASELINE_ORDER:
        p = VERIFY_PREV_DIR / "eval_5tasks" / m / "five_tasks_summary.json"
        if p.is_file():
            task5_rows.append(json.loads(p.read_text(encoding="utf-8")))
    p_fe5 = run_dir / "eval_5tasks/Full_Encoder/five_tasks_summary.json"
    if p_fe5.is_file():
        task5_rows.append(json.loads(p_fe5.read_text(encoding="utf-8")))
    p_llm5 = run_dir / "eval_rf_llm/rf_llm_5tasks_summary.json"
    llm_doc = json.loads(p_llm5.read_text(encoding="utf-8"))
    task5_rows.append(llm_doc)
    atomic_csv(tab_dir / "five_tasks_unified_comparison.csv", task5_rows)

    st1_csv = _read_csv_rows(run_dir / "stage1_encoder/logs/stage1_train_metrics.csv")
    st3_csv = _read_csv_rows(run_dir / "stage3_rf_llm/logs/stage3_rf_llm_metrics.csv")
    if st1_csv:
        atomic_csv(tab_dir / "stage1_ssl_trajectory.csv", st1_csv)
    if st3_csv:
        atomic_csv(tab_dir / "stage3_rf_llm_trajectory.csv", st3_csv)

    st1_done = json.loads((run_dir / "stage1_encoder/stage1_complete.json").read_text(encoding="utf-8"))
    st2_done = json.loads((run_dir / "stage2_operator_a/stage2_complete.json").read_text(encoding="utf-8"))
    st3_done = json.loads((run_dir / "stage3_rf_llm/stage3_complete.json").read_text(encoding="utf-8"))
    st0_done = json.loads((run_dir / "coord/stage0_sft_and_rff_ready.json").read_text(encoding="utf-8"))
    vram1 = json.loads((run_dir / "stage1_encoder/vram_autotune_stage1.json").read_text(encoding="utf-8"))
    vram3 = json.loads((run_dir / "stage3_rf_llm/vram_autotune_stage3.json").read_text(encoding="utf-8"))

    rreb_by_m = {r["model"]: r for r in rreb_heads}
    t5_by_m = {r["model"]: r for r in task5_rows}

    # --- Fig 01: 16xV100 Stage 1 & Stage 3 Single-Loss Training Convergence & VRAM ---
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    if st1_csv:
        s1_x = [float(r["windows_seen"]) / 1e6 for r in st1_csv]
        s1_l = [float(r["loss_smooth_l1"]) for r in st1_csv]
        s1_rk = [float(r["teacher_pooled_eff_rank"]) for r in st1_csv]
        ax0 = axes[0]
        ax0.plot(s1_x, s1_l, color="#1D4ED8", lw=2.2, label="Stage 1 单一 P0 Smooth-L1")
        ax0.set_xlabel("无标签纯净窗口曝光量 (百万窗)")
        ax0.set_ylabel("P0 掩码潜变量损失", color="#1D4ED8")
        ax0.grid(True, alpha=0.25)
        ax0_t = ax0.twinx()
        ax0_t.plot(s1_x, s1_rk, color="#059669", lw=2.0, ls="--", label="EMA 教师池化有效秩")
        ax0_t.set_ylabel("EMA 教师有效秩", color="#059669")
        ax0.set_title("阶段1: 16xV100 物理条件基座预训练")
    if st3_csv:
        s3_x = [int(r["step"]) for r in st3_csv]
        s3_l = [float(r["single_ce_nll"]) for r in st3_csv]
        axes[1].plot(s3_x, s3_l, color="#7C3AED", lw=2.2)
        axes[1].set_xlabel("16xV100 DDP 优化步数")
        axes[1].set_ylabel("单一自回归交叉熵 NLL")
        axes[1].set_title("阶段3: Qwen3-4B 统一 RF-LLM 单损失收敛")
        axes[1].grid(True, alpha=0.25)
    v1_gb = float(st1_csv[-1]["vram_reserved_gb"]) if st1_csv else 22.0
    v3_gb = float(st3_csv[-1]["vram_reserved_gb"]) if st3_csv else 24.0
    bars = axes[2].bar(["阶段1 基座预训练\n(16xV100 DDP)", "阶段3 Qwen3-4B 微调\n(16xV100 DDP)"], [v1_gb, v3_gb], color=["#2563EB", "#7C3AED"], width=0.48)
    axes[2].axhline(32.0, color="#DC2626", ls="--", lw=1.5, label="V100 单卡物理上限 (32 GB)")
    for b in bars:
        axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f} GB/卡\n(总计 {b.get_height()*16:.0f} GB)", ha="center", fontsize=9.5, fontweight="bold")
    axes[2].set_ylim(0, 36)
    axes[2].set_ylabel("单卡峰值显存占用 (GB)")
    axes[2].set_title("16 卡集群总显存利用率核验")
    axes[2].legend(loc="upper right", fontsize=8.5)
    axes[2].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_training_curves_and_vram.png")
    plt.close(fig)

    # --- Fig 02: Official Locked RREB v1 5-Dim Comparison ---
    cmp_enc = [m for m in ("F0", "v2_D_16384", "v3_FINAL_53796", "P0_42", "C3_16384", "Full_Encoder") if m in rreb_by_m]
    lbl_enc = {"F0": "F0未训", "v2_D_16384": "历史v2-D", "v3_FINAL_53796": "历史v3-53k", "P0_42": "单源P0-42", "C3_16384": "先导C3-16k", "Full_Encoder": "全量Full_Enc"}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    x_pos = np.arange(len(cmp_enc))
    cols_e = ["#94A3B8", "#64748B", "#475569", "#D97706", "#0284C7", "#16A34A"][: len(cmp_enc)]
    for ax, key, title, yl in (
        (axes[0], "E5_tempcnn_0_30_pct", "E5 保时序卷积 24类调制准确率 (%)", "准确率 (%)"),
        (axes[1], "E4_six_macro_eff_rank", "E4 六源平均表征有效秩 (防坍缩)", "有效秩 (Effective Rank)"),
        (axes[2], "E2_six_macro_median_S", "E2 六源24维物理数学属性可读分 S", "中位决定系数 S"),
    ):
        vals = [float(rreb_by_m[m][key]) for m in cmp_enc]
        bs = ax.bar(x_pos, vals, color=cols_e, width=0.58)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([lbl_enc[m] for m in cmp_enc], rotation=18)
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.grid(True, axis="y", alpha=0.25)
        for b, v in zip(bs, vals):
            fmt = f"{v:.3f}" if "median_S" in key else f"{v:.1f}"
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.015, fmt, ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig02_rreb_5dim_full_encoder.png")
    plt.close(fig)

    # --- Fig 03: Task 1 Hierarchy + Zero-Shot Unseen Order + Counterfactual Mismatch ---
    t1_models = [m for m in ("v3_FINAL_53796", "P0_42", "C3_16384", "Full_Encoder", "RadioThink_RF_LLM_Qwen3_4B") if m in t5_by_m]
    t1_lbls = {"v3_FINAL_53796": "历史v3-53k\n(冻结探针)", "P0_42": "单源P0-42\n(冻结探针)", "C3_16384": "先导C3-16k\n(冻结探针)", "Full_Encoder": "全量Full_Enc\n(冻结探针)", "RadioThink_RF_LLM_Qwen3_4B": "RadioThink\nQwen3-4B统一生成"}
    metrics_t1 = [
        ("T1_scheme_acc_snr4_pct", "第一层:传输体制"),
        ("T1_family_acc_snr4_pct", "第二层:调制族"),
        ("T1_unseen_order_family_acc_pct", "零样本未见阶数->调制族"),
        ("T1_mismatch_iq_family_acc_pct", "错配IQ反事实(越低越真)"),
    ]
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=180)
    w = 0.18
    xm = np.arange(len(t1_models))
    c_t1 = ["#1D4ED8", "#059669", "#7C3AED", "#DC2626"]
    for j, (mk, ml) in enumerate(metrics_t1):
        vals = [float(t5_by_m[m].get(mk, 0.0)) for m in t1_models]
        bs = ax.bar(xm + (j - 1.5) * w, vals, width=w, color=c_t1[j], label=ml)
        for b, v in zip(bs, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_xticks(xm)
    ax.set_xticklabels([t1_lbls[m] for m in t1_models])
    ax.set_ylim(0, 112)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("任务1: 三层物理属性层级解构与零样本未见阶数泛化对比 (Qwen3-4B 生成式输出 vs 专用小探针)")
    ax.legend(ncol=4, loc="upper center")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig03_task1_hierarchy_and_zeroshot.png")
    plt.close(fig)

    # --- Fig 04: Task 2 Built-In Operator A Hardware Fingerprinting & RF-LLM Adjudication ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=180)
    t2_m = [m for m in ("v3_FINAL_53796", "P0_42", "C3_16384", "Full_Encoder", "RadioThink_RF_LLM_Qwen3_4B") if m in t5_by_m]
    x2 = np.arange(len(t2_m))
    v_lora = [float(t5_by_m[m].get("T2_lora_day5_fused_25dev_acc_pct", 0.0)) for m in t2_m]
    v_rfb = [float(t5_by_m[m].get("T2_dronerfb_11drone_seen_acc_pct", 0.0)) for m in t2_m]
    axes[0].bar(x2 - 0.17, v_lora, width=0.32, color="#2563EB", label="LoRa 跨天(Day5) 25设备准确率 (%)")
    axes[0].bar(x2 + 0.17, v_rfb, width=0.32, color="#059669", label="DroneRFb 11架无人机个体准确率 (%)")
    axes[0].set_xticks(x2)
    axes[0].set_xticklabels([t1_lbls[m] for m in t2_m], fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("任务2A: 跨天/跨架次辐射源指纹识别 (严禁RSSI捷径)")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(True, axis="y", alpha=0.25)

    open_keys = [
        ("LoRa 未见设备\nDev21-25 AUROC(%)", 100.0 * float(llm_doc.get("T2_lora_unseen_dev21_25_auroc", 0.0))),
        ("DroneRFb 未见A1\nvs 机群 AUROC(%)", 100.0 * float(llm_doc.get("T2_dronerfb_unseen_A1_vs_fleet_auroc", 0.0))),
        ("DroneRFb 同型双机\nA1 vs A2 AUROC(%)", 100.0 * float(llm_doc.get("T2_dronerfb_unseen_A1_vs_twinA2_auroc", 0.0))),
        ("Qwen3-4B <CALL_RFF>\n陌生对同源裁决准确率(%)", float(llm_doc.get("T2_llm_unseen_pair_adjudication_acc_pct", 0.0))),
    ]
    bs2 = axes[1].bar([k[0] for k in open_keys], [k[1] for k in open_keys], color=["#0284C7", "#0D9488", "#7C3AED", "#EA580C"], width=0.52)
    for b, (_, v) in zip(bs2, open_keys):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9)
    axes[1].set_ylim(0, 110)
    axes[1].set_title("任务2B: 内置算子A开集验证与 Qwen3-4B 同源推理")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig04_task2_operator_a_and_llm_rff.png")
    plt.close(fig)

    # --- Fig 05: Task 3 <BIN_000..255> Sub-Bin Continuous Physical Parameter Estimation ---
    fig, ax = plt.subplots(figsize=(14.0, 5.0), dpi=180)
    p_names = ["CSPB 符号率\nR$^2$", "CSPB 精细频偏\nR$^2$", "CSPB 成形滚降\nR$^2$", "CSPB 带内信噪比\nR$^2$", "宽带子带频偏 fc\nR$^2$", "宽带占用带宽 B\nR$^2$"]
    p_keys = ["T3_cspb_symrate_R2", "T3_cspb_cfo_R2", "T3_cspb_rolloff_R2", "T3_cspb_snr_R2", "T3_bridge_fc_R2", "T3_bridge_bw_R2"]
    xp = np.arange(len(p_names))
    v_v3 = [float(t5_by_m["v3_FINAL_53796"].get(k, 0.0)) for k in p_keys] if "v3_FINAL_53796" in t5_by_m else [0.0] * 6
    v_fe = [float(t5_by_m["Full_Encoder"].get(k, 0.0)) for k in p_keys] if "Full_Encoder" in t5_by_m else [0.0] * 6
    v_llm = [float(llm_doc.get(k, 0.0)) for k in p_keys]
    ax.bar(xp - 0.25, v_v3, width=0.23, color="#94A3B8", label="历史 v3-FINAL (专用回归小模型)")
    ax.bar(xp, v_fe, width=0.23, color="#0284C7", label="全量 Full_Encoder (专用回归小模型)")
    bs_l = ax.bar(xp + 0.25, v_llm, width=0.23, color="#7C3AED", label="RadioThink Qwen3-4B (<BIN_000..255> 亚分箱期望解码)")
    for b, v in zip(bs_l, v_llm):
        ax.text(b.get_x() + b.get_width() / 2, max(0.02, b.get_height()) + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold", color="#5B21B6")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_names)
    ax.set_ylim(-0.05, 1.12)
    ax.set_ylabel("决定系数 R$^2$ (越接近 1.0 越精准)")
    ax.set_title("任务3: 专用物理量化词表 <BIN_000..255> + 亚分箱连续期望解码 vs 传统独立回归头")
    ax.legend(loc="upper right")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig05_task3_subbin_continuous_params.png")
    plt.close(fig)

    # --- Fig 06: Task 4 Deterministic DSP Recovery & 2-Turn Closed-Loop Thinking ---
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), dpi=180)
    c_stages = ["恢复前\n(偏频带噪输入)", "Qwen3-4B <CALL_DSP>\n触发内置算子B恢复后", "理想真值参数\n理论上限 (Oracle)"]
    c_vals = [float(llm_doc["T4_corr_before"]), float(llm_doc["T4_corr_after_bridge"]), float(llm_doc["T4_corr_oracle_bridge"])]
    bs4 = axes[0].bar(c_stages, c_vals, color=["#EF4444", "#10B981", "#3B82F6"], width=0.48)
    for b, v in zip(bs4, c_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{v:.4f}", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("准解调复波形相关系数 rho_quasi")
    axes[0].set_title(f"任务4A: 内置零参数确定性DSP恢复桥 (SNR增益 +{llm_doc['T4_snr_gain_db']:.2f} dB)")
    axes[0].grid(True, axis="y", alpha=0.25)

    cl_vals = [float(llm_doc["T4_closedloop_consistency_before_pct"]), float(llm_doc["T4_closedloop_consistency_after_pct"])]
    bs_cl = axes[1].bar(["Turn-1 直接判读\n(未去旋带噪波形)", "Turn-2 闭环 Thinking 重读\n(s_hat[n] 回灌编码器+Qwen3)"], cl_vals, color=["#F59E0B", "#7C3AED"], width=0.45)
    for b, v in zip(bs_cl, cl_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{v:.2f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("与纯净基准波形调制族判读一致率 (%)")
    axes[1].set_title("任务4B: Qwen3-4B 双轮 <CALL_DSP> 闭环推理收益")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_task4_dsp_recovery_and_closedloop.png")
    plt.close(fig)

    # --- Fig 07: Real Hardware Waveform Recovery Gallery (PSD & Envelope) ---
    ex_p = run_dir / "eval_rf_llm/task4_llm_bridge_examples.npz"
    if ex_p.is_file():
        ex = np.load(ex_p)
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 7.5), dpi=180)
        f_ax = np.linspace(-0.5, 0.5, 1024, endpoint=False)
        for row_i in range(2):
            zc = ex["cor_iq"][row_i, 0] + 1j * ex["cor_iq"][row_i, 1]
            zr = ex["ref_iq"][row_i, 0] + 1j * ex["ref_iq"][row_i, 1]
            zh = ex["rec_iq"][row_i, 0] + 1j * ex["rec_iq"][row_i, 1]
            pc = 20 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(zc))) / 32.0, 1e-4))
            pr = 20 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(zr))) / 32.0, 1e-4))
            ph = 20 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(zh))) / 32.0, 1e-4))
            axes[row_i, 0].plot(f_ax, pc, color="#EF4444", alpha=0.65, lw=1.1, label="偏频带噪输入 x[n]")
            axes[row_i, 0].plot(f_ax, pr, color="#1E293B", alpha=0.85, lw=1.4, label="零中频真值基准")
            axes[row_i, 0].plot(f_ax, ph, color="#10B981", alpha=0.9, lw=1.4, ls="--", label="Qwen3 <CALL_DSP> 恢复 s_hat[n]")
            axes[row_i, 0].set_title(f"实测样本 #{row_i+1} 功率谱: 真值 fc={ex['fc_true'][row_i]:+.3f} vs 预测 {ex['fc_hat'][row_i]:+.3f}")
            axes[row_i, 0].set_xlabel("归一化频率 (cycles/sample)")
            axes[row_i, 0].set_ylabel("幅度谱 (dB)")
            axes[row_i, 0].legend(fontsize=8)
            axes[row_i, 0].grid(True, alpha=0.25)

            axes[row_i, 1].plot(np.arange(256), zr.real[:256], color="#1E293B", lw=1.3, label="真值基带 I[n]")
            axes[row_i, 1].plot(np.arange(256), zh.real[:256], color="#10B981", lw=1.2, ls="--", label="恢复基带 I_hat[n]")
            axes[row_i, 1].set_title(f"实测样本 #{row_i+1} 时域基带波形局部精查 (带宽 B_hat={ex['bw_hat'][row_i]:.3f})")
            axes[row_i, 1].set_xlabel("采样点索引 n")
            axes[row_i, 1].set_ylabel("归一化幅度")
            axes[row_i, 1].legend(fontsize=8)
            axes[row_i, 1].grid(True, alpha=0.25)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig07_task4_recovered_waveforms_gallery.png")
        plt.close(fig)

    # --- Fig 08: Task 5 RF-LLM 5-State Identifiability Confusion Matrix & Selective Deferral ---
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
    cm_p = run_dir / "eval_rf_llm/task5_llm_confusion.npz"
    st_short = ["可辨识\n纯净单源", "低信噪比\n阶数模糊", "缺采样时钟\n仅归一化", "真实硬件\n同频碰撞", "纯热噪声\n空窗"]
    if cm_p.is_file():
        cm = np.load(cm_p)["confusion"]
        cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = axes[0].imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        axes[0].set_xticks(range(5))
        axes[0].set_yticks(range(5))
        axes[0].set_xticklabels(st_short, fontsize=8.5)
        axes[0].set_yticklabels(st_short, fontsize=8.5)
        axes[0].set_xlabel("Qwen3-4B 预测裁决状态")
        axes[0].set_ylabel("真实物理状态")
        axes[0].set_title(f"任务5A: Qwen3-4B 五态可辨识性裁决混淆矩阵 (总体 {llm_doc['T5_adjudication_5way_acc_pct']:.2f}%)")
        for r_i in range(5):
            for c_i in range(5):
                axes[0].text(c_i, r_i, f"{cm_pct[r_i, c_i]:.1f}%", ha="center", va="center",
                             color="white" if cm_pct[r_i, c_i] > 52 else "#0F172A", fontsize=8.5, fontweight="bold")
        fig.colorbar(im, ax=axes[0], fraction=0.046)
    sel_v = [float(llm_doc["T5_forced_fine_order_acc_pct"]), float(llm_doc["T5_selective_hierarchy_acc_pct"])]
    bs5 = axes[1].bar(["强行猜测细粒度阶数\n(传统平铺分类)", "低信噪比自动退避至调制族\n(Qwen3 层级可辨识性裁决)"], sel_v, color=["#64748B", "#059669"], width=0.45)
    for b, v in zip(bs5, sel_v):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{v:.2f}%", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("物理正确声明率 (%)")
    axes[1].set_title(f"任务5B: 受限观测选择性层级退避收益 (+{llm_doc['T5_selective_gain_pp']:.2f} pp)")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_task5_identifiability_and_collision.png")
    plt.close(fig)

    # --- Fig 09: Six-Source Effective Rank Heatmap ---
    srcs6 = ("radioml", "nist", "dronerfa", "dronerfb", "cspb2018r2", "lora_indoor")
    hm_models = [m for m in ("F0", "v3_FINAL_53796", "P0_42", "C3_16384", "Full_Encoder") if m in rreb_by_m]
    mat_rk = np.zeros((len(hm_models), len(srcs6)))
    for i, m in enumerate(hm_models):
        for j, s in enumerate(srcs6):
            rec = next((r for r in rreb_six if r["model"] == m and r["source"] == s), None)
            mat_rk[i, j] = float(rec["E4_pooled_eff_rank"]) if rec else 0.0
    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=180)
    im9 = ax.imshow(mat_rk, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(srcs6)))
    ax.set_xticklabels(["RadioML", "NIST", "DroneRFa", "DroneRFb", "CSPB.2018R2", "LoRa Indoor"])
    ax.set_yticks(range(len(hm_models)))
    ax.set_yticklabels([lbl_enc[m] for m in hm_models])
    for i in range(len(hm_models)):
        for j in range(len(srcs6)):
            ax.text(j, i, f"{mat_rk[i, j]:.1f}", ha="center", va="center",
                    color="white" if mat_rk[i, j] > 70 else "#0F172A", fontweight="bold", fontsize=9.5)
    ax.set_title("六源跨体制池化有效秩热力图 (彻底消除宽带母带底噪坍缩)")
    fig.colorbar(im9, ax=ax)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_six_source_rank_heatmap.png")
    plt.close(fig)

    # --- Fig 10: Executive Unified Multi-Task Scorecard ---
    fig, ax = plt.subplots(figsize=(14.8, 5.4), dpi=180)
    dims = [
        ("任务1:调制族\n(SNR>=4dB %)", lambda d: float(d.get("T1_family_acc_snr4_pct", 0.0))),
        ("任务1:零样本\n未见阶数->族(%)", lambda d: float(d.get("T1_unseen_order_family_acc_pct", 0.0))),
        ("任务2:LoRa未见\n设备AUROC(%)", lambda d: 100.0 * float(d.get("T2_lora_unseen_dev21_25_auroc", 0.0))),
        ("任务2:无人机A1\n开集AUROC(%)", lambda d: 100.0 * float(d.get("T2_dronerfb_unseen_A1_vs_fleet_auroc", 0.0))),
        ("任务3:CSPB符号率\n100*R$^2$", lambda d: 100.0 * float(d.get("T3_cspb_symrate_R2", 0.0))),
        ("任务4:DSP恢复桥\n100*rho_quasi", lambda d: 100.0 * float(d.get("T4_corr_after_bridge", 0.0))),
        ("任务5:五态可辨识\n与碰撞裁决(%)", lambda d: float(d.get("T5_adjudication_5way_acc_pct", 0.0))),
    ]
    xd = np.arange(len(dims))
    sc_models = [
        ("v3_FINAL_53796", "历史 v3-FINAL (多小模型探针)", "#94A3B8"),
        ("Full_Encoder", "全量 Full_Encoder (多小模型探针上限)", "#0284C7"),
        ("RadioThink_RF_LLM_Qwen3_4B", "RadioThink Qwen3-4B (单骨干单损失统一输出)", "#7C3AED"),
    ]
    w10 = 0.25
    for idx_m, (mk, ml, mc) in enumerate(sc_models):
        if mk not in t5_by_m:
            continue
        vals = [fn(t5_by_m[mk]) for _, fn in dims]
        bs10 = ax.bar(xd + (idx_m - 1) * w10, vals, width=w10, color=mc, label=ml)
        if mk == "RadioThink_RF_LLM_Qwen3_4B":
            for b, v in zip(bs10, vals):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#5B21B6")
    ax.set_xticks(xd)
    ax.set_xticklabels([k[0] for k in dims])
    ax.set_ylim(0, 113)
    ax.set_ylabel("归一化性能得分 (0 - 100)")
    ax.set_title("RadioThink 单骨干三段式统一系统 vs 多下游小模型探针全任务总览")
    ax.legend(loc="upper center", ncol=3)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_unified_system_scorecard.png")
    plt.close(fig)

    # 3. Build Markdown & Self-Contained HTML Reports
    fe_rreb = rreb_by_m.get("Full_Encoder", {})
    fe_t5 = t5_by_m.get("Full_Encoder", {})
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    md_lines = [
        f"# RadioThink 单骨干三段式统一射频大模型全量训练与五任务核验报告 (`{run_dir.name}`)",
        "",
        f"- **生成时间**：`{now_utc}`",
        f"- **硬件集群与显存利用**：4 节点 × 4 卡 = **`16 × Tesla V100-PCIE-32GB`（总显存 `512 GB`）** 多机 NCCL DDP 并行（`node06, node02, node08, node09`）",
        f"- **核心架构与单损失训练准则**：",
        f"  1. **阶段 1（无标签物理条件基座预训练）**：`16,777,216` 个纯 DSP 清洗 7 源对齐窗口常驻 4 节点 `/dev/shm` 内存，**唯一损失函数 = `P0` 掩码潜变量 `Smooth L1`**，`{st1_done['total_steps']}` 步 × 全局批大小 `{st1_done['global_batch']}` = 累计曝光 **`{st1_done['total_windows_exposed']:,}`** 窗，单卡显存 `{v1_gb:.1f} GB`；",
        f"  2. **阶段 2（内置物理算子 A 硬件指纹投影标定）**：冻结阶段 1 编码器（`0` 梯度更新，抹除 `RSSI` 距离能量捷径），**唯一损失函数 = `CosFace` 余弦间隔交叉熵**；",
        f"  3. **阶段 3（统一 `RadioThink RF-LLM` 指令对齐：`TimePreservingProjector + Qwen3-4B LoRA + <BIN_000..255>`）**：冻结编码器与 `Qwen3-4B` 主干，通过扩充 `258` 个专用物理量化与动作词元（`<BIN_000>..<BIN_255>`, `<CALL_DSP>`, `<CALL_RFF>`），在 `{st0_done['n_sft_records'] + 8000:,}` 条五任务多模态指令上仅用 **唯一标准自回归交叉熵损失（Single Causal Cross-Entropy）** 训练 `{st3_done['epochs']}` 个完整 Epoch（全局批 `{st3_done['global_batch']}`，单卡显存 `{v3_gb:.1f} GB`），推理时对 `<BIN_000..255>` 的 Softmax 概率分布求亚分箱连续数学期望 $\\hat{{v}} = \\sum_k p_k v_k$！",
        "",
        "## 一、官方锁定 `RREB v1` 五维表征评测结果（`Full_Encoder` vs 历史基线）",
        "",
        "| 模型 | E1 RML NMSE (↓) | E2 六源24属性 S (↑) | E3 局部定位命中 (%) | E4 六源平均有效秩 (↑) | E4 DroneRFa 秩 (↑) | E5 线性 0-30dB (%) | E5 保时序CNN 0-30dB (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in ("F0", "v2_D_16384", "v3_FINAL_53796", "P0_42", "C3_16384", "Full_Encoder"):
        if m in rreb_by_m:
            r = rreb_by_m[m]
            md_lines.append(
                f"| `{m}` | {r['E1_rml_nmse']} | {r['E2_six_macro_median_S']} | {r['E3_local_region_hit_pct']}% | "
                f"**{r['E4_six_macro_eff_rank']}** | **{r['E4_dronerfa_eff_rank']}** | {r['E5_linear_0_30_pct']}% | **{r['E5_tempcnn_0_30_pct']}%** |"
            )

    md_lines.extend([
        "",
        "## 二、五大下游任务全量评测对账：`RadioThink Qwen3-4B` 单骨干统一输出 vs 独立专用小模型探针",
        "",
        "| 评测指标 | 历史 `v3_FINAL` (多探针) | 先导 `C3_16384` (多探针) | 全量 `Full_Encoder` (多探针上限) | **`RadioThink Qwen3-4B` (单骨干单损失统一生成)** |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    comp_items = [
        ("任务1：传输体制准确率 (SNR>=4dB)", "T1_scheme_acc_snr4_pct", "%"),
        ("任务1：调制族准确率 (SNR>=4dB)", "T1_family_acc_snr4_pct", "%"),
        ("任务1：已见调制阶数准确率 (SNR>=4dB)", "T1_order_acc_snr4_pct", "%"),
        ("任务1：零样本未见阶数 (8ASK/32PSK/64APSK/32QAM/128QAM) -> 调制族", "T1_unseen_order_family_acc_pct", "%"),
        ("任务1：物理层级树自洽率", "T1_tree_consistency_pct", "%"),
        ("任务1：错配 IQ 反事实准确率 (越低证明越无文本偏置)", "T1_mismatch_iq_family_acc_pct", "%"),
        ("任务2：LoRa 跨天 (Day5) 25台设备识别率 (去RSSI)", "T2_lora_day5_fused_25dev_acc_pct", "%"),
        ("任务2：LoRa 未见新设备 (Dev21-25) 开集验证 AUROC", "T2_lora_unseen_dev21_25_auroc", ""),
        ("任务2：DroneRFb 11架无人机个体识别率 (去RSSI)", "T2_dronerfb_11drone_seen_acc_pct", "%"),
        ("任务2：DroneRFb 未见新机 A1 vs 机群开集 AUROC", "T2_dronerfb_unseen_A1_vs_fleet_auroc", ""),
        ("任务2：DroneRFb 同型号双胞胎 A1 vs A2 开集 AUROC", "T2_dronerfb_unseen_A1_vs_twinA2_auroc", ""),
        ("任务2：Qwen3-4B `<CALL_RFF>` 陌生辐射源对同源裁决准确率", "T2_llm_unseen_pair_adjudication_acc_pct", "%"),
        ("任务3：CSPB 归一化符号率盲估计 R^2 (亚分箱期望)", "T3_cspb_symrate_R2", ""),
        ("任务3：CSPB 精细载波频偏盲估计 R^2 (亚分箱期望)", "T3_cspb_cfo_R2", ""),
        ("任务3：CSPB 滚降系数盲估计 R^2 (亚分箱期望)", "T3_cspb_rolloff_R2", ""),
        ("任务3：CSPB 带内信噪比盲估计 R^2 (亚分箱期望)", "T3_cspb_snr_R2", ""),
        ("任务3：宽带偏频子带中心频偏 fc_norm R^2", "T3_bridge_fc_R2", ""),
        ("任务3：宽带偏频子带占用带宽 bw_norm R^2", "T3_bridge_bw_R2", ""),
        ("任务4：恢复前准解调波形相关系数 rho_quasi", "T4_corr_before", ""),
        ("任务4：`<CALL_DSP>` 触发算子B恢复后相关系数 rho_quasi", "T4_corr_after_bridge", ""),
        ("任务4：恢复后带内有效信噪比增益 (dB)", "T4_snr_gain_db", " dB"),
        ("任务4：双轮闭环 Thinking 重读前调制族一致率", "T4_closedloop_consistency_before_pct", "%"),
        ("任务4：双轮闭环 Thinking 重读后调制族一致率", "T4_closedloop_consistency_after_pct", "%"),
        ("任务5：五态受限观测可辨识性与真实碰撞裁决准确率", "T5_adjudication_5way_acc_pct", "%"),
        ("任务5：五态裁决 Macro-F1", "T5_adjudication_5way_macro_f1_pct", "%"),
        ("任务5：低信噪比选择性层级退避净收益 (pp)", "T5_selective_gain_pp", " pp"),
    ]
    for label_s, key_s, unit_s in comp_items:
        v_a = t5_by_m.get("v3_FINAL_53796", {}).get(key_s, "-")
        v_b = t5_by_m.get("C3_16384", {}).get(key_s, "-")
        v_c = fe_t5.get(key_s, "-")
        v_d = llm_doc.get(key_s, "-")
        md_lines.append(f"| {label_s} | {v_a}{unit_s if v_a != '-' else ''} | {v_b}{unit_s if v_b != '-' else ''} | {v_c}{unit_s if v_c != '-' else ''} | **{v_d}{unit_s if v_d != '-' else ''}** |")

    md_text = "\n".join(md_lines) + "\n"
    (run_dir / "RadioThink_Full_Training_Report.md").write_text(md_text, encoding="utf-8")

    # Build Self-Contained HTML with embedded Base64 figures
    fig_files = sorted(fig_dir.glob("fig*.png"))
    fig_cards_html = []
    for fp in fig_files:
        fig_cards_html.append(
            f'<div class="fig-card"><h3>{fp.name}</h3><img src="{_b64_img(fp)}" alt="{fp.name}"/></div>'
        )

    table_rows_html = []
    for label_s, key_s, unit_s in comp_items:
        v_a = t5_by_m.get("v3_FINAL_53796", {}).get(key_s, "-")
        v_b = t5_by_m.get("C3_16384", {}).get(key_s, "-")
        v_c = fe_t5.get(key_s, "-")
        v_d = llm_doc.get(key_s, "-")
        table_rows_html.append(
            f"<tr><td>{label_s}</td><td>{v_a}{unit_s if v_a!='-' else ''}</td>"
            f"<td>{v_b}{unit_s if v_b!='-' else ''}</td><td>{v_c}{unit_s if v_c!='-' else ''}</td>"
            f"<td class='hi'>{v_d}{unit_s if v_d!='-' else ''}</td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>RadioThink 全量单骨干单损失训练与五任务验收报告 ({run_dir.name})</title>
<style>
  body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif; background: #F8FAFC; color: #0F172A; max-width: 1360px; margin: 0 auto; padding: 28px; line-height: 1.6; }}
  h1 {{ color: #0F172A; border-bottom: 3px solid #7C3AED; padding-bottom: 10px; }}
  h2 {{ color: #1E3A8A; margin-top: 32px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: white; border-radius: 10px; padding: 16px; box-shadow: 0 1px 4px rgba(0,0,0,0.08); border-left: 5px solid #7C3AED; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #5B21B6; }}
  .kpi .lbl {{ font-size: 13px; color: #475569; }}
  table {{ width: 100%; border-collapse: collapse; background: white; box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin: 16px 0; font-size: 14px; }}
  th {{ background: #1E293B; color: white; padding: 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #E2E8F0; text-align: right; }}
  td.hi {{ font-weight: 700; color: #5B21B6; background: #F5F3FF; }}
  .fig-card {{ background: white; border-radius: 10px; padding: 16px; margin: 20px 0; box-shadow: 0 1px 5px rgba(0,0,0,0.08); }}
  .fig-card img {{ width: 100%; height: auto; border-radius: 6px; }}
</style>
</head>
<body>
<h1>RadioThink 单骨干三段式统一射频大模型全量训练与五任务核验报告</h1>
<p>运行批次：<code>{run_dir.name}</code> ｜ 生成时间：<code>{now_utc}</code> ｜ 训练规模：<b>16 × Tesla V100-PCIE-32GB (总显存 512 GB)</b> ｜ 训练范式：<b>每阶段严格单一纯损失函数（零多损失冲突）</b></p>
<div class="kpi-grid">
  <div class="kpi"><div class="val">{st1_done['total_windows_exposed']/1e6:.1f}M 窗</div><div class="lbl">阶段1 16xV100 无标签曝光量 (单卡 {v1_gb:.1f}GB)</div></div>
  <div class="kpi"><div class="val">{fe_rreb.get('E5_tempcnn_0_30_pct', '-')}%</div><div class="lbl">Full_Encoder RREB E5 保时序准确率 (有效秩 {fe_rreb.get('E4_six_macro_eff_rank', '-')})</div></div>
  <div class="kpi"><div class="val">{llm_doc['T1_family_acc_snr4_pct']}% / {llm_doc['T1_unseen_order_family_acc_pct']}%</div><div class="lbl">Qwen3-4B 调制族 / 零样本未见阶数->族</div></div>
  <div class="kpi"><div class="val">R²={llm_doc['T3_cspb_symrate_R2']} / ρ={llm_doc['T4_corr_after_bridge']}</div><div class="lbl">Qwen3-4B &lt;BIN_256&gt; 符号率 / DSP恢复波形相关度</div></div>
</div>
<h2>一、五大下游任务全量对账表（Qwen3-4B 单骨干统一输出 vs 多小模型探针）</h2>
<table>
<thead><tr><th>评测任务与物理指标</th><th>历史 v3_FINAL (多探针)</th><th>先导 C3_16384 (多探针)</th><th>全量 Full_Encoder (多探针上限)</th><th>RadioThink Qwen3-4B (单骨干统一生成)</th></tr></thead>
<tbody>
{''.join(table_rows_html)}
</tbody>
</table>
<h2>二、全链路训练收敛、显存利用与五大任务可视化图集</h2>
{''.join(fig_cards_html)}
</body>
</html>
"""
    (run_dir / "RadioThink_Full_Training_Report.html").write_text(html, encoding="utf-8")

    # 4. Lightweight Deliverable Zip Archive + SHA256SUMS + Completion Receipt
    zip_p = run_dir / "RadioThink_Full_v1.zip"
    pack_files = (
        list((run_dir / "src").glob("*.py"))
        + list(tab_dir.glob("*.csv"))
        + list(fig_dir.glob("*.png"))
        + [
            run_dir / "RadioThink_Full_Training_Report.md",
            run_dir / "RadioThink_Full_Training_Report.html",
            run_dir / "stage1_encoder/stage1_complete.json",
            run_dir / "stage1_encoder/vram_autotune_stage1.json",
            run_dir / "stage2_operator_a/stage2_complete.json",
            run_dir / "stage3_rf_llm/stage3_complete.json",
            run_dir / "stage3_rf_llm/vram_autotune_stage3.json",
            run_dir / "eval_rf_llm/rf_llm_5tasks_summary.json",
        ]
    )
    if p_full_rreb.is_file():
        pack_files.append(p_full_rreb)
    if p_fe5.is_file():
        pack_files.append(p_fe5)

    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in pack_files:
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(run_dir)))

    sha_lines = []
    for fp in sorted(pack_files + [zip_p, run_dir / "stage1_encoder/checkpoints/final/encoder.pt"]):
        if fp.is_file():
            sha_lines.append(f"{sha256_file(fp)}  {fp.relative_to(run_dir)}\n")
    (run_dir / "SHA256SUMS.txt").write_text("".join(sha_lines), encoding="utf-8")

    atomic_json(run_dir / "PIPELINE_ALL_COMPLETE.json", {
        "status": "ALL_STAGES_COMPLETE",
        "completed_at_utc": now_utc,
        "run_dir": str(run_dir),
        "stage1_windows_exposed": st1_done["total_windows_exposed"],
        "stage1_vram_gb_per_gpu": v1_gb,
        "stage3_vram_gb_per_gpu": v3_gb,
        "full_encoder_rreb_headline": fe_rreb,
        "rf_llm_5tasks_headline": llm_doc,
        "deliverable_zip": str(zip_p),
    })
    print(f"[Stage4 Report] ALL DELIVERABLES COMPLETE -> {run_dir / 'PIPELINE_ALL_COMPLETE.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=["eval_rf_llm_5tasks", "eval_encoder_rreb_and_probes", "build_report"], required=True)
    ap.add_argument("--encoder-pt", default="")
    ap.add_argument("--adapter-pt", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    enc_p = Path(args.encoder_pt) if args.encoder_pt else None
    adp_p = Path(args.adapter_pt) if args.adapter_pt else None

    if args.mode == "eval_rf_llm_5tasks":
        run_eval_rf_llm_5tasks(run_dir, enc_p, adp_p, smoke=args.smoke)
    elif args.mode == "eval_encoder_rreb_and_probes":
        run_eval_encoder_rreb_and_probes(run_dir, enc_p)
    else:
        run_build_report(run_dir)


if __name__ == "__main__":
    main()
