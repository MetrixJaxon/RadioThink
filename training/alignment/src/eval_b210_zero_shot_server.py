"""Zero-Shot USRP B210 Hardware Testbed Evaluator across All 10 Frozen Server Models.

Strictly ZERO retraining on B210 hardware captures:
  - Group `dsp_and_dnns` (GPU 0):
      * Classical_Welch_DSP (0 trainable params; T5 thresholds calibrated strictly on ORIG_VP_DIR role==0)
      * ResNet18_1D, MCLDNN, PET_CGDNN (fit strictly on ORIG_VP_DIR role==0 with seed=20261214,
        saved to dnn_checkpoints/*.pt, and evaluated 100% zero-shot on B210 val_panels!)
  - Group `merlin_and_qwen` (GPU 1):
      * MERLIN (official CVPR 2026 pretrained EMind + Qwen3-4B)
      * MERLIN_AMC (LoRA fine-tuned MERLIN)
      * QWEN3_TEXT (untouched Qwen3-4B-Instruct-2507 with unbiased v2 spectral summary)
  - Group `singlepass_and_sft` (GPU 2):
      * SinglePass_EM_MLLM (Stage-3 final-layer h_12 only, best_adapter.pt)
      * RadioBridge_SFT_v2 (3-branch equivariant bridge + SFT cold-start, best_fovea_sft.pt)
  - Group `radiothink_grpo` (GPU 3):
      * RadioThink_GRPO_v2 (Full Bayes-risk GRPO closed-loop thinking, best_fovea_grpo.pt)
      * Also exports `B210_RadioThink_H2B_examples.npz` (real off-center B210 waveform, Turn-1, Turn-2, Oracle ref).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ORIG_VP_DIR = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z/val_panels")
FOVEA_V2_ROOT = Path(os.environ.get("RT_RUN_DIR", "./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z"))
FULL_V1_ROOT = Path("./workspace_data/RadioThink_Full_v1/full_20261212T044000Z")
EXT_SRC_DIR = Path("./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/src")

for _p in reversed((str(Path(__file__).resolve().parent), str(EXT_SRC_DIR), str(FOVEA_V2_ROOT / "src"), str(FULL_V1_ROOT / "src"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b210_eval_metrics import (
    ADJUDICATION_STATES,
    BAYES_THRESHOLD,
    FAMILY_NAMES,
    ORDER_BINS,
    SCHEME_NAMES,
    apply_group_derotation_filter,
    atomic_json,
    bootstrap_mean_ci,
    evaluate_b210_h1_h3,
    evaluate_b210_h4,
    measure_quasi_demod_per_sample,
    r2_and_mae,
)


def load_b210_panels(b210_vp_dir: Path):
    d1 = dict(np.load(b210_vp_dir / "task1_hierarchy_panel.npz", allow_pickle=False))
    p34 = dict(np.load(b210_vp_dir / "task3_4_param_recovery_panel.npz", allow_pickle=False))
    d5 = dict(np.load(b210_vp_dir / "task5_adjudication_panel.npz", allow_pickle=False))
    return d1, p34, d5


def score_h2a_h2b_common(
    p34: Dict[str, np.ndarray],
    pr_sym: np.ndarray,
    pr_cfo: np.ndarray,
    pr_rol: np.ndarray,
    pr_snr: np.ndarray,
    fc_hat: np.ndarray,
    bw_hat: np.ndarray,
    fc0_turn1: np.ndarray = None,
    bw0_turn1: np.ndarray = None,
) -> Tuple[Dict, np.ndarray, np.ndarray]:
    yt_sym = p34["cspb_eval_sym_rate"]
    yt_cfo = p34["cspb_eval_cfo"]
    yt_rol = p34["cspb_eval_rolloff"]
    rv = p34["cspb_eval_rolloff_valid"] == 1
    yt_snr = p34["cspb_eval_snr_db"]

    sym_r2, sym_mae = r2_and_mae(yt_sym, pr_sym)
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, pr_cfo)
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv], pr_rol[rv]) if np.any(rv) else (0.0, 0.0)
    snr_r2, snr_mae = r2_and_mae(yt_snr, pr_snr)

    cor_ev = p34["bridge_eval_cor_iq"]
    ref_ev = p34["bridge_eval_ref_iq"]
    fs_b = p34["bridge_eval_fs_hz"]
    yt_fc = p34["bridge_eval_fc_norm"]
    yt_bw = p34["bridge_eval_bw_norm"]

    fc_c = np.clip(fc_hat, -0.25, 0.25)
    bw_c = np.clip(bw_hat, 0.03, 0.46)
    s_hat = apply_group_derotation_filter(cor_ev, fc_c, bw_c)
    s_ora = apply_group_derotation_filter(cor_ev, yt_fc, yt_bw)

    rho_bef, evm_bef, snr_bef = measure_quasi_demod_per_sample(cor_ev, ref_ev, block_len=64)
    rho_aft, evm_aft, snr_aft = measure_quasi_demod_per_sample(s_hat, ref_ev, block_len=64)
    rho_ora, evm_ora, _ = measure_quasi_demod_per_sample(s_ora, ref_ev, block_len=64)

    fc_r2, fc_mae = r2_and_mae(yt_fc, fc_c)
    bw_r2, bw_mae = r2_and_mae(yt_bw, bw_c)
    fc_err_khz_vec = np.abs(fc_c - yt_fc) * fs_b / 1e3

    out = {
        "H2A_symrate_R2": round(sym_r2, 4),
        "H2A_symrate_MAE": round(sym_mae, 5),
        "H2A_symrate_MAE_ci95": bootstrap_mean_ci(np.abs(pr_sym - yt_sym), digits=5),
        "H2A_rolloff_R2": round(rol_r2, 4),
        "H2A_rolloff_MAE": round(rol_mae, 5),
        "H2A_inband_snr_R2": round(snr_r2, 4),
        "H2A_inband_snr_MAE_db": round(snr_mae, 3),
        "H2A_inband_snr_MAE_ci95": bootstrap_mean_ci(np.abs(pr_snr - yt_snr), digits=3),
        "H2A_cfo_R2": round(cfo_r2, 4),
        "H2A_cfo_MAE": round(cfo_mae, 5),
        "H2B_fc_R2": round(fc_r2, 4),
        "H2B_fc_MAE_cps": round(fc_mae, 5),
        "H2B_fc_MAE_kHz": round(float(np.mean(fc_err_khz_vec)), 2),
        "H2B_fc_MAE_kHz_ci95": bootstrap_mean_ci(fc_err_khz_vec, digits=2),
        "H2B_bw_R2": round(bw_r2, 4),
        "H2B_bw_MAE": round(bw_mae, 5),
        "H2B_corr_before": round(float(np.mean(rho_bef)), 4),
        "H2B_corr_after": round(float(np.mean(rho_aft)), 4),
        "H2B_corr_after_ci95": bootstrap_mean_ci(rho_aft, digits=4),
        "H2B_corr_oracle": round(float(np.mean(rho_ora)), 4),
        "H2B_evm_before_pct": round(float(np.median(evm_bef)), 2),
        "H2B_evm_after_pct": round(float(np.median(evm_aft)), 2),
        "H2B_evm_mean_after_pct": round(float(np.mean(evm_aft)), 2),
        "H2B_evm_oracle_pct": round(float(np.median(evm_ora)), 2),
        "H2B_snr_gain_db": round(float(np.mean(snr_aft - snr_bef)), 2),
    }

    s_t1 = None
    if fc0_turn1 is not None and bw0_turn1 is not None:
        fc0_c = np.clip(fc0_turn1, -0.25, 0.25)
        bw0_c = np.clip(bw0_turn1, 0.03, 0.46)
        s_t1 = apply_group_derotation_filter(cor_ev, fc0_c, bw0_c)
        rho_t1, evm_t1, snr_t1 = measure_quasi_demod_per_sample(s_t1, ref_ev, block_len=64)
        t1_fc_r2, t1_fc_mae = r2_and_mae(yt_fc, fc0_c)
        out.update({
            "H2B_turn1_fc_R2": round(t1_fc_r2, 4),
            "H2B_turn1_fc_MAE_cps": round(t1_fc_mae, 5),
            "H2B_turn1_fc_MAE_kHz": round(float(np.mean(np.abs(fc0_c - yt_fc) * fs_b / 1e3)), 2),
            "H2B_turn1_corr": round(float(np.mean(rho_t1)), 4),
            "H2B_turn1_evm_pct": round(float(np.median(evm_t1)), 2),
            "H2B_turn1_snr_gain_db": round(float(np.mean(snr_t1 - snr_bef)), 2),
        })
    return out, s_hat, s_t1


# ==============================================================================
# GROUP 1: Classical Welch DSP + 3 Supervised Physical-Layer DNNs (Zero-Shot on B210)
# ==============================================================================
def run_group_dsp_and_dnns(b210_dir: Path, out_dir: Path) -> None:
    from eval_classical_dsp_baseline import dsp_estimate_cspb, dsp_estimate_subband, welch_psd_batch
    from train_eval_rf_dnn_sota import ClsHead, RegHead, Task1HierHead, norm_cond_4d, seed_all, znorm_iq

    d1, p34, d5 = load_b210_panels(b210_dir / "val_panels")
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}

    # 1A. Classical Welch + Cyclic DSP (0 params)
    print("[B210 Eval] Running Classical_Welch_DSP...", flush=True)
    t0 = time.perf_counter()
    pr_sym, pr_cfo, pr_rol, pr_snr = dsp_estimate_cspb(p34["cspb_eval_iq"])
    fc_hat, bw_hat = dsp_estimate_subband(p34["bridge_eval_cor_iq"])
    h2_metrics, _, _ = score_h2a_h2b_common(p34, pr_sym, pr_cfo, pr_rol, pr_snr, fc_hat, bw_hat)

    # Calibrate T5 physical PAPR/bimodality thresholds strictly on ORIG_VP_DIR role==0 (ZERO B210 fitting!)
    def _dsp_t5_features(iq_arr):
        _, psd = welch_psd_batch(iq_arr, nperseg=128)
        ps = np.apply_along_axis(lambda a: np.convolve(a, np.ones(5) / 5.0, mode="same"), 1, psd)
        p_med = np.percentile(ps, 25, axis=1)
        p_max = np.max(ps, axis=1)
        papr_db = 10.0 * np.log10(np.maximum(p_max, 1e-12) / np.maximum(p_med, 1e-12))
        bimod = np.zeros(len(ps), dtype=np.float64)
        for ii in range(len(ps)):
            thr = p_med[ii] + 0.25 * (p_max[ii] - p_med[ii])
            idx_a = np.flatnonzero(ps[ii] >= thr)
            if len(idx_a) >= 4:
                gaps = np.diff(idx_a)
                bimod[ii] = float(np.max(gaps)) if len(gaps) else 0.0
        return papr_db, bimod

    with np.load(ORIG_VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as orig_d5:
        r0 = np.flatnonzero(orig_d5["role"] == 0)
        papr_tr, bim_tr = _dsp_t5_features(orig_d5["iq"][r0])
        fsk_tr, y_tr = orig_d5["fs_known"][r0], orig_d5["label"][r0]
    best_acc, best_cfg = -1.0, (2.5, 6.0, 10.0)
    for t_empty in (1.5, 2.2, 3.0, 3.8):
        for t_low in (5.0, 7.0, 9.0, 11.0):
            for t_bim in (6.0, 10.0, 14.0, 18.0):
                pr = np.zeros(len(y_tr), dtype=np.int64)
                pr[fsk_tr == 0] = 2
                pr[(fsk_tr == 1) & (papr_tr < t_empty)] = 4
                pr[(fsk_tr == 1) & (papr_tr >= t_empty) & (papr_tr < t_low)] = 1
                pr[(fsk_tr == 1) & (papr_tr >= t_low) & (bim_tr >= t_bim)] = 3
                ac = float(np.mean(pr == y_tr))
                if ac > best_acc:
                    best_acc, best_cfg = ac, (t_empty, t_low, t_bim)

    papr_ev, bim_ev = _dsp_t5_features(d5["iq"])
    fsk_ev, y5_ev = d5["fs_known"], d5["label"]
    t_empty, t_low, t_bim = best_cfg
    pr5_dsp = np.zeros(len(y5_ev), dtype=np.int64)
    pr5_dsp[fsk_ev == 0] = 2
    pr5_dsp[(fsk_ev == 1) & (papr_ev < t_empty)] = 4
    pr5_dsp[(fsk_ev == 1) & (papr_ev >= t_empty) & (papr_ev < t_low)] = 1
    pr5_dsp[(fsk_ev == 1) & (papr_ev >= t_low) & (bim_ev >= t_bim)] = 3
    # Continuous DSP collision score from normalized spectral bimodality gap
    coll_sc_dsp = np.where((fsk_ev == 1) & (papr_ev >= t_empty), bim_ev / 32.0, 0.0)
    h4_dsp, h4_dsp_curves = evaluate_b210_h4(pr5_dsp, y5_ev, d5.get("subkind"), coll_scores=coll_sc_dsp)

    dsp_sum = {
        "model": "Classical_Welch_DSP",
        "trainable_params_millions": 0.0,
        **h2_metrics,
        **h4_dsp,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / "B210_Classical_DSP_summary.json", dsp_sum)
    atomic_json(out_dir / "B210_Classical_DSP_curves.json", h4_dsp_curves)

    # 1B. Three Supervised Physical-Layer DNN SOTAs: ResNet18_1D, MCLDNN, PET_CGDNN
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt_dir = b210_dir / "dnn_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load ORIGINAL corpus training splits once (ZERO B210 training samples!)
    with np.load(ORIG_VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False) as od1:
        fit1 = np.flatnonzero((od1["role"] == 0) & (od1["held_out_order"] == 0))
        iq1_tr = znorm_iq(od1["iq"][fit1])
        c1_tr = norm_cond_4d(od1["fs_eff_hz"][fit1], od1["fs_known"][fit1], od1["clean_len"][fit1], od1["pre_rms"][fit1])
        sch1_tr, fam1_tr = od1["scheme_id"][fit1], od1["family_id"][fit1]
        ord1_tr = np.array([ord_map.get(int(v), 0) for v in od1["order_val"][fit1]], dtype=np.int64)

    with np.load(ORIG_VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False) as op34:
        nc_tr = len(op34["cspb_fit_iq"])
        iq_c_tr = znorm_iq(op34["cspb_fit_iq"])
        c_c_tr = norm_cond_4d(np.zeros(nc_tr), np.zeros(nc_tr), np.full(nc_tr, 32768.0), op34["cspb_fit_rms"])
        y_c_tr = np.stack([op34["cspb_fit_sym_rate"], op34["cspb_fit_cfo"], op34["cspb_fit_rolloff"], op34["cspb_fit_snr_db"]], axis=1).astype(np.float32)
        rv_tr = op34["cspb_fit_rolloff_valid"].astype(np.float32)
        ym_c = y_c_tr.mean(0, keepdims=True)
        ys_c = np.maximum(y_c_tr.std(0, keepdims=True), 1e-6)
        yc_n = ((y_c_tr - ym_c) / ys_c).astype(np.float32)

        iq_b_tr = znorm_iq(op34["bridge_fit_cor_iq"])
        c_b_tr = norm_cond_4d(op34["bridge_fit_fs_hz"], op34["bridge_fit_fs_known"], op34["bridge_fit_len"], op34["bridge_fit_rms"])
        y_b_tr = np.stack([op34["bridge_fit_fc_norm"], op34["bridge_fit_bw_norm"]], axis=1).astype(np.float32)
        ym_b = y_b_tr.mean(0, keepdims=True)
        ys_b = np.maximum(y_b_tr.std(0, keepdims=True), 1e-6)
        yb_n = ((y_b_tr - ym_b) / ys_b).astype(np.float32)

    with np.load(ORIG_VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as od5:
        r0_5 = np.flatnonzero(od5["role"] == 0)
        iq5_tr = znorm_iq(od5["iq"][r0_5])
        c5_tr = norm_cond_4d(od5["fs_eff_hz"][r0_5], od5["fs_known"][r0_5], od5["clean_len"][r0_5], od5["pre_rms"][r0_5])
        y5_tr = od5["label"][r0_5]

    # Prepare B210 zero-shot evaluation tensors
    b_iq1 = znorm_iq(d1["iq"])
    b_c1 = norm_cond_4d(d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"])
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)

    b_iq_c = znorm_iq(p34["cspb_eval_iq"])
    b_c_c = norm_cond_4d(np.zeros(len(b_iq_c)), np.zeros(len(b_iq_c)), np.full(len(b_iq_c), 32768.0), p34["cspb_eval_rms"])
    b_iq_b = znorm_iq(p34["bridge_eval_cor_iq"])
    b_c_b = norm_cond_4d(p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"])

    b_iq5 = znorm_iq(d5["iq"])
    b_c5 = norm_cond_4d(d5["fs_eff_hz"], d5["fs_known"], d5["clean_len"], d5["pre_rms"])

    for arch in ("ResNet18_1D", "MCLDNN", "PET_CGDNN"):
        print(f"[B210 Eval] Preparing & Evaluating {arch} zero-shot on B210...", flush=True)
        t_a0 = time.perf_counter()
        seed_all(20261214)
        m1 = Task1HierHead(arch, len(ORDER_BINS)).to(dev)
        m3a = RegHead(arch, 4).to(dev)
        m3b = RegHead(arch, 2).to(dev)
        m5 = ClsHead(arch, 5).to(dev)
        ckpt_p = ckpt_dir / f"{arch}_locked_corpus.pt"

        if ckpt_p.is_file():
            sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            m1.load_state_dict(sd["m1"])
            m3a.load_state_dict(sd["m3a"])
            m3b.load_state_dict(sd["m3b"])
            m5.load_state_dict(sd["m5"])
        else:
            # Train strictly on original locked corpus role==0 (identical protocol to train_eval_rf_dnn_sota.py)
            opt1 = torch.optim.AdamW(m1.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=28)
            dl1 = DataLoader(TensorDataset(torch.from_numpy(iq1_tr), torch.from_numpy(c1_tr), torch.from_numpy(sch1_tr), torch.from_numpy(fam1_tr), torch.from_numpy(ord1_tr)), batch_size=256, shuffle=True)
            m1.train()
            for _ in range(28):
                for bx, bc, bs, bf, bo in dl1:
                    bx, bc, bs, bf, bo = bx.to(dev), bc.to(dev), bs.to(dev), bf.to(dev), bo.to(dev)
                    os_l, of_l, oo_l = m1(bx, bc)
                    loss = F.cross_entropy(os_l, bs) + F.cross_entropy(of_l, bf) + F.cross_entropy(oo_l, bo)
                    opt1.zero_grad(); loss.backward(); opt1.step()
                sch1.step()

            opt3a = torch.optim.AdamW(m3a.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch3a = torch.optim.lr_scheduler.CosineAnnealingLR(opt3a, T_max=36)
            dl3a = DataLoader(TensorDataset(torch.from_numpy(iq_c_tr), torch.from_numpy(c_c_tr), torch.from_numpy(yc_n), torch.from_numpy(rv_tr)), batch_size=128, shuffle=True)
            m3a.train()
            for _ in range(36):
                for bx, bc, by, brv in dl3a:
                    bx, bc, by, brv = bx.to(dev), bc.to(dev), by.to(dev), brv.to(dev)
                    pr = m3a(bx, bc)
                    w = torch.ones_like(by); w[:, 2] = brv
                    loss = (F.smooth_l1_loss(pr, by, reduction="none") * w).mean()
                    opt3a.zero_grad(); loss.backward(); opt3a.step()
                sch3a.step()

            opt3b = torch.optim.AdamW(m3b.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch3b = torch.optim.lr_scheduler.CosineAnnealingLR(opt3b, T_max=36)
            dl3b = DataLoader(TensorDataset(torch.from_numpy(iq_b_tr), torch.from_numpy(c_b_tr), torch.from_numpy(yb_n)), batch_size=128, shuffle=True)
            m3b.train()
            for _ in range(36):
                for bx, bc, by in dl3b:
                    loss = F.smooth_l1_loss(m3b(bx.to(dev), bc.to(dev)), by.to(dev))
                    opt3b.zero_grad(); loss.backward(); opt3b.step()
                sch3b.step()

            opt5 = torch.optim.AdamW(m5.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch5 = torch.optim.lr_scheduler.CosineAnnealingLR(opt5, T_max=30)
            dl5 = DataLoader(TensorDataset(torch.from_numpy(iq5_tr), torch.from_numpy(c5_tr), torch.from_numpy(y5_tr)), batch_size=128, shuffle=True)
            m5.train()
            for _ in range(30):
                for bx, bc, by in dl5:
                    loss = F.cross_entropy(m5(bx.to(dev), bc.to(dev)), by.to(dev))
                    opt5.zero_grad(); loss.backward(); opt5.step()
                sch5.step()

            torch.save({"m1": m1.state_dict(), "m3a": m3a.state_dict(), "m3b": m3b.state_dict(), "m5": m5.state_dict()}, ckpt_p)

        # Zero-shot evaluation on B210 panels!
        m1.eval(); m3a.eval(); m3b.eval(); m5.eval()
        n_params_m = round(sum(sum(p.numel() for p in m.parameters()) for m in (m1, m3a, m3b, m5)) / 1e6, 2)

        def _inf1(iq_a, c_a):
            ps, pf, po, pconf = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(iq_a), 256):
                    os_l, of_l, oo_l = m1(torch.from_numpy(iq_a[i:i+256]).to(dev), torch.from_numpy(c_a[i:i+256]).to(dev))
                    pf_p = F.softmax(of_l, dim=-1)
                    po_p = F.softmax(oo_l, dim=-1)
                    ps.append(os_l.argmax(1).cpu().numpy())
                    pf.append(of_l.argmax(1).cpu().numpy())
                    po.append(oo_l.argmax(1).cpu().numpy())
                    # Joint fine-order confidence p(fam_hat) * p(ord_hat) or max order prob
                    pconf.append((pf_p.max(1).values * po_p.max(1).values).cpu().numpy())
            return np.concatenate(ps), np.concatenate(pf), np.concatenate(po), np.concatenate(pconf)

        pr_sch, pr_fam, pr_ord, pr_conf = _inf1(b_iq1, b_c1)
        # Also get pure order softmax max for fair Chow threshold comparison
        with torch.no_grad():
            po_max_l = []
            for i in range(0, len(b_iq1), 256):
                _, _, oo_l = m1(torch.from_numpy(b_iq1[i:i+256]).to(dev), torch.from_numpy(b_c1[i:i+256]).to(dev))
                po_max_l.append(F.softmax(oo_l, dim=-1).max(1).values.cpu().numpy())
            po_max = np.concatenate(po_max_l)
        pr_defer = po_max < BAYES_THRESHOLD
        _, pr_fam_mm, _, _ = _inf1(np.roll(b_iq1, 137, axis=0), b_c1)

        h1_m, h1_curves = evaluate_b210_h1_h3(
            pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
            d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
            d1["gain_tier"], d1["is_pa_compression"], order_conf=po_max,
        )

        with torch.no_grad():
            pc = np.concatenate([m3a(torch.from_numpy(b_iq_c[i:i+256]).to(dev), torch.from_numpy(b_c_c[i:i+256]).to(dev)).cpu().numpy() * ys_c + ym_c for i in range(0, len(b_iq_c), 256)])
            pb = np.concatenate([m3b(torch.from_numpy(b_iq_b[i:i+256]).to(dev), torch.from_numpy(b_c_b[i:i+256]).to(dev)).cpu().numpy() * ys_b + ym_b for i in range(0, len(b_iq_b), 256)])
            p5_probs = np.concatenate([F.softmax(m5(torch.from_numpy(b_iq5[i:i+256]).to(dev), torch.from_numpy(b_c5[i:i+256]).to(dev)), dim=-1).cpu().numpy() for i in range(0, len(b_iq5), 256)])

        h2_m, _, _ = score_h2a_h2b_common(p34, pc[:, 0], pc[:, 1], pc[:, 2], pc[:, 3], pb[:, 0], pb[:, 1])
        h4_m, h4_curves = evaluate_b210_h4(p5_probs.argmax(1), d5["label"], d5.get("subkind"), coll_scores=p5_probs[:, 3])

        res_a = {
            "model": arch,
            "trainable_params_millions": n_params_m,
            **h1_m,
            **h2_m,
            **h4_m,
            "wall_seconds": round(time.perf_counter() - t_a0, 2),
        }
        atomic_json(out_dir / f"B210_{arch}_summary.json", res_a)
        atomic_json(out_dir / f"B210_{arch}_curves.json", {**h1_curves, **h4_curves})
        print(f"[B210 Eval] Finished {arch}: H1_fam={h1_m['H1_linear_snr4_family_acc_pct']}%, H4_F1={h4_m['H4_5way_macro_f1_pct']}%", flush=True)


# ==============================================================================
# GROUP 2: MERLIN, MERLIN-AMC, and Untouched Qwen3-4B-Text (v2)
# ==============================================================================
def run_group_merlin_and_qwen(b210_dir: Path, out_dir: Path) -> None:
    from eval_merlin_and_qwen_locked import MerlinWrapper, QwenTextWrapper
    from iq_text_protocol import build_task_instruction, parse_t1_response, parse_t3a_response, parse_t3b_response, parse_t5_response

    d1, p34, d5 = load_b210_panels(b210_dir / "val_panels")
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)
    proto_p = Path("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/protocol.json")
    native_amc_p = json.loads(proto_p.read_text(encoding="utf-8"))["prompt"]

    for kind in ("MERLIN", "MERLIN_AMC", "QWEN3_TEXT"):
        print(f"[B210 Eval] Running {kind} zero-shot on B210...", flush=True)
        t0 = time.perf_counter()
        use_text_iq = (kind == "QWEN3_TEXT")
        runner = QwenTextWrapper() if use_text_iq else MerlinWrapper(kind, out_dir / f"logs_{kind}")

        iq1 = d1["iq"]
        fs1, fsk1, len1, rms1 = d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"]
        pr1 = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i]) for i in range(len(iq1))] if use_text_iq else ([native_amc_p] * len(iq1))
        dec1 = runner.generate_batch(pr1, iq1, max_new_tokens=(48 if use_text_iq else 24), batch_size=32)

        pr_sch = np.full(len(iq1), -1, dtype=np.int64)
        pr_fam = np.full(len(iq1), -1, dtype=np.int64)
        pr_ord = np.zeros(len(iq1), dtype=np.int64)
        pr_defer = np.zeros(len(iq1), dtype=bool)
        for i, txt in enumerate(dec1):
            sc, fm, od, df, _ = parse_t1_response(txt)
            pr_sch[i], pr_fam[i], pr_ord[i], pr_defer[i] = sc, fm, od, df

        iq1_mm = np.roll(iq1, 137, axis=0)
        pr1_mm = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1_mm[i]) for i in range(len(iq1))] if use_text_iq else ([native_amc_p] * len(iq1))
        dec1_mm = runner.generate_batch(pr1_mm, iq1_mm, max_new_tokens=(48 if use_text_iq else 24), batch_size=32)
        pr_fam_mm = np.array([parse_t1_response(txt)[1] for txt in dec1_mm], dtype=np.int64)

        h1_m, h1_curves = evaluate_b210_h1_h3(
            pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
            d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
            d1["gain_tier"], d1["is_pa_compression"],
        )

        iq_c, rms_c = p34["cspb_eval_iq"], p34["cspb_eval_rms"]
        pr_c = [build_task_instruction("T3A", 0.0, 0, 32768, rms_c[i], use_text_iq, iq_c[i]) for i in range(len(iq_c))]
        dec_c = runner.generate_batch(pr_c, iq_c, max_new_tokens=56, batch_size=32)
        p3a = np.array([parse_t3a_response(tx) for tx in dec_c], dtype=np.float64)

        cor_ev = p34["bridge_eval_cor_iq"]
        fs_b, fsk_b, len_b, rms_b = p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"]
        pr_b = [build_task_instruction("T3B", fs_b[i], fsk_b[i], len_b[i], rms_b[i], use_text_iq, cor_ev[i]) for i in range(len(cor_ev))]
        dec_b = runner.generate_batch(pr_b, cor_ev, max_new_tokens=48, batch_size=32)
        p3b = np.array([parse_t3b_response(tx) for tx in dec_b], dtype=np.float64)

        h2_m, _, _ = score_h2a_h2b_common(p34, p3a[:, 0], p3a[:, 3], p3a[:, 2], p3a[:, 1], p3b[:, 0], p3b[:, 1])

        iq5 = d5["iq"]
        pr5_p = [build_task_instruction("T5", d5["fs_eff_hz"][i], d5["fs_known"][i], d5["clean_len"][i], d5["pre_rms"][i], use_text_iq, iq5[i]) for i in range(len(iq5))]
        dec5 = runner.generate_batch(pr5_p, iq5, max_new_tokens=40, batch_size=32)
        pr5 = np.array([parse_t5_response(tx)[0] for tx in dec5], dtype=np.int64)
        h4_m, h4_curves = evaluate_b210_h4(pr5, d5["label"], d5.get("subkind"))

        del runner
        torch.cuda.empty_cache()

        res_k = {
            "model": kind,
            **h1_m,
            **h2_m,
            **h4_m,
            "wall_seconds": round(time.perf_counter() - t0, 2),
        }
        atomic_json(out_dir / f"B210_{kind}_summary.json", res_k)
        atomic_json(out_dir / f"B210_{kind}_curves.json", {**h1_curves, **h4_curves})
        print(f"[B210 Eval] Finished {kind}: H1_fam={h1_m['H1_linear_snr4_family_acc_pct']}%, H4_F1={h4_m['H4_5way_macro_f1_pct']}%", flush=True)


# ==============================================================================
# GROUP 3 & 4: Single-Pass EM-MLLM, RadioBridge (Fovea_SFT_v2), RadioThink (Fovea_GRPO_v2)
# ==============================================================================
_FC0_RE = re.compile(r"fc0=<BIN_(\d{3})>")
_BW0_RE = re.compile(r"bw0=<BIN_(\d{3})>")


def eval_radiothink_family_model(
    tag: str,
    is_fovea_v2: bool,
    adapter_pt: Path,
    b210_dir: Path,
    out_dir: Path,
    save_h2b_examples: bool = False,
) -> None:
    from f3_eval_complete_paper_suite import extract_subbin_param, format_phy_prompt, parse_llm_json_and_subbins
    from fovea_v2_config import FROZEN_FULL_ENCODER_PT, FROZEN_FULL_ENCODER_SHA256, phys_bin_idx_to_value, phys_probs256_to_expectation

    print(f"[B210 Eval] Loading {tag} (fovea_v2={is_fovea_v2}, adapter={adapter_pt})...", flush=True)
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    if is_fovea_v2:
        from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
        model = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
    else:
        from stage3_train_rf_llm_16gpu import RadioThinkRFLLM
        model = RadioThinkRFLLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)

    ad_sd = torch.load(adapter_pt, map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(ad_sd)
    model.eval()
    assert model.encoder_sha256 == FROZEN_FULL_ENCODER_SHA256
    n_trainable_m = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2)

    d1, p34, d5 = load_b210_panels(b210_dir / "val_panels")
    sch_map = {s: i for i, s in enumerate(SCHEME_NAMES)}
    fam_map = {s: i for i, s in enumerate(FAMILY_NAMES)}
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    adj_map = {s: i for i, s in enumerate(ADJUDICATION_STATES)}
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)
    fps_all: List = []

    def _run_infer(iq_np, cond_np, prompts, max_t1=72, max_t2=60, bs=64):
        f_decs, f_caps, t1_decs, t1_caps, acts = [], [], [], [], []
        fps_all.clear()
        for i in range(0, len(prompts), bs):
            j = min(len(prompts), i + bs)
            iq_t = torch.from_numpy(np.asarray(iq_np[i:j], dtype=np.float32)).to(dev)
            cd_t = torch.from_numpy(np.asarray(cond_np[i:j], dtype=np.float32)).to(dev)
            if is_fovea_v2:
                fd, fc, t1d, t1c, ac = model.generate_foveated_closed_loop(
                    iq_t, cd_t, prompts[i:j], max_turn1_tokens=max_t1, max_turn2_tokens=max_t2, return_turn1_caps=True
                )
                f_decs.extend(fd); f_caps.extend(fc); t1_decs.extend(t1d); t1_caps.extend(t1c); acts.extend(ac)
                fps_all.extend(list(getattr(model, "last_fovea_params", [None] * (j - i))))
            else:
                ds, bc = model.generate_with_subbin(iq_t, cd_t, prompts[i:j], max_new_tokens=56)
                f_decs.extend(ds); f_caps.extend(bc); t1_decs.extend(ds); t1_caps.extend(bc); acts.extend(["DIRECT"] * (j - i))
        return f_decs, f_caps, t1_decs, t1_caps, acts

    # 1. H1 & H3
    cond1 = np.stack([d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"]], axis=1).astype(np.float32)
    prompts1 = [
        format_phy_prompt(cond1[i, 0], int(cond1[i, 1]), int(cond1[i, 2]), cond1[i, 3],
                          "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.")
        for i in range(len(cond1))
    ]
    dec1, cap1, _, _, act1 = _run_infer(d1["iq"], cond1, prompts1)
    pr_sch = np.full(len(cond1), -1, dtype=np.int64)
    pr_fam = np.full(len(cond1), -1, dtype=np.int64)
    pr_ord = np.zeros(len(cond1), dtype=np.int64)
    pr_defer = np.zeros(len(cond1), dtype=bool)
    for i, (txt, bc, at) in enumerate(zip(dec1, cap1, act1)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        sv, fv = str(js.get("scheme", "")), str(js.get("family", ""))
        oraw, stv = js.get("order", 0), str(js.get("status", ""))
        if sv in sch_map:
            pr_sch[i] = sch_map[sv]
        if fv in fam_map:
            pr_fam[i] = fam_map[fv]
        if str(oraw).upper() == "DEFERRED" or stv == "AMBIGUOUS_LOW_SNR_ORDER" or at == "ABSTAIN_ORDER":
            pr_defer[i] = True
        try:
            pr_ord[i] = ord_map.get(int(oraw), 0)
        except Exception:
            pr_ord[i] = 0

    dec1_mm, cap1_mm, _, _, _ = _run_infer(np.roll(d1["iq"], 137, axis=0), cond1, prompts1)
    pr_fam_mm = np.full(len(cond1), -1, dtype=np.int64)
    for i, (txt, bc) in enumerate(zip(dec1_mm, cap1_mm)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        fv = str(js.get("family", ""))
        if fv in fam_map:
            pr_fam_mm[i] = fam_map[fv]

    h1_m, h1_curves = evaluate_b210_h1_h3(
        pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
        d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
        d1["gain_tier"], d1["is_pa_compression"],
    )

    # 2. H2-A & H2-B
    ne_c = len(p34["cspb_eval_iq"])
    cond_c = np.stack([np.zeros(ne_c), np.zeros(ne_c), np.full(ne_c, 32768.0), p34["cspb_eval_rms"]], axis=1).astype(np.float32)
    prompts_c = [
        format_phy_prompt(0.0, 0, 32768, float(p34["cspb_eval_rms"][i]),
                          "Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.")
        for i in range(ne_c)
    ]
    dec_c, cap_c, _, _, _ = _run_infer(p34["cspb_eval_iq"], cond_c, prompts_c)
    pr_sym, pr_snr, pr_rol, pr_cfo = np.zeros(ne_c), np.zeros(ne_c), np.zeros(ne_c), np.zeros(ne_c)
    for i, (txt, bc) in enumerate(zip(dec_c, cap_c)):
        js, _, k2b = parse_llm_json_and_subbins(txt, bc)
        pr_sym[i], _ = extract_subbin_param("sym_rate", 0, k2b, bc)
        pr_snr[i], _ = extract_subbin_param("snr_db", 1, k2b, bc)
        if str(js.get("rolloff", "")).upper() == "NA":
            pr_rol[i] = 0.0
            cfo_pos = 2
        else:
            pr_rol[i], _ = extract_subbin_param("rolloff", 2, k2b, bc)
            cfo_pos = 3
        pr_cfo[i], _ = extract_subbin_param("cfo_fine", cfo_pos, k2b, bc)

    ne_b = len(p34["bridge_eval_cor_iq"])
    cond_b = np.stack([p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"]], axis=1).astype(np.float32)
    prompts_b = [
        format_phy_prompt(cond_b[i, 0], int(cond_b[i, 1]), int(cond_b[i, 2]), cond_b[i, 3],
                          "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.")
        for i in range(ne_b)
    ]
    dec_b, cap_b, t1_txt_b, t1_cap_b, act_b = _run_infer(p34["bridge_eval_cor_iq"], cond_b, prompts_b)
    fps_b = list(fps_all)
    fc0_t1, bw0_t1 = np.zeros(ne_b), np.zeros(ne_b)
    fc_hat, bw_hat = np.zeros(ne_b), np.zeros(ne_b)
    for i, (txt, bc, t1t, t1c) in enumerate(zip(dec_b, cap_b, t1_txt_b, t1_cap_b)):
        if is_fovea_v2:
            if len(t1c) >= 1:
                fc0_t1[i] = float(np.clip(phys_probs256_to_expectation(t1c[0][1], "fc_norm"), -0.25, 0.25))
            else:
                m_fc = _FC0_RE.search(t1t)
                fc0_t1[i] = phys_bin_idx_to_value(int(m_fc.group(1)), "fc_norm") if m_fc else 0.0
            if len(t1c) >= 2:
                bw0_t1[i] = float(np.clip(phys_probs256_to_expectation(t1c[1][1], "bw_norm"), 0.03, 0.46))
            else:
                m_bw = _BW0_RE.search(t1t)
                bw0_t1[i] = phys_bin_idx_to_value(int(m_bw.group(1)), "bw_norm") if m_bw else 0.22
        js, _, k2b = parse_llm_json_and_subbins(txt, bc)
        fc_hat[i], _ = extract_subbin_param("fc_norm", 0, k2b, bc)
        bw_hat[i], _ = extract_subbin_param("bw_norm", 1, k2b, bc)

    h2_m, s_hat, s_t1 = score_h2a_h2b_common(
        p34, pr_sym, pr_cfo, pr_rol, pr_snr, fc_hat, bw_hat,
        fc0_turn1=(fc0_t1 if is_fovea_v2 else None),
        bw0_turn1=(bw0_t1 if is_fovea_v2 else None),
    )
    h2_m["H2B_fovea_spec_trigger_pct"] = round(100.0 * float(np.mean([a == "FOVEATE_SPEC" for a in act_b])), 2) if is_fovea_v2 else 0.0
    fc_sys = None
    if is_fovea_v2 and len(fps_b) == ne_b:
        fc_sys = np.array([(fp[2] if fp is not None else fc_hat[i]) for i, fp in enumerate(fps_b)], dtype=np.float64)
        h2_sys, s_hat_sys, _ = score_h2a_h2b_common(p34, pr_sym, pr_cfo, pr_rol, pr_snr, fc_sys, bw_hat)
        for k in ("H2B_fc_R2", "H2B_fc_MAE_cps", "H2B_fc_MAE_kHz", "H2B_fc_MAE_kHz_ci95", "H2B_corr_after", "H2B_corr_after_ci95",
                  "H2B_evm_after_pct", "H2B_snr_gain_db"):
            h2_m[k.replace("H2B_", "H2B_system_")] = h2_sys[k]

    if save_h2b_examples:
        np.savez_compressed(
            out_dir / f"B210_{tag}_H2B_examples.npz",
            cor_iq=p34["bridge_eval_cor_iq"][:16],
            ref_iq=p34["bridge_eval_ref_iq"][:16],
            rec_iq=(s_hat_sys[:16] if fc_sys is not None else s_hat[:16]),
            rec_neural_iq=s_hat[:16],
            rec_t1_iq=(s_t1[:16] if s_t1 is not None else s_hat[:16]),
            fc_true=p34["bridge_eval_fc_norm"][:16],
            fc0_hat=fc0_t1[:16],
            fc_hat=(fc_sys[:16] if fc_sys is not None else fc_hat[:16]),
            fc_neural_hat=fc_hat[:16],
            bw_true=p34["bridge_eval_bw_norm"][:16],
            bw_hat=bw_hat[:16],
            fs_hz=p34["bridge_eval_fs_hz"][:16],
        )

    # 3. H4 (5-Way Coexistence + Wild 2.437 GHz Wi-Fi & Collisions)
    cond5 = np.stack([d5["fs_eff_hz"], d5["fs_known"], d5["clean_len"], d5["pre_rms"]], axis=1).astype(np.float32)
    prompts5 = [
        format_phy_prompt(cond5[i, 0], int(cond5[i, 1]), int(cond5[i, 2]), cond5[i, 3],
                          "Adjudicate physical identifiability and coexistence state of this RF observation.")
        for i in range(len(cond5))
    ]
    dec5, cap5, _, _, _ = _run_infer(d5["iq"], cond5, prompts5)
    pr5 = np.zeros(len(cond5), dtype=np.int64)
    for i, (txt, bc) in enumerate(zip(dec5, cap5)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        av = str(js.get("adjudication", ""))
        if av in adj_map:
            pr5[i] = adj_map[av]
        else:
            for st_n, st_i in adj_map.items():
                if st_n in txt:
                    pr5[i] = st_i
                    break

    h4_m, h4_curves = evaluate_b210_h4(pr5, d5["label"], d5.get("subkind"))
    if is_fovea_v2:
        from fovea_v2_config import neutralize_cond
        cond5_n = neutralize_cond(cond5)
        prompts5_n = [format_phy_prompt(cond5_n[i, 0], int(cond5_n[i, 1]), int(cond5_n[i, 2]), cond5_n[i, 3],
                                        "Adjudicate physical identifiability and coexistence state of this RF observation.") for i in range(len(cond5_n))]
        dec5n, cap5n, _, _, _ = _run_infer(d5["iq"], cond5_n, prompts5_n)
        pr5n = np.zeros(len(cond5), dtype=np.int64)
        for i, (txt, bc) in enumerate(zip(dec5n, cap5n)):
            js, _, _ = parse_llm_json_and_subbins(txt, bc)
            av = str(js.get("adjudication", ""))
            pr5n[i] = adj_map.get(av, pr5n[i])
        lab5 = d5["label"]
        sub5 = d5.get("subkind")
        h4_m["H4_neutralmeta_5way_acc_pct"] = round(100.0 * float(np.mean(pr5n == lab5)), 2)
        h4_m["H4_metadata_flip_rate_pct"] = round(100.0 * float(np.mean(pr5n != pr5)), 2)
        h4_m["H4_clean_false_collision_pct"] = round(100.0 * float(np.mean(pr5[lab5 == 0] == 3)), 2)
        if sub5 is not None:
            sub5 = np.asarray(sub5).astype(str)
            m_cal = sub5 == "b210_calibrated_clean"
            h4_m["H4_calibrated_clean_false_collision_pct"] = round(100.0 * float(np.mean(pr5[m_cal] == 3)), 2) if np.any(m_cal) else 0.0
        h4_m["H4_confusion_5x5"] = [[int(np.sum((lab5 == a) & (pr5 == b))) for b in range(5)] for a in range(5)]

    del model
    torch.cuda.empty_cache()

    res = {
        "model": tag,
        "trainable_params_millions": n_trainable_m,
        **h1_m,
        **h2_m,
        **h4_m,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / f"B210_{tag}_summary.json", res)
    atomic_json(out_dir / f"B210_{tag}_curves.json", {**h1_curves, **h4_curves})
    print(f"[B210 Eval] Finished {tag}: H1_fam={h1_m['H1_linear_snr4_family_acc_pct']}%, H2B_rho={h2_m['H2B_corr_after']}, H4_F1={h4_m['H4_5way_macro_f1_pct']}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b210-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group", required=True, choices=["dsp_and_dnns", "merlin_and_qwen", "singlepass_and_sft", "radiothink_grpo", "radiothink_v3"])
    args = ap.parse_args()

    b210_dir = Path(args.b210_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.group == "dsp_and_dnns":
        run_group_dsp_and_dnns(b210_dir, out_dir)
    elif args.group == "merlin_and_qwen":
        run_group_merlin_and_qwen(b210_dir, out_dir)
    elif args.group == "singlepass_and_sft":
        eval_radiothink_family_model(
            "SinglePass_EM_MLLM",
            is_fovea_v2=False,
            adapter_pt=FULL_V1_ROOT / "stage3_rf_llm/checkpoints/best_adapter.pt",
            b210_dir=b210_dir,
            out_dir=out_dir,
        )
        eval_radiothink_family_model(
            "RadioBridge_SFT_v2",
            is_fovea_v2=True,
            adapter_pt=FOVEA_V2_ROOT / "f1_fovea_sft/checkpoints/best_fovea_sft.pt",
            b210_dir=b210_dir,
            out_dir=out_dir,
        )
    elif args.group == "radiothink_v3":
        eval_radiothink_family_model(
            "RadioThink_GRPO_v3",
            is_fovea_v2=True,
            adapter_pt=FOVEA_V2_ROOT / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt",
            b210_dir=b210_dir,
            out_dir=out_dir,
            save_h2b_examples=True,
        )
        eval_radiothink_family_model(
            "RadioBridge_SFT_v3",
            is_fovea_v2=True,
            adapter_pt=FOVEA_V2_ROOT / "f1_fovea_sft/checkpoints/best_fovea_sft.pt",
            b210_dir=b210_dir,
            out_dir=out_dir,
        )
    elif args.group == "radiothink_grpo":
        eval_radiothink_family_model(
            "RadioThink_GRPO_v2",
            is_fovea_v2=True,
            adapter_pt=FOVEA_V2_ROOT / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt",
            b210_dir=b210_dir,
            out_dir=out_dir,
            save_h2b_examples=True,
        )


if __name__ == "__main__":
    main()
