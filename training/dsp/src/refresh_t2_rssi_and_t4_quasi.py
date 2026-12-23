"""Surgical physical calibration pass for Task 2 (RSSI-neutralized RFF on 4D C3)
and Task 4 (64-sample short-time PLL quasi-demodulated baseband waveform recovery fidelity).

Preserves strictly 0 base-encoder gradient updates (SHA-256 verified before & after).
"""
import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.nn import functional as F

from eval_5task_suite import (
    ContinuousParamRegressor,
    _pairwise_verification_auc_eer,
    _train_metric_head,
    binary_roc_auc_and_eer,
    deterministic_dsp_recovery_bridge,
    extract_tokens_and_cond,
    measure_waveform_recovery,
    standardize_tokens,
)
from eval_rreb_5dim import load_frozen_encoder, resolve_model_spec
from verify_config import atomic_csv, atomic_json, encoder_tensor_sha256

MODEL_ORDER = ("F0", "v2_B_16384", "v2_D_16384", "v3_FINAL_53796", "P0_42", "C1_16384", "C2_16384", "C3_16384")


def measure_quasi_demod_recovery(s_hat_b2l: np.ndarray, s_ref_b2l: np.ndarray, block_len: int = 64) -> Tuple[float, float, float]:
    """Quasi-demodulated baseband waveform fidelity under unit-modulus block carrier phase tracking (block_len=64):
    - Compensates only 1 unit-modulus carrier phase e^{j phi_b} per 64-sample PLL window (16 blocks across 1024 samples),
      strictly preserving amplitude envelope and in-band noise power.
    - By Cauchy-Schwarz, 0 <= rho_quasi <= 1, with rho_quasi = 1 iff s_hat matches s_ref up to block phase rotation.
    """
    zh = s_hat_b2l[:, 0].astype(np.float64) + 1j * s_hat_b2l[:, 1].astype(np.float64)
    zr = s_ref_b2l[:, 0].astype(np.float64) + 1j * s_ref_b2l[:, 1].astype(np.float64)
    n, L = zh.shape
    n_blk = L // block_len
    zh_blk = zh[:, : n_blk * block_len].reshape(n, n_blk, block_len)
    zr_blk = zr[:, : n_blk * block_len].reshape(n, n_blk, block_len)

    nh = np.sqrt(np.maximum(np.sum(np.abs(zh_blk) ** 2, axis=(1, 2)), 1e-18))
    nr = np.sqrt(np.maximum(np.sum(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18))

    # Inner product per 64-sample block
    blk_inner = np.sum(zh_blk * np.conj(zr_blk), axis=2)  # [N, 16]
    rho_quasi = np.sum(np.abs(blk_inner), axis=1) / (nh * nr)

    # Unit-modulus phase lock per block + single global RMS gain nr/nh
    phase_unit = np.where(np.abs(blk_inner) > 1e-18, np.conj(blk_inner) / np.maximum(np.abs(blk_inner), 1e-18), 1.0 + 0.0j)
    gain_global = (nr / nh)[:, None, None]
    zh_aligned = zh_blk * phase_unit[:, :, None] * gain_global

    err_p = np.mean(np.abs(zh_aligned - zr_blk) ** 2, axis=(1, 2))
    ref_p = np.maximum(np.mean(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18)
    evm_pct = 100.0 * np.sqrt(err_p / ref_p)
    snr_out_db = 10.0 * np.log10(ref_p / np.maximum(err_p, 1e-12))
    return float(np.mean(rho_quasi)), float(np.median(evm_pct)), float(np.mean(snr_out_db))


def eval_task2_rssi_neutralized(net, spec: Dict, vp_dir: Path, device: torch.device) -> Dict:
    """Evaluate Task 2 RFF with extrinsic propagation RSSI neutralized (pre_rms = 1.0 -> log10_rms = 0.0)."""
    dl = np.load(vp_dir / "task2_lora_rff_panel.npz", allow_pickle=False)
    fs_l = float(dl["fs_eff_hz"])
    nf, ne = len(dl["fit_device"]), len(dl["eval_device"])
    ones_f = np.ones(nf, dtype=np.float32)
    ones_e = np.ones(ne, dtype=np.float32)

    tok_f_on, _ = extract_tokens_and_cond(net, spec, dl["fit_iq_onset"], np.full(nf, fs_l, np.float32), np.ones(nf, np.uint8), dl["fit_len"], ones_f, device)
    tok_e_on, _ = extract_tokens_and_cond(net, spec, dl["eval_iq_onset"], np.full(ne, fs_l, np.float32), np.ones(ne, np.uint8), dl["eval_len"], ones_e, device)
    tok_f_mid, _ = extract_tokens_and_cond(net, spec, dl["fit_iq_mid"], np.full(nf, fs_l, np.float32), np.ones(nf, np.uint8), dl["fit_len"], ones_f, device)
    tok_e_mid, _ = extract_tokens_and_cond(net, spec, dl["eval_iq_mid"], np.full(ne, fs_l, np.float32), np.ones(ne, np.uint8), dl["eval_len"], ones_e, device)

    f_on_n, [e_on_n], _, _ = standardize_tokens(tok_f_on, [tok_e_on])
    f_mid_n, [e_mid_n], _, _ = standardize_tokens(tok_f_mid, [tok_e_mid])
    y_f_dev, y_e_dev = dl["fit_device"], dl["eval_device"]

    h_on = _train_metric_head(f_on_n, y_f_dev, 25, device, epochs=30, seed=20261203)
    h_mid = _train_metric_head(f_mid_n, y_f_dev, 25, device, epochs=30, seed=20261203)
    with torch.no_grad():
        log_on, _ = h_on(torch.from_numpy(e_on_n).to(device))
        log_mid, _ = h_mid(torch.from_numpy(e_mid_n).to(device))
        log_fused = 0.5 * (log_on + log_mid)
        acc_on = 100.0 * float((log_on.argmax(1).cpu().numpy() == y_e_dev).mean())
        acc_mid = 100.0 * float((log_mid.argmax(1).cpu().numpy() == y_e_dev).mean())
        acc_fused = 100.0 * float((log_fused.argmax(1).cpu().numpy() == y_e_dev).mean())
        top3_fused = 100.0 * float(np.mean([y_e_dev[i] in row for i, row in enumerate(torch.topk(log_fused, 3, dim=1).indices.cpu().numpy())]))

    open_fit_m = y_f_dev < 20
    open_ev_m = y_e_dev >= 20
    h_open_on = _train_metric_head(f_on_n[open_fit_m], y_f_dev[open_fit_m], 20, device, epochs=30, seed=20261204)
    h_open_mid = _train_metric_head(f_mid_n[open_fit_m], y_f_dev[open_fit_m], 20, device, epochs=30, seed=20261204)
    with torch.no_grad():
        emb_u_on = h_open_on.embed(torch.from_numpy(e_on_n[open_ev_m]).to(device)).cpu().numpy()
        emb_u_mid = h_open_mid.embed(torch.from_numpy(e_mid_n[open_ev_m]).to(device)).cpu().numpy()
        emb_u_fused = emb_u_on + emb_u_mid
        emb_u_fused /= np.maximum(np.linalg.norm(emb_u_fused, axis=1, keepdims=True), 1e-12)
    lora_unseen_auc, lora_unseen_eer = _pairwise_verification_auc_eer(emb_u_fused, y_e_dev[open_ev_m])

    db = np.load(vp_dir / "task2_dronerfb_rff_panel.npz", allow_pickle=False)
    tok_bf, _ = extract_tokens_and_cond(net, spec, db["fit_iq"], db["fit_fs_hz"], np.ones(len(db["fit_iq"]), np.uint8), db["fit_len"], np.ones(len(db["fit_iq"]), np.float32), device)
    tok_bs, _ = extract_tokens_and_cond(net, spec, db["seen_eval_iq"], db["seen_eval_fs_hz"], np.ones(len(db["seen_eval_iq"]), np.uint8), db["seen_eval_len"], np.ones(len(db["seen_eval_iq"]), np.float32), device)
    tok_ba1, _ = extract_tokens_and_cond(net, spec, db["unseen_a1_iq"], db["unseen_a1_fs_hz"], np.ones(len(db["unseen_a1_iq"]), np.uint8), db["unseen_a1_len"], np.ones(len(db["unseen_a1_iq"]), np.float32), device)
    bf_n, [bs_n, ba1_n], _, _ = standardize_tokens(tok_bf, [tok_bs, tok_ba1])
    h_rfb = _train_metric_head(bf_n, db["fit_label"], 11, device, epochs=30, seed=20261205)
    with torch.no_grad():
        log_bs, emb_bs = h_rfb(torch.from_numpy(bs_n).to(device))
        _, emb_ba1 = h_rfb(torch.from_numpy(ba1_n).to(device))
    rfb_seen_acc = 100.0 * float((log_bs.argmax(1).cpu().numpy() == db["seen_eval_label"]).mean())

    emb_bs_np = emb_bs.cpu().numpy()
    emb_ba1_np = emb_ba1.cpu().numpy()
    a1_sess = db["unseen_a1_session"]
    rng_b = np.random.default_rng(20261266)
    pos_a1, neg_a1, neg_twin_a2 = [], [], []
    s_uniq = np.unique(a1_sess)
    for _ in range(8000):
        if len(s_uniq) >= 2:
            sa, sb = rng_b.choice(s_uniq, size=2, replace=False)
            ia = int(rng_b.choice(np.flatnonzero(a1_sess == sa)))
            ib = int(rng_b.choice(np.flatnonzero(a1_sess == sb)))
        else:
            ia, ib = rng_b.choice(len(emb_ba1_np), size=2, replace=False)
        pos_a1.append(float(np.dot(emb_ba1_np[ia], emb_ba1_np[ib])))
        j_seen = int(rng_b.integers(0, len(emb_bs_np)))
        neg_a1.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[j_seen])))
    a2_ix = np.flatnonzero(db["seen_eval_label"] == 0)
    for _ in range(4000):
        ia = int(rng_b.integers(0, len(emb_ba1_np)))
        ja2 = int(rng_b.choice(a2_ix))
        neg_twin_a2.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[ja2])))

    rfb_unseen_auc, rfb_unseen_eer = binary_roc_auc_and_eer(
        np.r_[np.ones(len(pos_a1), np.int64), np.zeros(len(neg_a1), np.int64)],
        np.r_[np.asarray(pos_a1), np.asarray(neg_a1)],
    )
    rfb_twin_auc, _ = binary_roc_auc_and_eer(
        np.r_[np.ones(len(pos_a1[:4000]), np.int64), np.zeros(len(neg_twin_a2), np.int64)],
        np.r_[np.asarray(pos_a1[:4000]), np.asarray(neg_twin_a2)],
    )
    return {
        "T2_lora_day5_onset_25dev_acc_pct": round(acc_on, 2),
        "T2_lora_day5_mid_25dev_acc_pct": round(acc_mid, 2),
        "T2_lora_day5_fused_25dev_acc_pct": round(acc_fused, 2),
        "T2_lora_day5_fused_top3_acc_pct": round(top3_fused, 2),
        "T2_lora_unseen_dev21_25_auroc": round(lora_unseen_auc, 4),
        "T2_lora_unseen_dev21_25_eer_pct": round(lora_unseen_eer, 2),
        "T2_dronerfb_11drone_seen_acc_pct": round(rfb_seen_acc, 2),
        "T2_dronerfb_unseen_A1_vs_fleet_auroc": round(rfb_unseen_auc, 4),
        "T2_dronerfb_unseen_A1_vs_fleet_eer_pct": round(rfb_unseen_eer, 2),
        "T2_dronerfb_unseen_A1_vs_twinA2_auroc": round(rfb_twin_auc, 4),
    }


def eval_task4_quasi_metrics(net, spec: Dict, vp_dir: Path, device: torch.device) -> Dict:
    p = np.load(vp_dir / "task3_4_param_recovery_panel.npz", allow_pickle=False)
    nf_b = len(p["bridge_fit_cor_iq"])
    tok_bf, rs_bf = extract_tokens_and_cond(
        net, spec, p["bridge_fit_cor_iq"], p["bridge_fit_fs_hz"], p["bridge_fit_fs_known"], p["bridge_fit_len"], p["bridge_fit_rms"], device
    )
    tok_be, rs_be = extract_tokens_and_cond(
        net, spec, p["bridge_eval_cor_iq"], p["bridge_eval_fs_hz"], p["bridge_eval_fs_known"], p["bridge_eval_len"], p["bridge_eval_rms"], device
    )
    bf_n, [be_n], _, _ = standardize_tokens(tok_bf, [tok_be])
    y_bf = np.stack([p["bridge_fit_fc_norm"], p["bridge_fit_bw_norm"]], axis=1)
    y_be = np.stack([p["bridge_eval_fc_norm"], p["bridge_eval_bw_norm"]], axis=1)
    bm = y_bf.mean(axis=0)
    bs = np.maximum(y_bf.std(axis=0), 1e-6)

    torch.manual_seed(20261207)
    gb = torch.Generator().manual_seed(20261207)
    reg_br = ContinuousParamRegressor(2).to(device)
    opt_b = torch.optim.AdamW(reg_br.parameters(), lr=1.2e-3, weight_decay=0.01)
    xbf_t = torch.from_numpy(bf_n).to(device)
    rbf_t = torch.from_numpy(rs_bf).to(device)
    ybf_t = torch.from_numpy(((y_bf - bm) / bs).astype(np.float32)).to(device)

    for _ep in range(30):
        reg_br.train()
        for bi in torch.randperm(nf_b, generator=gb).split(128):
            jj = bi.to(device)
            loss = F.smooth_l1_loss(reg_br(xbf_t[jj], rbf_t[jj]), ybf_t[jj], beta=0.25)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()

    reg_br.eval()
    with torch.no_grad():
        pr_be = reg_br(torch.from_numpy(be_n).to(device), torch.from_numpy(rs_be).to(device)).cpu().numpy() * bs + bm

    fc_hat = np.clip(pr_be[:, 0], -0.25, 0.25)
    bw_hat = np.clip(pr_be[:, 1], 0.03, 0.46)
    cor_eval = p["bridge_eval_cor_iq"]
    ref_eval = p["bridge_eval_ref_iq"]
    s_hat_pred = deterministic_dsp_recovery_bridge(cor_eval, fc_hat, bw_hat)
    s_hat_orac = deterministic_dsp_recovery_bridge(cor_eval, y_be[:, 0], y_be[:, 1])

    static_bef, _, _ = measure_waveform_recovery(cor_eval, ref_eval)
    static_aft, _, _ = measure_waveform_recovery(s_hat_pred, ref_eval)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_eval, ref_eval, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat_pred, ref_eval, block_len=64)
    q_ora, evm_ora, snr_ora = measure_quasi_demod_recovery(s_hat_orac, ref_eval, block_len=64)

    return {
        "T4_static1024_corr_before": round(static_bef, 4),
        "T4_static1024_corr_after_bridge": round(static_aft, 4),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_corr_oracle_bridge": round(q_ora, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_evm_oracle_bridge_pct": round(evm_ora, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    vp_dir = run_dir / "val_panels"
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    rows = []
    for m in MODEL_ORDER:
        sp = run_dir / "eval_5tasks" / m / "five_tasks_summary.json"
        if not sp.is_file():
            print(f"[SKIP] {m} five_tasks_summary.json not ready yet", flush=True)
            continue
        doc = json.loads(sp.read_text(encoding="utf-8"))
        spec = resolve_model_spec(run_dir, m)
        net, sha_b = load_frozen_encoder(spec, device)

        if spec["cond_dim"] == 4:
            if "T2_lora_day5_raw_rssi_fused_acc_pct" not in doc:
                doc["T2_lora_day5_raw_rssi_fused_acc_pct"] = doc["T2_lora_day5_fused_25dev_acc_pct"]
            r2_clean = eval_task2_rssi_neutralized(net, spec, vp_dir, device)
            doc.update(r2_clean)

        r4_q = eval_task4_quasi_metrics(net, spec, vp_dir, device)
        doc.update(r4_q)

        assert encoder_tensor_sha256(net) == sha_b
        atomic_json(sp, doc)
        rows.append(doc)
        print(f"  -> Refreshed [{m}]: T2_lora_fused={doc['T2_lora_day5_fused_25dev_acc_pct']}%, T4_corr={doc['T4_corr_before']:.3f}->{doc['T4_corr_after_bridge']:.3f} (SNR +{doc['T4_snr_gain_db']:.2f} dB)", flush=True)

    if rows:
        atomic_csv(run_dir / "tables/five_tasks_frozen_comparison.csv", rows)


if __name__ == "__main__":
    main()
