"""Pure Classical Non-Neural DSP Baseline on Locked RadioThink Panels.
Evaluates deterministic Welch-PSD + Cyclic-Envelope + M2/M4 moment estimators
(ZERO neural weights) on Task 3A (CSPB), Task 3B + Task 4 (Off-Center Subband & DDC),
and Task 5 (5-Way Identifiability & Coexistence).
"""
import argparse
import time
from pathlib import Path
from typing import Tuple
import numpy as np
from scipy import signal

from ext_common import (
    VP_DIR,
    apply_group_derotation_filter,
    atomic_json,
    binary_roc_auc_and_eer,
    macro_f1_score,
    measure_quasi_demod_recovery,
    r2_and_mae,
    safe_acc,
)


def welch_psd_batch(iq_b2l: np.ndarray, nperseg: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    z = iq_b2l[:, 0].astype(np.float64) + 1j * iq_b2l[:, 1].astype(np.float64)
    freqs, psd = signal.welch(
        z,
        fs=1.0,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        return_onesided=False,
        axis=-1,
    )
    freqs = np.fft.fftshift(freqs)
    psd = np.fft.fftshift(psd, axes=-1)
    return freqs, psd


def dsp_estimate_subband(iq_b2l: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    freqs, psd = welch_psd_batch(iq_b2l, nperseg=256)
    # 7-bin moving average smoothing to flatten subcarrier/constellation ripples
    kernel = np.ones(7, dtype=np.float64) / 7.0
    n = len(iq_b2l)
    fc_hat = np.zeros(n, dtype=np.float64)
    bw_hat = np.zeros(n, dtype=np.float64)
    df = float(freqs[1] - freqs[0])
    for i in range(n):
        ps = np.convolve(psd[i], kernel, mode="same")
        noise_floor = float(np.percentile(ps, 20))
        pk = int(np.argmax(ps))
        pk_val = float(ps[pk])
        if pk_val <= noise_floor * 1.3:
            fc_hat[i] = 0.0
            bw_hat[i] = 0.20
            continue
        # -8 dB relative to plateau above noise floor
        thr = noise_floor + 0.16 * (pk_val - noise_floor)
        left = pk
        while left > 0 and ps[left - 1] >= thr:
            left -= 1
        right = pk
        while right < len(ps) - 1 and ps[right + 1] >= thr:
            right += 1
        f_l = float(freqs[left])
        f_r = float(freqs[right])
        fc_hat[i] = float(np.clip(0.5 * (f_l + f_r), -0.25, 0.25))
        bw_hat[i] = float(np.clip((right - left + 1) * df, 0.03, 0.46))
    return fc_hat, bw_hat


def dsp_estimate_cspb(iq_b2l: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    freqs, psd = welch_psd_batch(iq_b2l, nperseg=256)
    z = iq_b2l[:, 0].astype(np.float64) + 1j * iq_b2l[:, 1].astype(np.float64)
    n, L = z.shape
    kernel = np.ones(5, dtype=np.float64) / 5.0
    sym_est = np.zeros(n, dtype=np.float64)
    cfo_est = np.zeros(n, dtype=np.float64)
    rol_est = np.zeros(n, dtype=np.float64)
    snr_est = np.zeros(n, dtype=np.float64)

    for i in range(n):
        zi = z[i]
        ps = np.convolve(psd[i], kernel, mode="same")
        nf = float(np.percentile(ps, 15))
        pk = float(np.max(ps))
        # Normalized -6 dB bandwidth approximates symbol rate for Nyquist RRC
        thr_6db = nf + 0.25 * max(pk - nf, 1e-12)
        bw_6db = float(np.mean(ps >= thr_6db))
        # Cyclic |z|^2 FFT spike check around bw_6db
        sq = np.abs(zi) ** 2
        sq = sq - np.mean(sq)
        cyc_spec = np.abs(np.fft.rfft(sq))
        f_cyc = np.fft.rfftfreq(L, d=1.0)
        mask_cyc = (f_cyc >= 0.02) & (f_cyc <= 0.48)
        if np.any(mask_cyc):
            sub_c = cyc_spec[mask_cyc]
            sub_f = f_cyc[mask_cyc]
            idx_c = int(np.argmax(sub_c))
            if sub_c[idx_c] > 3.5 * np.median(sub_c):
                sym_est[i] = float(sub_f[idx_c])
            else:
                sym_est[i] = bw_6db
        else:
            sym_est[i] = bw_6db

        # In-band vs out-of-band PSD SNR estimate clamped to [-20, 35] dB
        mask_in = np.abs(freqs) <= max(0.45 * sym_est[i], 0.05)
        p_in = float(np.mean(ps[mask_in])) if np.any(mask_in) else pk
        p_out = float(np.percentile(ps, 20))
        snr_lin = max((p_in - p_out) / max(p_out, 1e-12), 1e-3)
        snr_est[i] = float(np.clip(10.0 * np.log10(snr_lin), -20.0, 35.0))

        # Fine CFO via M4/M2 phase increment or spectral centroid on centered band
        r1 = np.sum(zi[1:] * np.conj(zi[:-1]))
        r4 = np.sum((zi[1:] ** 4) * np.conj(zi[:-1] ** 4))
        cfo_4 = np.angle(r4) / (8.0 * np.pi)
        cfo_1 = np.angle(r1) / (2.0 * np.pi)
        cfo_est[i] = float(np.clip(0.5 * (cfo_4 + cfo_1), -0.005, 0.005))

        # Roll-off proxy from -3 dB to -15 dB transition slope
        thr_3 = nf + 0.50 * max(pk - nf, 1e-12)
        thr_15 = nf + 0.032 * max(pk - nf, 1e-12)
        bw3 = max(float(np.mean(ps >= thr_3)), 1e-3)
        bw15 = float(np.mean(ps >= thr_15))
        rol_est[i] = float(np.clip((bw15 - bw3) / bw3, 0.0, 1.0))
    return sym_est, cfo_est, rol_est, snr_est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Task 3A + 3B + 4
    with np.load(VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False) as p34:
        ne_c = 64 if args.smoke else len(p34["cspb_eval_iq"])
        iq_c = p34["cspb_eval_iq"][:ne_c]
        yt_sym = p34["cspb_eval_sym_rate"][:ne_c]
        yt_cfo = p34["cspb_eval_cfo"][:ne_c]
        yt_rol = p34["cspb_eval_rolloff"][:ne_c]
        rv_c = p34["cspb_eval_rolloff_valid"][:ne_c] == 1
        yt_snr = p34["cspb_eval_snr_db"][:ne_c]

        ne_b = 64 if args.smoke else len(p34["bridge_eval_cor_iq"])
        cor_eval = p34["bridge_eval_cor_iq"][:ne_b]
        ref_eval = p34["bridge_eval_ref_iq"][:ne_b]
        fs_b = p34["bridge_eval_fs_hz"][:ne_b]
        yt_fc = p34["bridge_eval_fc_norm"][:ne_b]
        yt_bw = p34["bridge_eval_bw_norm"][:ne_b]

    t_c0 = time.perf_counter()
    pr_sym, pr_cfo, pr_rol, pr_snr = dsp_estimate_cspb(iq_c)
    lat_t3a_ms = round(1000.0 * (time.perf_counter() - t_c0) / max(ne_c, 1), 3)

    sym_r2, sym_mae = r2_and_mae(yt_sym, pr_sym)
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, pr_cfo)
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv_c], pr_rol[rv_c]) if np.any(rv_c) else (0.0, 0.0)
    snr_r2, snr_mae = r2_and_mae(yt_snr, pr_snr)

    t_b0 = time.perf_counter()
    fc_hat, bw_hat = dsp_estimate_subband(cor_eval)
    s_hat = apply_group_derotation_filter(cor_eval, fc_hat, bw_hat)
    lat_t34_ms = round(1000.0 * (time.perf_counter() - t_b0) / max(ne_b, 1), 3)

    br_fc_r2, br_fc_mae = r2_and_mae(yt_fc, fc_hat)
    br_bw_r2, _ = r2_and_mae(yt_bw, bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - yt_fc) * fs_b) / 1e3)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_eval, ref_eval, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat, ref_eval, block_len=64)

    # Task 5: Pure DSP threshold calibration strictly on role == 0, eval on role == 1
    with np.load(VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        r0 = np.flatnonzero(d5["role"] == 0)
        r1 = np.flatnonzero(d5["role"] == 1)
        if args.smoke:
            r0, r1 = r0[:200], r1[:100]
        iq5_tr, fsk5_tr, y5_tr = d5["iq"][r0], d5["fs_known"][r0], d5["label"][r0]
        iq5_ev, fsk5_ev, y5_ev = d5["iq"][r1], d5["fs_known"][r1], d5["label"][r1]

    def _dsp_t5_features(iq_arr):
        _, psd = welch_psd_batch(iq_arr, nperseg=128)
        ps = np.apply_along_axis(lambda a: np.convolve(a, np.ones(5) / 5.0, mode="same"), 1, psd)
        p_med = np.percentile(ps, 25, axis=1)
        p_max = np.max(ps, axis=1)
        p_p95 = np.percentile(ps, 95, axis=1)
        papr_db = 10.0 * np.log10(np.maximum(p_max, 1e-12) / np.maximum(p_med, 1e-12))
        flatness = np.exp(np.mean(np.log(np.maximum(ps, 1e-12)), axis=1)) / np.maximum(np.mean(ps, axis=1), 1e-12)
        # Bimodal count: fraction of spectrum > 0.35 * max separated from main peak
        bimod = np.zeros(len(ps), dtype=np.float64)
        for i in range(len(ps)):
            pk = int(np.argmax(ps[i]))
            thr = p_med[i] + 0.25 * (p_max[i] - p_med[i])
            above = ps[i] >= thr
            # Check gap at least 6 bins wide between two peaks
            idx_a = np.flatnonzero(above)
            if len(idx_a) >= 4:
                gaps = np.diff(idx_a)
                bimod[i] = float(np.max(gaps)) if len(gaps) else 0.0
        return papr_db, flatness, bimod

    t_50 = time.perf_counter()
    papr_tr, flat_tr, bim_tr = _dsp_t5_features(iq5_tr)
    # Grid search simple physical thresholds strictly on train split role==0
    best_acc, best_cfg = -1.0, (2.5, 6.0, 8.0)
    for t_empty in (1.5, 2.2, 3.0, 3.8):
        for t_low in (5.0, 7.0, 9.0, 11.0):
            for t_bim in (6.0, 10.0, 14.0, 18.0):
                pr = np.zeros(len(y5_tr), dtype=np.int64)
                pr[fsk5_tr == 0] = 2
                pr[(fsk5_tr == 1) & (papr_tr < t_empty)] = 4
                pr[(fsk5_tr == 1) & (papr_tr >= t_empty) & (papr_tr < t_low)] = 1
                pr[(fsk5_tr == 1) & (papr_tr >= t_low) & (bim_tr >= t_bim)] = 3
                ac = float(np.mean(pr == y5_tr))
                if ac > best_acc:
                    best_acc, best_cfg = ac, (t_empty, t_low, t_bim)

    papr_ev, flat_ev, bim_ev = _dsp_t5_features(iq5_ev)
    t_empty, t_low, t_bim = best_cfg
    pr5 = np.zeros(len(y5_ev), dtype=np.int64)
    pr5[fsk5_ev == 0] = 2
    pr5[(fsk5_ev == 1) & (papr_ev < t_empty)] = 4
    pr5[(fsk5_ev == 1) & (papr_ev >= t_empty) & (papr_ev < t_low)] = 1
    pr5[(fsk5_ev == 1) & (papr_ev >= t_low) & (bim_ev >= t_bim)] = 3
    lat_t5_ms = round(1000.0 * (time.perf_counter() - t_50) / max(len(y5_ev), 1), 3)

    coll_sub = np.isin(y5_ev, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y5_ev[coll_sub] == 3).astype(np.int64), (pr5[coll_sub] == 3).astype(np.float64))

    res = {
        "model": "Classical_Welch_Cyclic_DSP",
        "trainable_params_millions": 0.0,
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_rolloff_MAE": round(rol_mae, 5),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_cspb_snr_MAE_db": round(snr_mae, 3),
        "T3_latency_ms_per_sample": lat_t3a_ms,
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
        "T4_latency_ms_per_sample": lat_t34_ms,
        "T5_adjudication_5way_acc_pct": safe_acc(pr5, y5_ev),
        "T5_adjudication_5way_macro_f1_pct": round(100.0 * macro_f1_score(y5_ev, pr5, 5), 2),
        "T5_real_collision_recall_pct": safe_acc(pr5, y5_ev, y5_ev == 3),
        "T5_thermal_noise_empty_recall_pct": safe_acc(pr5, y5_ev, y5_ev == 4),
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_real_collision_eer_pct": round(coll_eer, 2),
        "T5_clock_identifiability_acc_pct": safe_acc(pr5, y5_ev, np.isin(y5_ev, [0, 2])),
        "T5_latency_ms_per_sample": lat_t5_ms,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / "Classical_DSP_summary.json", res)
    print(res, flush=True)


if __name__ == "__main__":
    main()
