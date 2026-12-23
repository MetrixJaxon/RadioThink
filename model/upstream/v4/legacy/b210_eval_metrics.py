"""Unified Zero-Shot USRP B210 Hardware Testbed Scoring, 95% Bootstrap CIs,
8-Tier SNR-to-PA-Compression Curves, Expected Calibration Error (ECE), and H4 Wild Wi-Fi ROC Engine.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    from scipy import signal as _scipy_signal
except ImportError:
    _scipy_signal = None

SCHEME_NAMES = ("Single_Carrier", "OFDM_MultiCarrier", "CSS_ChirpSpread", "FHSS_FreqHopping")
FAMILY_NAMES = ("ASK_OOK", "PSK", "QAM", "APSK", "FSK_CPM", "AM", "FM", "OFDM_MC", "CSS_CHIRP", "FHSS_BURST")
ORDER_BINS = (0, 2, 4, 8, 16, 32, 64, 128, 256)
FAM_TO_VALID_SCHEME = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 1, 8: 2, 9: 3}

ADJUDICATION_STATES = (
    "IDENTIFIABLE_CLEAN",
    "AMBIGUOUS_LOW_SNR_ORDER",
    "CLOCK_UNKNOWN_NORM_ONLY",
    "COCHANNEL_COLLISION",
    "THERMAL_NOISE_EMPTY",
)

TIER_ORDER = (
    "tier0_noise_m3dB",
    "tier1_noise_p1dB",
    "tier2_low_p5dB",
    "tier3_mid_p9dB",
    "tier4_mid_p15dB",
    "tier5_high_p22dB",
    "tier6_high_p30dB",
    "tier7_pa_comp85",
)

BAYES_U_EXACT_ORDER = 1.00
BAYES_U_ABSTAIN_FAMILY = 0.64
BAYES_U_WRONG_ORDER = 0.05
BAYES_U_WRONG_FAMILY = -0.20
BAYES_THRESHOLD = (BAYES_U_ABSTAIN_FAMILY - BAYES_U_WRONG_ORDER) / (BAYES_U_EXACT_ORDER - BAYES_U_WRONG_ORDER)


def atomic_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def safe_acc(pred: np.ndarray, true: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    if mask is None:
        return round(100.0 * float(np.mean(pred == true)), 2) if len(true) else 0.0
    if not np.any(mask):
        return 0.0
    return round(100.0 * float(np.mean(pred[mask] == true[mask])), 2)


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


def binary_roc_curve_auc_eer(y_true_01: np.ndarray, scores: np.ndarray) -> Tuple[float, float, List[float], List[float]]:
    y = np.asarray(y_true_01, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 50.0, [0.0, 1.0], [0.0, 1.0]
    # Group tied scores so discrete 0/1 classifiers produce an exact piecewise-linear ROC without order artifacts!
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    thresh_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted == 1)[thresh_idx]
    fps = np.cumsum(y_sorted == 0)[thresh_idx]
    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    if fpr[-1] < 1.0 or tpr[-1] < 1.0:
        fpr = np.r_[fpr, 1.0]
        tpr = np.r_[tpr, 1.0]
    fnr = 1.0 - tpr
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = 50.0 * float(fpr[idx_eer] + fnr[idx_eer])
    # Downsample ROC curve to <= 64 points for compact JSON serialization
    if len(fpr) > 64:
        sel = np.unique(np.linspace(0, len(fpr) - 1, 64).round().astype(int))
        fpr_l = [round(float(x), 4) for x in fpr[sel]]
        tpr_l = [round(float(x), 4) for x in tpr[sel]]
    else:
        fpr_l = [round(float(x), 4) for x in fpr]
        tpr_l = [round(float(x), 4) for x in tpr]
    return auc, eer_pct, fpr_l, tpr_l


def compute_ece_15bin(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 15) -> float:
    """15-bin Expected Calibration Error (ECE in percentage points)."""
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    corr = np.asarray(correctness, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = float(len(conf))
    for b in range(n_bins):
        if b == n_bins - 1:
            m = (conf >= edges[b]) & (conf <= edges[b + 1])
        else:
            m = (conf >= edges[b]) & (conf < edges[b + 1])
        cnt = int(np.sum(m))
        if cnt > 0:
            acc_b = float(np.mean(corr[m]))
            conf_b = float(np.mean(conf[m]))
            ece += (cnt / n_tot) * abs(acc_b - conf_b)
    return round(100.0 * ece, 2)


def compute_bayes_utility_vector(
    pr_fam: np.ndarray,
    ev_fam: np.ndarray,
    pr_ord: np.ndarray,
    ev_ord: np.ndarray,
    pr_defer: np.ndarray,
) -> np.ndarray:
    fam_ok = (pr_fam == ev_fam)
    ord_ok = fam_ok & (pr_ord == ev_ord)
    u = np.where(
        ~fam_ok,
        BAYES_U_WRONG_FAMILY,
        np.where(
            pr_defer,
            np.where(ev_ord >= 1, BAYES_U_ABSTAIN_FAMILY, 0.20),
            np.where(ord_ok, BAYES_U_EXACT_ORDER, BAYES_U_WRONG_ORDER),
        ),
    )
    return u.astype(np.float64)


def bootstrap_mean_ci(values_1d: np.ndarray, n_boot: int = 2000, seed: int = 20261215, scale: float = 1.0, digits: int = 2) -> List[float]:
    v = np.asarray(values_1d, dtype=np.float64) * scale
    if len(v) <= 1:
        val = round(float(np.mean(v)) if len(v) else 0.0, digits)
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = np.mean(v[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), digits), round(float(hi), digits)]


def bootstrap_func_ci(y_true: np.ndarray, y_pred: np.ndarray, fn, n_boot: int = 1500, seed: int = 20261215, digits: int = 4) -> List[float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if len(yt) <= 2:
        v = round(float(fn(yt, yp)), digits)
        return [v, v]
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    n = len(yt)
    for b in range(n_boot):
        ix = rng.integers(0, n, size=n)
        vals[b] = float(fn(yt[ix], yp[ix]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), digits), round(float(hi), digits)]


_KAISER_TAP_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def apply_group_derotation_filter(
    corrupted_b2l: np.ndarray,
    fc_hat_norm: np.ndarray,
    bw_hat_norm: np.ndarray,
    n_taps: int = 129,
) -> np.ndarray:
    m = len(corrupted_b2l)
    L = corrupted_b2l.shape[2]
    n_ax = np.arange(L, dtype=np.float64)
    out = np.empty_like(corrupted_b2l, dtype=np.float32)
    half_d = (n_taps - 1) // 2

    for i in range(m):
        z_in = corrupted_b2l[i, 0].astype(np.float64) + 1j * corrupted_b2l[i, 1].astype(np.float64)
        z_derot = z_in * np.exp(-1j * 2.0 * math.pi * float(fc_hat_norm[i]) * n_ax)
        f_cut = float(np.clip(0.62 * float(bw_hat_norm[i]), 0.030, 0.450))
        q_cut = round(f_cut * 200.0) / 200.0
        ck = (n_taps, q_cut)
        if ck not in _KAISER_TAP_CACHE:
            if _scipy_signal is not None:
                _KAISER_TAP_CACHE[ck] = _scipy_signal.firwin(n_taps, cutoff=q_cut, window=("kaiser", 5.653), fs=1.0).astype(np.float64)
            else:
                alpha = 0.5 * (n_taps - 1)
                m_ax = np.arange(n_taps, dtype=np.float64) - alpha
                h_raw = 2.0 * q_cut * np.sinc(2.0 * q_cut * m_ax) * np.kaiser(n_taps, 5.653)
                _KAISER_TAP_CACHE[ck] = (h_raw / np.sum(h_raw)).astype(np.float64)
        h_fir = _KAISER_TAP_CACHE[ck]
        z_pad = np.pad(z_derot, (half_d, half_d), mode="reflect")
        if _scipy_signal is not None:
            z_filt = _scipy_signal.fftconvolve(z_pad, h_fir, mode="valid")[:L]
        else:
            z_filt = np.convolve(z_pad, h_fir, mode="valid")[:L]
        rms = math.sqrt(float(np.mean(np.abs(z_filt) ** 2)))
        z_clean = z_filt / max(rms, 1e-12)
        out[i, 0] = z_clean.real.astype(np.float32)
        out[i, 1] = z_clean.imag.astype(np.float32)
    return out


def measure_quasi_demod_per_sample(s_hat_b2l: np.ndarray, s_ref_b2l: np.ndarray, block_len: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    zh = s_hat_b2l[:, 0].astype(np.float64) + 1j * s_hat_b2l[:, 1].astype(np.float64)
    zr = s_ref_b2l[:, 0].astype(np.float64) + 1j * s_ref_b2l[:, 1].astype(np.float64)
    n, L = zh.shape
    n_blk = L // block_len
    zh_blk = zh[:, : n_blk * block_len].reshape(n, n_blk, block_len)
    zr_blk = zr[:, : n_blk * block_len].reshape(n, n_blk, block_len)

    nh = np.sqrt(np.maximum(np.sum(np.abs(zh_blk) ** 2, axis=(1, 2)), 1e-18))
    nr = np.sqrt(np.maximum(np.sum(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18))
    blk_inner = np.sum(zh_blk * np.conj(zr_blk), axis=2)
    rho_vec = np.sum(np.abs(blk_inner), axis=1) / (nh * nr)

    phase_unit = np.where(np.abs(blk_inner) > 1e-18, np.conj(blk_inner) / np.maximum(np.abs(blk_inner), 1e-18), 1.0 + 0.0j)
    gain_global = (nr / nh)[:, None, None]
    zh_aligned = zh_blk * phase_unit[:, :, None] * gain_global

    err_p = np.mean(np.abs(zh_aligned - zr_blk) ** 2, axis=(1, 2))
    ref_p = np.maximum(np.mean(np.abs(zr_blk) ** 2, axis=(1, 2)), 1e-18)
    evm_vec = 100.0 * np.sqrt(err_p / ref_p)
    snr_vec = 10.0 * np.log10(ref_p / np.maximum(err_p, 1e-12))
    return rho_vec, evm_vec, snr_vec


def evaluate_b210_h1_h3(
    pr_sch: np.ndarray,
    pr_fam: np.ndarray,
    pr_ord: np.ndarray,
    pr_defer: np.ndarray,
    pr_fam_mm: Optional[np.ndarray],
    ev_sch: np.ndarray,
    ev_fam: np.ndarray,
    ev_ord: np.ndarray,
    ev_snr: np.ndarray,
    ev_held: np.ndarray,
    gain_tier: np.ndarray,
    is_pa_comp: np.ndarray,
    order_conf: Optional[np.ndarray] = None,
) -> Tuple[Dict, Dict]:
    is_lin = (is_pa_comp == 0)
    is_pa = (is_pa_comp == 1)
    m_lin_snr4 = is_lin & (ev_snr >= 2.5)  # Tiers 2..6 (measured median +4.24 to +32.07 dB)
    m_sc_lin_snr4 = m_lin_snr4 & (ev_sch == 0)
    m_seen_lin_snr4 = m_lin_snr4 & (ev_held == 0)
    m_unseen_lin = is_lin & (ev_held == 1) & (ev_snr >= -1.0)  # Tiers 1..6 (SNR >= 0 dB)

    m_sc_disc_all = (ev_held == 0) & (ev_sch == 0) & (ev_ord >= 1)
    m_sc_disc_lin = m_sc_disc_all & is_lin
    m_sc_disc_pa = m_sc_disc_all & is_pa
    m_sc_disc_low = m_sc_disc_lin & (ev_snr < 2.5)   # Tiers 0..1 (-3.5 to +0.2 dB)
    m_sc_disc_high = m_sc_disc_lin & (ev_snr >= 18.0)  # Tiers 5..6 (+21 to +32 dB)

    tree_ok = np.array(
        [
            (pr_fam[i] >= 0 and pr_sch[i] >= 0 and FAM_TO_VALID_SCHEME.get(int(pr_fam[i]), -1) == int(pr_sch[i]))
            for i in range(len(ev_fam))
        ],
        dtype=bool,
    )

    # Selective accuracy & Bayes utility over all seen discrete single-carrier bursts (including noise + PA compression!)
    forced_ok_vec = ((pr_fam[m_sc_disc_all] == ev_fam[m_sc_disc_all]) & (pr_ord[m_sc_disc_all] == ev_ord[m_sc_disc_all])).astype(np.float64)
    sel_ok_vec = np.where(
        pr_defer[m_sc_disc_all],
        pr_fam[m_sc_disc_all] == ev_fam[m_sc_disc_all],
        (pr_fam[m_sc_disc_all] == ev_fam[m_sc_disc_all]) & (pr_ord[m_sc_disc_all] == ev_ord[m_sc_disc_all]),
    ).astype(np.float64)

    u_pol_all = compute_bayes_utility_vector(pr_fam[m_sc_disc_all], ev_fam[m_sc_disc_all], pr_ord[m_sc_disc_all], ev_ord[m_sc_disc_all], pr_defer[m_sc_disc_all])
    u_for_all = compute_bayes_utility_vector(pr_fam[m_sc_disc_all], ev_fam[m_sc_disc_all], pr_ord[m_sc_disc_all], ev_ord[m_sc_disc_all], np.zeros(int(m_sc_disc_all.sum()), dtype=bool))

    # PA-Compression Tier 7 (TX = 85 dB) dedicated breakdown
    u_pol_pa = compute_bayes_utility_vector(pr_fam[m_sc_disc_pa], ev_fam[m_sc_disc_pa], pr_ord[m_sc_disc_pa], ev_ord[m_sc_disc_pa], pr_defer[m_sc_disc_pa]) if np.any(m_sc_disc_pa) else np.zeros(1)
    u_for_pa = compute_bayes_utility_vector(pr_fam[m_sc_disc_pa], ev_fam[m_sc_disc_pa], pr_ord[m_sc_disc_pa], ev_ord[m_sc_disc_pa], np.zeros(int(m_sc_disc_pa.sum()), dtype=bool)) if np.any(m_sc_disc_pa) else np.zeros(1)
    pa_sel_vec = np.where(
        pr_defer[m_sc_disc_pa],
        pr_fam[m_sc_disc_pa] == ev_fam[m_sc_disc_pa],
        (pr_fam[m_sc_disc_pa] == ev_fam[m_sc_disc_pa]) & (pr_ord[m_sc_disc_pa] == ev_ord[m_sc_disc_pa]),
    ).astype(np.float64) if np.any(m_sc_disc_pa) else np.zeros(1)
    pa_for_vec = ((pr_fam[m_sc_disc_pa] == ev_fam[m_sc_disc_pa]) & (pr_ord[m_sc_disc_pa] == ev_ord[m_sc_disc_pa])).astype(np.float64) if np.any(m_sc_disc_pa) else np.zeros(1)

    ece_all, ece_pa = None, None
    if order_conf is not None and len(order_conf) == len(ev_fam):
        fine_corr = ((pr_fam == ev_fam) & (pr_ord == ev_ord)).astype(np.float64)
        ece_all = compute_ece_15bin(order_conf[m_sc_disc_all], fine_corr[m_sc_disc_all])
        if np.any(m_sc_disc_pa):
            ece_pa = compute_ece_15bin(order_conf[m_sc_disc_pa], fine_corr[m_sc_disc_pa])

    # 8-tier trajectory
    tier_rows = []
    for t_name in TIER_ORDER:
        mt = (gain_tier == t_name)
        mt_sc_d = mt & m_sc_disc_all
        mt_uns = mt & (ev_held == 1)
        if not np.any(mt):
            continue
        ut_pol = compute_bayes_utility_vector(pr_fam[mt_sc_d], ev_fam[mt_sc_d], pr_ord[mt_sc_d], ev_ord[mt_sc_d], pr_defer[mt_sc_d]) if np.any(mt_sc_d) else np.zeros(1)
        ut_for = compute_bayes_utility_vector(pr_fam[mt_sc_d], ev_fam[mt_sc_d], pr_ord[mt_sc_d], ev_ord[mt_sc_d], np.zeros(int(mt_sc_d.sum()), dtype=bool)) if np.any(mt_sc_d) else np.zeros(1)
        sel_t = np.where(
            pr_defer[mt_sc_d],
            pr_fam[mt_sc_d] == ev_fam[mt_sc_d],
            (pr_fam[mt_sc_d] == ev_fam[mt_sc_d]) & (pr_ord[mt_sc_d] == ev_ord[mt_sc_d]),
        ).astype(np.float64) if np.any(mt_sc_d) else np.zeros(1)
        for_t = ((pr_fam[mt_sc_d] == ev_fam[mt_sc_d]) & (pr_ord[mt_sc_d] == ev_ord[mt_sc_d])).astype(np.float64) if np.any(mt_sc_d) else np.zeros(1)
        tier_rows.append({
            "gain_tier": t_name,
            "is_pa_compression": int(t_name == "tier7_pa_comp85"),
            "n_total": int(mt.sum()),
            "measured_snr_broad_med_db": round(float(np.median(ev_snr[mt])), 2),
            "family_acc_all_pct": safe_acc(pr_fam, ev_fam, mt),
            "family_acc_sc_pct": safe_acc(pr_fam, ev_fam, mt & (ev_sch == 0)),
            "unseen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, mt_uns),
            "forced_fine_order_acc_pct": round(100.0 * float(np.mean(for_t)), 2),
            "selective_hier_acc_pct": round(100.0 * float(np.mean(sel_t)), 2),
            "abstention_rate_pct": round(100.0 * float(np.mean(pr_defer[mt_sc_d])), 2) if np.any(mt_sc_d) else 0.0,
            "bayes_utility_policy": round(float(np.mean(ut_pol)), 4),
            "bayes_utility_forced": round(float(np.mean(ut_for)), 4),
        })

    # Constellation-order stratified curve (including seen + unseen discrete orders!)
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    ord_rows = []
    for o_v in (2, 4, 8, 16, 32, 64, 128, 256):
        o_id = ord_map[o_v]
        mo = (ev_sch == 0) & (ev_ord == o_id)
        if not np.any(mo):
            continue
        mo_low = mo & is_lin & (ev_snr < 6.0)
        mo_hi = mo & is_lin & (ev_snr >= 18.0)
        mo_pa = mo & is_pa
        uo = compute_bayes_utility_vector(pr_fam[mo], ev_fam[mo], pr_ord[mo], ev_ord[mo], pr_defer[mo])
        ord_rows.append({
            "order_M": o_v,
            "n_samples": int(mo.sum()),
            "abstention_low_snr_pct": round(100.0 * float(np.mean(pr_defer[mo_low])), 2) if np.any(mo_low) else 0.0,
            "abstention_high_snr_linear_pct": round(100.0 * float(np.mean(pr_defer[mo_hi])), 2) if np.any(mo_hi) else 0.0,
            "abstention_pa_comp85_pct": round(100.0 * float(np.mean(pr_defer[mo_pa])), 2) if np.any(mo_pa) else 0.0,
            "family_acc_pct": safe_acc(pr_fam, ev_fam, mo & m_lin_snr4),
            "bayes_utility_policy": round(float(np.mean(uo)), 4),
        })

    metrics = {
        "H1_linear_snr4_scheme_acc_pct": safe_acc(pr_sch, ev_sch, m_lin_snr4),
        "H1_linear_snr4_family_acc_pct": safe_acc(pr_fam, ev_fam, m_lin_snr4),
        "H1_linear_snr4_family_ci95": bootstrap_mean_ci((pr_fam[m_lin_snr4] == ev_fam[m_lin_snr4]).astype(float), scale=100.0, digits=2),
        "H1_linear_snr4_sc_family_acc_pct": safe_acc(pr_fam, ev_fam, m_sc_lin_snr4),
        "H1_linear_snr4_sc_family_ci95": bootstrap_mean_ci((pr_fam[m_sc_lin_snr4] == ev_fam[m_sc_lin_snr4]).astype(float), scale=100.0, digits=2),
        "H1_linear_snr4_seen_order_acc_pct": safe_acc(pr_ord, ev_ord, m_seen_lin_snr4),
        "H1_all_tiers_family_acc_pct": safe_acc(pr_fam, ev_fam),
        "H1_unseen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, m_unseen_lin),
        "H1_unseen_order_family_ci95": bootstrap_mean_ci((pr_fam[m_unseen_lin] == ev_fam[m_unseen_lin]).astype(float), scale=100.0, digits=2),
        "H1_tree_consistency_pct": round(100.0 * float(np.mean(tree_ok)), 2),
        "H1_mismatch_iq_family_acc_pct": safe_acc(pr_fam_mm, ev_fam) if pr_fam_mm is not None else None,
        "H1_pa_comp85_family_acc_pct": safe_acc(pr_fam, ev_fam, is_pa),
        "H1_pa_comp85_sc_family_acc_pct": safe_acc(pr_fam, ev_fam, is_pa & (ev_sch == 0)),
        "H1_pa_comp85_forced_order_acc_pct": round(100.0 * float(np.mean(pa_for_vec)), 2),
        "H1_pa_comp85_selective_acc_pct": round(100.0 * float(np.mean(pa_sel_vec)), 2),
        "H1_pa_comp85_abstention_pct": round(100.0 * float(np.mean(pr_defer[m_sc_disc_pa])), 2) if np.any(m_sc_disc_pa) else 0.0,
        "H1_pa_comp85_bayes_utility": round(float(np.mean(u_pol_pa)), 4),
        "H1_pa_comp85_forced_bayes_utility": round(float(np.mean(u_for_pa)), 4),
        "H3_forced_fine_order_acc_pct": round(100.0 * float(np.mean(forced_ok_vec)), 2),
        "H3_selective_hier_acc_pct": round(100.0 * float(np.mean(sel_ok_vec)), 2),
        "H3_selective_hier_ci95": bootstrap_mean_ci(sel_ok_vec, scale=100.0, digits=2),
        "H3_selective_gain_pp": round(100.0 * float(np.mean(sel_ok_vec) - np.mean(forced_ok_vec)), 2),
        "H3_bayes_utility": round(float(np.mean(u_pol_all)), 4),
        "H3_bayes_utility_ci95": bootstrap_mean_ci(u_pol_all, scale=1.0, digits=4),
        "H3_forced_bayes_utility": round(float(np.mean(u_for_all)), 4),
        "H3_low_snr_abstention_pct": round(100.0 * float(np.mean(pr_defer[m_sc_disc_low])), 2) if np.any(m_sc_disc_low) else 0.0,
        "H3_high_snr_linear_abstention_pct": round(100.0 * float(np.mean(pr_defer[m_sc_disc_high])), 2) if np.any(m_sc_disc_high) else 0.0,
        "H3_ece_all_pct": ece_all,
        "H3_ece_pa_comp85_pct": ece_pa,
    }
    return metrics, {"tier_curve": tier_rows, "order_curve": ord_rows}


def evaluate_b210_h4(
    pr5: np.ndarray,
    y5: np.ndarray,
    subkind: Optional[np.ndarray] = None,
    coll_scores: Optional[np.ndarray] = None,
) -> Tuple[Dict, Dict]:
    acc5 = safe_acc(pr5, y5)
    mf1 = round(100.0 * macro_f1_score(y5, pr5, 5), 2)
    mf1_ci = bootstrap_func_ci(y5, pr5, lambda yt, yp: 100.0 * macro_f1_score(yt, yp, 5), n_boot=1500, digits=2)

    coll_sub = np.isin(y5, [0, 2, 3])
    y_bin = (y5[coll_sub] == 3).astype(np.int64)
    s_bin = coll_scores[coll_sub] if (coll_scores is not None and len(coll_scores) == len(y5)) else (pr5[coll_sub] == 3).astype(np.float64)
    auc, eer, fpr_l, tpr_l = binary_roc_curve_auc_eer(y_bin, s_bin)
    auc_ci = bootstrap_func_ci(y_bin, s_bin, lambda yt, sp: binary_roc_curve_auc_eer(yt, sp)[0], n_boot=1500, digits=4)

    cm = np.zeros((5, 5), dtype=np.int64)
    for yt_i, yp_i in zip(y5, pr5):
        if 0 <= int(yp_i) < 5:
            cm[int(yt_i), int(yp_i)] += 1

    wild_clean_acc = None
    b210_clean_acc = None
    if subkind is not None and len(subkind) == len(y5):
        m_wc = (subkind == "wild_commercial_wifi_clean")
        m_bc = (subkind == "b210_calibrated_clean")
        if np.any(m_wc):
            wild_clean_acc = safe_acc(pr5, y5, m_wc)
        if np.any(m_bc):
            b210_clean_acc = safe_acc(pr5, y5, m_bc)

    metrics = {
        "H4_5way_acc_pct": acc5,
        "H4_5way_macro_f1_pct": mf1,
        "H4_5way_macro_f1_ci95": mf1_ci,
        "H4_wild_wifi_collision_recall_pct": safe_acc(pr5, y5, y5 == 3),
        "H4_passive_thermal_noise_recall_pct": safe_acc(pr5, y5, y5 == 4),
        "H4_wild_commercial_wifi_clean_acc_pct": wild_clean_acc,
        "H4_b210_calibrated_clean_acc_pct": b210_clean_acc,
        "H4_clock_identifiability_acc_pct": safe_acc(pr5, y5, np.isin(y5, [0, 2])),
        "H4_collision_auroc": round(auc, 4),
        "H4_collision_auroc_ci95": auc_ci,
        "H4_collision_eer_pct": round(eer, 2),
    }
    curves = {
        "H4_confusion_5x5": cm.tolist(),
        "H4_collision_roc": {"fpr": fpr_l, "tpr": tpr_l, "auroc": round(auc, 4), "eer_pct": round(eer, 2)},
    }
    return metrics, curves
