"""Shared locked validation protocol, physical metrics, and DSP bridge utilities
for external SOTA baseline evaluation on RadioThink locked val_panels.
"""
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
try:
    from scipy import signal as _scipy_signal
except ImportError:
    _scipy_signal = None

VP_DIR = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z/val_panels")
MERLIN_BASE = Path("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base")
MERLIN_AMC_DELIVERY = Path("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/checkpoints/delivery")
AMC_PYTHON_FILE = Path("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/amc.py")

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


def safe_acc(pred: np.ndarray, true: np.ndarray, mask: np.ndarray = None) -> float:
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


def sample_pairs(embs: np.ndarray, labels: np.ndarray, n_per_side: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_c: Dict[int, np.ndarray] = {}
    for c in np.unique(labels):
        by_c[int(c)] = np.flatnonzero(labels == c)
    cls_list = [c for c, ix in by_c.items() if len(ix) >= 2]
    pos, neg = [], []
    for c in cls_list:
        ix = by_c[c]
        k_take = max(1, n_per_side // len(cls_list))
        a = rng.choice(ix, size=k_take * 3, replace=True)
        b = rng.choice(ix, size=k_take * 3, replace=True)
        m = a != b
        a, b = a[m][:k_take], b[m][:k_take]
        pos.append(np.sum(embs[a] * embs[b], axis=1))
    for _ in range(n_per_side):
        c1, c2 = rng.choice(cls_list, size=2, replace=False)
        i1 = int(rng.choice(by_c[int(c1)]))
        i2 = int(rng.choice(by_c[int(c2)]))
        neg.append(float(np.dot(embs[i1], embs[i2])))
    pos_a = np.concatenate(pos)
    neg_a = np.asarray(neg, dtype=np.float64)
    return np.r_[np.ones(len(pos_a), dtype=np.int64), np.zeros(len(neg_a), dtype=np.int64)], np.r_[pos_a, neg_a]


def eval_a1_open_set(
    emb_a1: np.ndarray, a1_sess: np.ndarray, emb_seen: np.ndarray, seen_labels: np.ndarray
) -> Tuple[float, float, float, float]:
    rng_b = np.random.default_rng(20261266)
    pos_a1, neg_a1, neg_twin = [], [], []
    s_uniq = np.unique(a1_sess)
    for _ in range(8000):
        if len(s_uniq) >= 2:
            sa, sb = rng_b.choice(s_uniq, size=2, replace=False)
            ia = int(rng_b.choice(np.flatnonzero(a1_sess == sa)))
            ib = int(rng_b.choice(np.flatnonzero(a1_sess == sb)))
        else:
            ia, ib = rng_b.choice(len(emb_a1), size=2, replace=False)
        pos_a1.append(float(np.dot(emb_a1[ia], emb_a1[ib])))
        neg_a1.append(float(np.dot(emb_a1[ia], emb_seen[int(rng_b.integers(0, len(emb_seen)))])))
    a2_ix = np.flatnonzero(seen_labels == 0)
    for _ in range(4000):
        ia = int(rng_b.integers(0, len(emb_a1)))
        ja2 = int(rng_b.choice(a2_ix))
        neg_twin.append(float(np.dot(emb_a1[ia], emb_seen[ja2])))
    y_fl = np.r_[np.ones(len(pos_a1), np.int64), np.zeros(len(neg_a1), np.int64)]
    sc_fl = np.r_[np.asarray(pos_a1), np.asarray(neg_a1)]
    u_auc, u_eer = binary_roc_auc_and_eer(y_fl, sc_fl)
    tw_auc, tw_eer = binary_roc_auc_and_eer(
        np.r_[np.ones(4000, np.int64), np.zeros(len(neg_twin), np.int64)],
        np.r_[np.asarray(pos_a1[:4000]), np.asarray(neg_twin)],
    )
    return u_auc, u_eer, tw_auc, tw_eer


def evaluate_task1_arrays(
    pr_sch: np.ndarray,
    pr_fam: np.ndarray,
    pr_ord: np.ndarray,
    pr_defer: np.ndarray,
    pr_fam_mm: np.ndarray,
    ev_sch: np.ndarray,
    ev_fam: np.ndarray,
    ev_ord: np.ndarray,
    ev_snr: np.ndarray,
    ev_held: np.ndarray,
) -> Tuple[Dict, Dict]:
    m_hi = ev_snr >= 4.0
    m_seen_hi = (ev_held == 0) & m_hi
    m_unseen = (ev_held == 1) & (ev_snr >= 0.0)
    m_seen_sc = (ev_held == 0) & (ev_sch == 0) & (ev_snr >= 0.0)
    m_sc_all = (ev_held == 0) & (ev_sch == 0)
    m_sc_disc = (ev_held == 0) & (ev_sch == 0) & (ev_ord >= 1)
    m_sc_low = m_sc_disc & (ev_snr <= 4.0)
    m_sc_mid = m_sc_disc & (ev_snr > 4.0) & (ev_snr <= 10.0)
    m_sc_high_snr = m_sc_disc & (ev_snr >= 18.0)

    tree_ok = np.array(
        [
            (pr_fam[i] >= 0 and pr_sch[i] >= 0 and FAM_TO_VALID_SCHEME.get(int(pr_fam[i]), -1) == int(pr_sch[i]))
            for i in range(len(ev_fam))
        ],
        dtype=bool,
    )

    forced_fine_acc = (
        100.0 * float(np.mean((pr_fam[m_sc_all] == ev_fam[m_sc_all]) & (pr_ord[m_sc_all] == ev_ord[m_sc_all])))
        if np.any(m_sc_all)
        else 0.0
    )
    sel_hier_acc = (
        100.0
        * float(
            np.mean(
                np.where(
                    pr_defer[m_sc_all],
                    pr_fam[m_sc_all] == ev_fam[m_sc_all],
                    (pr_fam[m_sc_all] == ev_fam[m_sc_all]) & (pr_ord[m_sc_all] == ev_ord[m_sc_all]),
                )
            )
        )
        if np.any(m_sc_all)
        else 0.0
    )

    if np.any(m_sc_disc):
        u_policy = compute_bayes_utility_vector(pr_fam[m_sc_disc], ev_fam[m_sc_disc], pr_ord[m_sc_disc], ev_ord[m_sc_disc], pr_defer[m_sc_disc])
        u_forced = compute_bayes_utility_vector(pr_fam[m_sc_disc], ev_fam[m_sc_disc], pr_ord[m_sc_disc], ev_ord[m_sc_disc], np.zeros(int(m_sc_disc.sum()), dtype=bool))
        bayes_u_mean = round(float(np.mean(u_policy)), 4)
        bayes_u_forced = round(float(np.mean(u_forced)), 4)
    else:
        bayes_u_mean, bayes_u_forced = 0.0, 0.0

    snr_rows = []
    for s_lo in range(0, 31, 2):
        m_b = m_sc_disc & (ev_snr >= s_lo - 0.5) & (ev_snr < s_lo + 1.5)
        if int(np.sum(m_b)) >= 10:
            ub = compute_bayes_utility_vector(pr_fam[m_b], ev_fam[m_b], pr_ord[m_b], ev_ord[m_b], pr_defer[m_b])
            uf = compute_bayes_utility_vector(pr_fam[m_b], ev_fam[m_b], pr_ord[m_b], ev_ord[m_b], np.zeros(int(m_b.sum()), dtype=bool))
            snr_rows.append(
                {
                    "snr_db": s_lo,
                    "n_samples": int(m_b.sum()),
                    "family_acc_pct": round(100.0 * float(np.mean(pr_fam[m_b] == ev_fam[m_b])), 2),
                    "forced_fine_acc_pct": round(100.0 * float(np.mean((pr_fam[m_b] == ev_fam[m_b]) & (pr_ord[m_b] == ev_ord[m_b]))), 2),
                    "selective_hier_acc_pct": round(
                        100.0 * float(np.mean(np.where(pr_defer[m_b], pr_fam[m_b] == ev_fam[m_b], (pr_fam[m_b] == ev_fam[m_b]) & (pr_ord[m_b] == ev_ord[m_b])))), 2
                    ),
                    "abstention_rate_pct": round(100.0 * float(np.mean(pr_defer[m_b])), 2),
                    "bayes_utility_policy": round(float(np.mean(ub)), 4),
                    "bayes_utility_forced": round(float(np.mean(uf)), 4),
                }
            )

    metrics = {
        "T1_scheme_acc_all_pct": safe_acc(pr_sch, ev_sch),
        "T1_scheme_acc_snr4_pct": safe_acc(pr_sch, ev_sch, m_hi),
        "T1_family_acc_all_pct": safe_acc(pr_fam, ev_fam),
        "T1_family_acc_snr4_pct": safe_acc(pr_fam, ev_fam, m_hi),
        "T1_order_acc_snr4_pct": safe_acc(pr_ord, ev_ord, m_seen_hi),
        "T1_tree_consistency_pct": round(100.0 * float(np.mean(tree_ok)), 2),
        "T1_mismatch_iq_family_acc_pct": safe_acc(pr_fam_mm, ev_fam),
        "T1_unseen_order_scheme_acc_pct": safe_acc(pr_sch, ev_sch, m_unseen),
        "T1_unseen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, m_unseen),
        "T1_seen_order_family_acc_pct": safe_acc(pr_fam, ev_fam, m_seen_sc),
        "T1_deferral_trigger_rate_sc_pct": round(100.0 * float(np.mean(pr_defer[m_sc_all])), 2) if np.any(m_sc_all) else 0.0,
        "T1_deferral_trigger_rate_low_snr_pct": round(100.0 * float(np.mean(pr_defer[m_sc_low])), 2) if np.any(m_sc_low) else 0.0,
        "T1_deferral_trigger_rate_high_snr_pct": round(100.0 * float(np.mean(pr_defer[m_sc_high_snr])), 2) if np.any(m_sc_high_snr) else 0.0,
        "T5_forced_fine_order_acc_pct": round(forced_fine_acc, 2),
        "T5_selective_hierarchy_acc_pct": round(sel_hier_acc, 2),
        "T5_selective_gain_pp": round(sel_hier_acc - forced_fine_acc, 2),
        "T5_bayes_information_utility": bayes_u_mean,
        "T5_bayes_utility_forced_baseline": bayes_u_forced,
    }
    return metrics, {"snr_curve": snr_rows}
