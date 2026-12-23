"""Shared pure-deterministic wideband SDR DSP engine (Stages 1-5) parameterized for DroneRFb-DIR (80 MS/s), NIST (30 MS/s), and POWDER PCP (33.333 MS/s).

Guarantees:
- Zero deep learning models, zero label leakage, zero masked-prediction metrics.
- Unbiased exponential 5th-percentile thermal noise floor calibration + CW spur despiking.
- Dual-branch wideband (OFDM/DSSS/Cellular) & narrowband (FHSS/Bluetooth) 2D decoupled detection.
- Separate extraction of clean single-signal bursts, real coexistence collisions (Task 5), and verified burst-free quiet noise windows.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage, signal


@dataclass(frozen=True)
class WidebandDSPConfig:
    dataset_id: str
    fs_raw_hz: float
    passband_half_hz: float
    interior_quiet_half_hz: float
    n_fft: int
    hop: int
    wide_label: str                  # e.g. 'VTS' or 'WLAN_WIDE'
    narrow_label: str                # e.g. 'FCS' or 'BT_NARROW'
    wide_bw_min_hz: float
    wide_bw_max_hz: float
    wide_min_dur_ms: float
    narrow_bw_min_hz: float
    narrow_bw_max_hz: float
    narrow_min_dur_ms: float
    narrow_max_dur_ms: float
    m_cands_narrow: Tuple[int, ...]
    m_cands_wide: Tuple[int, ...]
    narrow_fpass_scale: float        # 1.15 standard, 1.50 for Task-2 RFF shoulder preservation (DroneRFb)
    transient_guard_us: float        # 4.0 us standard, 8.0 us for Task-2 RFF PA transient preservation (DroneRFb)
    min_env_occupancy: float         # 0.86 - 0.90 depending on transient_guard_us
    filter_ble_beacons: bool         # True for drone datasets @ 2.44 GHz; False for NIST where BT is target!
    morph_close_shape: Tuple[int, int] = (5, 9)


@dataclass
class Box2D:
    branch: str
    status: str
    k_L: int
    k_H: int
    m_1: int
    m_2: int
    f_L_hz: float
    f_H_hz: float
    t_start_ms: float
    t_end_ms: float
    inband_snr_db: float = 0.0


@dataclass
class CleanBurstOut:
    burst_type: str
    raw_start: int
    raw_end: int
    fc_offset_hz: float
    fc_norm: float
    bw_10db_hz: float
    bw_norm: float
    est_sym_rate_norm: float
    duration_ms: float
    inband_snr_db: float
    decimation_M: int
    fs_eff_hz: float
    osr_eff: float
    clean_num_samples: int
    pre_norm_rms: float
    dc_power_ratio: float
    envelope_occupancy: float
    transient_guard_us: float
    amp_kurtosis: float
    sweep_or_chirp_score: float
    ofdm_cp_corr_peak: float
    ofdm_cp_lag_us: float
    ofdm_cp_zscore: float
    nyquist_edge_rel_db: float
    iq_norm: np.ndarray


@dataclass
class BlockDSPOutput:
    is_empty_block: bool
    active_pixel_ratio_8db: float
    noise_floor_quiet_db: float
    freqs_pass_hz: np.ndarray
    n0_pass: np.ndarray
    clean_bursts: List[CleanBurstOut] = field(default_factory=list)
    collision_events: List[Dict] = field(default_factory=list)
    quiet_noise_windows: List[Dict] = field(default_factory=list)
    boxes_2d: List[Box2D] = field(default_factory=list)
    rejection_counts: Dict[str, int] = field(default_factory=dict)


def bool_runs_1d(mask: np.ndarray) -> List[Tuple[int, int]]:
    if mask.size == 0:
        return []
    padded = np.empty(mask.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0
    padded[1:-1] = mask.astype(np.int8)
    diff = np.diff(padded)
    starts = np.flatnonzero(diff == 1)
    stops = np.flatnonzero(diff == -1) - 1
    return list(zip(starts.tolist(), stops.tolist()))


def close_1d_gaps(runs: List[Tuple[int, int]], max_gap: int) -> List[Tuple[int, int]]:
    if not runs:
        return []
    merged = [runs[0]]
    for a, b in runs[1:]:
        pa, pb = merged[-1]
        if a - pb - 1 <= max_gap:
            merged[-1] = (pa, b)
        else:
            merged.append((a, b))
    return merged


def welch_psd(sig: np.ndarray, fs_hz: float, nperseg: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    n = len(sig)
    n_seg = min(nperseg, n)
    hop = max(1, n_seg // 2)
    win = signal.get_window("hann", n_seg, fftbins=True).astype(np.float64)
    w_en = float(np.sum(win ** 2))
    n_fr = max(1, (n - n_seg) // hop + 1)
    acc = np.zeros(n_seg, dtype=np.float64)
    for i in range(n_fr):
        s0 = i * hop
        seg = sig[s0 : s0 + n_seg].astype(np.complex128)
        X = np.fft.fft(seg * win, n=n_seg)
        acc += X.real ** 2 + X.imag ** 2
    p_avg = np.fft.fftshift(acc / (n_fr * w_en))
    freqs = np.fft.fftshift(np.fft.fftfreq(n_seg, d=1.0 / fs_hz))
    return freqs, np.maximum(p_avg, 1e-25)


def estimate_blind_baud_rate_norm(z_norm: np.ndarray, bw_norm: float) -> float:
    """Estimate normalized symbol/baud rate via squared-envelope cyclostationary spectral peak in [0.15*bw_norm, 1.35*bw_norm]."""
    n = min(len(z_norm), 32768)
    if n < 256:
        return 0.0
    env2 = (z_norm[:n].real.astype(np.float64) ** 2 + z_norm[:n].imag.astype(np.float64) ** 2)
    env2 = env2 - np.mean(env2)
    win = signal.get_window("hann", n, fftbins=True)
    spec = np.abs(np.fft.rfft(env2 * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)
    f_lo = max(0.015, 0.20 * bw_norm)
    f_hi = min(0.49, max(f_lo + 0.02, 1.25 * bw_norm))
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    if np.sum(mask) < 5:
        return 0.0
    sub = spec[mask]
    med = float(np.median(sub)) + 1e-30
    pk_i = int(np.argmax(sub))
    if float(sub[pk_i]) >= 6.0 * med:
        return float(freqs[mask][pk_i])
    return 0.0


def compute_modulation_probes_generic(
    z_norm: np.ndarray, fs_eff: float, bw_hz: float
) -> Tuple[float, float, float, float]:
    """Compute modulo-inband Zadoff-Chu/chirp edge sweep score and OFDM CP autocorrelation peak/lag/zscore."""
    n = len(z_norm)
    dur_s = n / fs_eff

    def edge_sweep_score(seg: np.ndarray) -> float:
        nw = max(16, min(len(seg) // 6, int(round(3.2e-6 * fs_eff))))
        if nw < 16 or len(seg) < nw * 5:
            return 0.0
        hop_w = max(4, nw // 2)
        nfft_w = max(64, 1 << int(math.ceil(math.log2(nw * 2))))
        win_w = signal.get_window("hann", nw, fftbins=True)
        f_ax = np.fft.fftshift(np.fft.fftfreq(nfft_w, d=1.0 / fs_eff))
        inb = np.abs(f_ax) <= max(0.55 * bw_hz, 2.5 * (fs_eff / nw))
        if np.sum(inb) < 8:
            inb = np.ones(nfft_w, dtype=bool)
        specs = []
        for s0 in range(0, len(seg) - nw + 1, hop_w):
            mag = np.abs(np.fft.fftshift(np.fft.fft(seg[s0 : s0 + nw] * win_w, n=nfft_w)))[inb]
            sp = mag - np.mean(mag)
            nrm = float(np.linalg.norm(sp))
            specs.append(sp / nrm if nrm > 1e-12 else np.zeros_like(sp))
        if len(specs) < 4:
            return 0.0
        m_bins = len(specs[0])
        min_sh = max(1, m_bins // 16)
        max_sh = max(min_sh + 1, m_bins // 2 - 1)
        n_pairs = len(specs) - 1
        pair_c = np.zeros(n_pairs, dtype=np.float64)
        pair_sgn = np.zeros(n_pairs, dtype=np.int8)
        for idx_p, (a, b) in enumerate(zip(specs[:-1], specs[1:])):
            cc_circ = np.fft.ifft(np.fft.fft(b) * np.conj(np.fft.fft(a))).real
            c0 = float(cc_circ[0])
            pos_sl = cc_circ[min_sh : max_sh + 1]
            neg_sl = cc_circ[m_bins - max_sh : m_bins - min_sh + 1]
            c_pos = float(np.max(pos_sl)) if pos_sl.size else -1.0
            c_neg = float(np.max(neg_sl)) if neg_sl.size else -1.0
            if c_pos >= c_neg and c_pos > (c0 + 0.025):
                pair_c[idx_p] = c_pos
                pair_sgn[idx_p] = 1
            elif c_neg > c_pos and c_neg > (c0 + 0.025):
                pair_c[idx_p] = c_neg
                pair_sgn[idx_p] = -1
        best_sc = 0.0
        for i0 in range(0, n_pairs - 2):
            sl_s = pair_sgn[i0 : i0 + 3]
            if np.all(sl_s == 1) or np.all(sl_s == -1):
                best_sc = max(best_sc, float(np.mean(pair_c[i0 : i0 + 3])))
        return float(np.clip(best_sc, 0.0, 1.0))

    head_len = min(n // 2, max(96, int(round(min(115.0e-6, 0.35 * dur_s) * fs_eff))))
    sw_score = max(edge_sweep_score(z_norm[:head_len]), edge_sweep_score(z_norm[n - head_len :]))

    min_lag_s = max(1.5e-6, 3.5 / max(bw_hz, 2.0e5))
    max_lag_s = min(80.0e-6, 0.45 * dur_s)
    lag_lo = max(2, int(math.ceil(min_lag_s * fs_eff)))
    lag_hi = min(n - 16, int(math.floor(max_lag_s * fs_eff)))
    cp_pk, cp_lag_us, cp_z = 0.0, 0.0, 0.0
    if lag_hi > lag_lo + 4:
        max_len = min(n, 262144)
        s_mid = (n - max_len) // 2
        z_sub = z_norm[s_mid : s_mid + max_len].astype(np.complex64)
        n_fft_a = 1 << int(math.ceil(math.log2(2 * max_len)))
        fz = np.fft.fft(z_sub, n=n_fft_a)
        acf = np.fft.ifft(fz * np.conj(fz))[: lag_hi + 2]
        r_mag = (np.abs(acf) / max(float(np.abs(acf[0])), 1e-20)).astype(np.float64)
        seg_r = r_mag[lag_lo : lag_hi + 1]
        bg_med = float(np.median(seg_r))
        bg_mad = float(np.median(np.abs(seg_r - bg_med))) * 1.4826 + 1e-6
        pks, _ = signal.find_peaks(seg_r, distance=max(2, int(round(0.4e-6 * fs_eff))))
        idx_rel = int(pks[int(np.argmax(seg_r[pks]))]) if pks.size else int(np.argmax(seg_r))
        cp_pk = float(seg_r[idx_rel])
        cp_z = (cp_pk - bg_med) / bg_mad
        cp_lag_us = (lag_lo + idx_rel) / fs_eff * 1e6

    return sw_score, cp_pk, cp_lag_us, cp_z


def extract_wideband_block_blind(
    x: np.ndarray,
    cfg: WidebandDSPConfig,
    rf_center_mhz: float,
    extract_quiet_noise: bool = False,
    quiet_win_samples: int = 32768,
    max_quiet_wins: int = 1,
    sample_collision_iq: bool = False,
) -> BlockDSPOutput:
    """Execute complete blind Stages 2-5 on a DC-removed complex64 continuous block x."""
    n_total = len(x)
    delta_f = cfg.fs_raw_hz / cfg.n_fft
    delta_t_ms = (cfg.hop / cfg.fs_raw_hz) * 1e3
    n_frames = (n_total - cfg.n_fft) // cfg.hop + 1

    win = signal.get_window("hamming", cfg.n_fft, fftbins=True).astype(np.float32)
    win_energy = float(np.sum(win.astype(np.float64) ** 2))
    freqs_full = np.fft.fftshift(np.fft.fftfreq(cfg.n_fft, d=1.0 / cfg.fs_raw_hz))
    pass_mask = np.abs(freqs_full) <= cfg.passband_half_hz + 1e-3
    k0 = int(np.flatnonzero(pass_mask)[0])
    k1 = int(np.flatnonzero(pass_mask)[-1]) + 1
    freqs_pass = freqs_full[k0:k1]
    n_pass = k1 - k0

    P_pass = np.empty((n_pass, n_frames), dtype=np.float32)
    strides = (x.strides[0] * cfg.hop, x.strides[0])
    all_frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, cfg.n_fft), strides=strides)
    inv_w = np.float32(1.0 / win_energy)
    for m0 in range(0, n_frames, 1024):
        m1 = min(n_frames, m0 + 1024)
        X_seg = np.fft.fftshift(np.fft.fft(all_frames[m0:m1] * win[None, :], n=cfg.n_fft, axis=1), axes=1)
        Xp = X_seg[:, k0:k1]
        P_pass[:, m0:m1] = ((Xp.real.astype(np.float32) ** 2 + Xp.imag.astype(np.float32) ** 2) * inv_w).T

    # Unbiased frequency-dependent thermal noise floor N0[k]
    q05 = np.percentile(P_pass, 5.0, axis=1).astype(np.float64) * (1.0 / (-math.log(0.95)))
    n_med19 = ndimage.median_filter(q05, size=19, mode="nearest")
    q_despiked = np.minimum(q05, n_med19 * 1.12)
    n_init = ndimage.median_filter(q_despiked, size=31, mode="nearest")

    int_mask = np.abs(freqs_pass) <= cfg.interior_quiet_half_hz
    n_int = n_init[int_mask]
    q25_cut = float(np.percentile(n_int, 25.0))
    n_quiet = max(float(np.median(n_int[n_int <= q25_cut])), 1e-20)

    anom = n_init > (2.5118864 * n_quiet)
    if np.any(anom) and not np.all(anom):
        idx_all = np.arange(n_pass, dtype=np.float64)
        n0_pass = np.interp(idx_all, idx_all[~anom], n_init[~anom]).astype(np.float32)
    else:
        n0_pass = n_init.astype(np.float32)
    n0_pass = np.maximum(n0_pass, np.float32(1e-20))

    s_db = 10.0 * np.log10(np.maximum(P_pass, 1e-20) / (n0_pass[:, None] + 1e-20))
    s_med = ndimage.median_filter(s_db, size=(3, 3), mode="nearest")

    # Optional burst-free quiet noise window extraction
    quiet_wins: List[Dict] = []
    if extract_quiet_noise:
        frame_p995 = np.percentile(s_med, 99.5, axis=0)
        fr_need = (quiet_win_samples - cfg.n_fft) // cfg.hop + 2
        q_runs = sorted(
            [r for r in bool_runs_1d(frame_p995 < 6.0) if (r[1] - r[0] + 1) >= fr_need + 4],
            key=lambda ab: ab[1] - ab[0],
            reverse=True,
        )
        for ra, rb in q_runs:
            if len(quiet_wins) >= max_quiet_wins:
                break
            m0 = ra + 2
            s0 = int(m0 * cfg.hop)
            s1 = s0 + quiet_win_samples
            if s1 <= n_total:
                seg = x[s0:s1]
                rms = math.sqrt(float(np.mean(seg.real.astype(np.float64) ** 2 + seg.imag.astype(np.float64) ** 2)))
                if rms > 1e-15 and math.isfinite(rms):
                    quiet_wins.append(
                        {
                            "local_start": s0,
                            "local_end": s1,
                            "clean_num_samples": quiet_win_samples,
                            "fs_eff_hz": float(cfg.fs_raw_hz),
                            "pre_norm_rms": float(rms),
                            "max_local_snr_db": round(float(np.max(frame_p995[m0 : min(len(frame_p995), m0 + fr_need)])), 3),
                            "iq_norm": (seg / np.float32(rms)).astype(np.complex64),
                        }
                    )

    active_ratio = float(np.mean(s_med >= 8.0))
    n_quiet_db = 10.0 * math.log10(n_quiet)
    if active_ratio < 0.00025:
        return BlockDSPOutput(
            is_empty_block=True,
            active_pixel_ratio_8db=active_ratio,
            noise_floor_quiet_db=n_quiet_db,
            freqs_pass_hz=freqs_pass,
            n0_pass=n0_pass,
            quiet_noise_windows=quiet_wins,
        )

    rej_counts: Dict[str, int] = {}
    def bump(r: str):
        rej_counts[r] = rej_counts.get(r, 0) + 1

    candidates: List[Box2D] = []
    all_boxes: List[Box2D] = []
    active_wide_masks: List[Tuple[int, int, int, int]] = []

    # ---------------- Branch A: Wideband bursts (OFDM / WLAN / VTS / Cellular) ----------------
    m_wide = s_med >= 6.5
    d_smooth = ndimage.uniform_filter1d(np.mean(m_wide, axis=1), size=9, mode="nearest")
    # Also include low-duty wideband Wi-Fi packets via P98 frequency profile >= 8.5 dB!
    p98_freq = ndimage.uniform_filter1d(np.percentile(s_med, 98.0, axis=1), size=9, mode="nearest")
    wide_freq_active = (d_smooth >= 0.03) | (p98_freq >= 9.0)
    freq_runs = close_1d_gaps(bool_runs_1d(wide_freq_active), max_gap=8)

    max_gap_frames = max(2, int(round(0.030 / delta_t_ms)))
    for k_L, k_H in freq_runs:
        b_cand = (k_H - k_L + 1) * delta_f
        if b_cand < cfg.wide_bw_min_hz:
            continue
        # If wider than wide_bw_max_hz (e.g. two adjacent Wi-Fi channels), still inspect active time bursts and let instantaneous profile localize sub-band
        p_band = np.sum(P_pass[k_L : k_H + 1, :], axis=0, dtype=np.float64)
        n_band = max(float(np.sum(n0_pass[k_L : k_H + 1], dtype=np.float64)), 1e-20)
        snr_band = 10.0 * np.log10(np.maximum(p_band - n_band, 1e-20) / n_band)
        t_runs = close_1d_gaps(bool_runs_1d(snr_band >= 7.5), max_gap=max_gap_frames)

        for m_1, m_2 in t_runs:
            dur_ms = (m_2 - m_1 + 1) * delta_t_ms
            if dur_ms < max(0.05, 0.7 * cfg.wide_min_dur_ms):
                continue
            prof_lin = np.mean(P_pass[k_L : k_H + 1, m_1 : m_2 + 1], axis=1, dtype=np.float64)
            prof_snr = 10.0 * np.log10(np.maximum(prof_lin, 1e-20) / (n0_pass[k_L : k_H + 1] + 1e-20))
            prof_sm = ndimage.uniform_filter1d(prof_snr, size=7, mode="nearest")
            pk_p = float(np.percentile(prof_sm, 92.0))
            inst_runs = close_1d_gaps(bool_runs_1d(prof_sm >= max(5.5, pk_p - 12.0)), max_gap=10)
            if not inst_runs:
                continue
            ik_a, ik_b = max(inst_runs, key=lambda ab: ab[1] - ab[0])
            inst_bw = (ik_b - ik_a + 1) * delta_f
            sim_fill = float(np.mean(prof_snr[ik_a : ik_b + 1] >= 5.0))
            if not (cfg.wide_bw_min_hz <= inst_bw <= cfg.wide_bw_max_hz) or sim_fill < 0.52:
                continue

            vk_L = k_L + ik_a
            vk_H = k_L + ik_b
            active_wide_masks.append((vk_L, vk_H, m_1, m_2))
            if dur_ms < cfg.wide_min_dur_ms:
                bump("wide_short_packet")
                continue

            p_ib = np.sum(P_pass[vk_L : vk_H + 1, m_1 : m_2 + 1], axis=0, dtype=np.float64)
            n_ib = max(float(np.sum(n0_pass[vk_L : vk_H + 1], dtype=np.float64)), 1e-20)
            mean_snr = 10.0 * math.log10(max(float(np.mean(p_ib)) - n_ib, 1e-20) / n_ib)
            fL, fH = float(freqs_pass[vk_L]), float(freqs_pass[vk_H])

            if m_1 < 2 or m_2 > n_frames - 3:
                bump("wide_boundary_truncated")
                all_boxes.append(Box2D(cfg.wide_label, "wide_boundary_truncated", vk_L, vk_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, mean_snr))
                continue
            if mean_snr < 10.0:
                bump("wide_low_snr")
                continue

            # In-band narrowband collision check
            w_bins = vk_H - vk_L + 1
            c_pad = max(1, int(0.15 * w_bins))
            core_lin = P_pass[vk_L + c_pad : max(vk_L + c_pad + 2, vk_H - c_pad + 1), m_1 : m_2 + 1]
            plat_db = 10.0 * math.log10(max(float(np.mean(core_lin, dtype=np.float64)), 1e-20))
            box_db = ndimage.median_filter(10.0 * np.log10(np.maximum(P_pass[vk_L : vk_H + 1, m_1 : m_2 + 1], 1e-20)), size=(3, 5), mode="nearest")
            hot = ndimage.binary_opening(box_db >= (plat_db + 8.0), structure=np.ones((3, 5), dtype=bool))
            min_hot_frames = max(6, int(round(0.12 / delta_t_ms)))
            coll_local = np.zeros(m_2 - m_1 + 1, dtype=bool)
            if np.any(hot):
                hlbl, _ = ndimage.label(hot, structure=np.ones((3, 3), dtype=np.int8))
                for sl in ndimage.find_objects(hlbl):
                    if sl is not None and (sl[0].stop - sl[0].start) * delta_f <= 5.5e6 and (sl[1].stop - sl[1].start) >= min_hot_frames:
                        coll_local[max(0, sl[1].start - 2) : min(m_2 - m_1 + 1, sl[1].stop + 2)] = True

            if not np.any(coll_local):
                bx = Box2D(cfg.wide_label, "candidate", vk_L, vk_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, mean_snr)
                candidates.append(bx)
                all_boxes.append(bx)
            else:
                bump("cochannel_collision")
                all_boxes.append(Box2D(cfg.wide_label, "cochannel_collision", vk_L, vk_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, mean_snr))

    # ---------------- Branch B: Narrowband bursts (FHSS FCS / Bluetooth) ----------------
    s_res = s_med.copy()
    wide_occ = np.zeros((n_pass, n_frames), dtype=bool)
    guard_bins_w = max(6, int(round(0.45e6 / delta_f)))
    for vk_L, vk_H, vm_1, vm_2 in active_wide_masks:
        kl0, kh1 = max(0, vk_L - guard_bins_w), min(n_pass, vk_H + guard_bins_w + 1)
        ml0, mh1 = max(0, vm_1 - 2), min(n_frames, vm_2 + 3)
        s_res[kl0:kh1, ml0:mh1] = 0.0
        wide_occ[kl0:kh1, ml0:mh1] = True

    m_nar_raw = s_res >= 8.5
    bin_duty = np.mean(m_nar_raw, axis=1)
    for ck0, ck1 in bool_runs_1d(bin_duty >= 0.80):
        if (ck1 - ck0 + 1) <= 2:
            m_nar_raw[ck0 : ck1 + 1, :] = False
            bump("cw_spur")

    m_nar = ndimage.binary_closing(m_nar_raw, structure=np.ones(cfg.morph_close_shape, dtype=bool))
    m_nar = ndimage.binary_opening(m_nar, structure=np.ones((2, 2), dtype=bool))
    lbl_n, n_comp = ndimage.label(m_nar, structure=np.ones((3, 3), dtype=np.int8))

    edge_guard_bins = max(3, int(round(0.3e6 / delta_f)))
    for sl in ndimage.find_objects(lbl_n) if n_comp > 0 else []:
        if sl is None:
            continue
        k_L, k_H = sl[0].start, sl[0].stop - 1
        m_1, m_2 = sl[1].start, sl[1].stop - 1
        dur_ms = (m_2 - m_1 + 1) * delta_t_ms
        bw_raw = (k_H - k_L + 1) * delta_f

        prof_f = np.mean(P_pass[k_L : k_H + 1, m_1 : m_2 + 1], axis=1, dtype=np.float64)
        prof_snr = ndimage.uniform_filter1d(10.0 * np.log10(np.maximum(prof_f, 1e-20) / (n0_pass[k_L : k_H + 1] + 1e-20)), size=3, mode="nearest")
        pk_f = float(np.max(prof_snr))
        if bw_raw > (0.85 * cfg.narrow_bw_max_hz) and pk_f > 24.0:
            c_runs = close_1d_gaps(bool_runs_1d(prof_snr >= max(8.5, pk_f - 12.0)), max_gap=4)
            if c_runs:
                ca, cb = max(c_runs, key=lambda ab: float(np.sum(prof_f[ab[0] : ab[1] + 1])))
                k_L, k_H = k_L + ca, k_L + cb

        bw_box = (k_H - k_L + 1) * delta_f
        fL, fH = float(freqs_pass[k_L]), float(freqs_pass[k_H])
        p_sum = float(np.sum(P_pass[k_L : k_H + 1, m_1 : m_2 + 1], dtype=np.float64))
        n_sum = float(np.sum(n0_pass[k_L : k_H + 1], dtype=np.float64)) * (m_2 - m_1 + 1)
        c_snr = 10.0 * math.log10(max(p_sum - n_sum, 1e-20) / max(n_sum, 1e-20))

        if k_L < edge_guard_bins or k_H > n_pass - 1 - edge_guard_bins:
            bump("narrow_passband_edge_truncated")
            continue
        if m_1 < 2 or m_2 > n_frames - 3:
            bump("narrow_boundary_truncated")
            continue
        if not (cfg.narrow_min_dur_ms <= dur_ms <= cfg.narrow_max_dur_ms):
            continue
        if not (0.92 * cfg.narrow_bw_min_hz <= bw_box <= cfg.narrow_bw_max_hz):
            continue

        # Neighbor collision ring check
        if np.any(wide_occ[k_L : k_H + 1, m_1 : m_2 + 1]):
            bump("adjacent_collision")
            all_boxes.append(Box2D(cfg.narrow_label, "adjacent_collision", k_L, k_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, c_snr))
            continue

        kg = max(6, int(math.ceil(0.25 * (k_H - k_L))))
        s_p95 = float(np.percentile(s_med[k_L : k_H + 1, m_1 : m_2 + 1], 95.0))
        ceil_db = max(6.0, s_p95 - 11.5)
        adj_coll = False
        for ga, gb in ((max(0, k_L - kg), max(0, k_L - 2)), (min(n_pass, k_H + 3), min(n_pass, k_H + kg + 1))):
            if gb > ga and np.any(ndimage.binary_opening(s_med[ga:gb, m_1 : m_2 + 1] > ceil_db, structure=np.ones((2, 4), dtype=bool))):
                adj_coll = True
                break
        if adj_coll:
            bump("adjacent_collision")
            all_boxes.append(Box2D(cfg.narrow_label, "adjacent_collision", k_L, k_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, c_snr))
            continue

        bx = Box2D(cfg.narrow_label, "candidate", k_L, k_H, m_1, m_2, fL, fH, m_1 * delta_t_ms, (m_2 + 1) * delta_t_ms, c_snr)
        candidates.append(bx)
        all_boxes.append(bx)

    # Record coexistence collisions (and optionally sample 1 collision IQ slice)
    collision_list: List[Dict] = []
    sampled_c = False
    for bx in all_boxes:
        if bx.status in ("cochannel_collision", "adjacent_collision") and bx.inband_snr_db >= 10.0:
            cs0 = max(0, bx.m_1 * cfg.hop)
            cs1 = min(n_total, bx.m_2 * cfg.hop + cfg.n_fft)
            if cs1 - cs0 < 1024:
                continue
            fc_c = 0.5 * (bx.f_L_hz + bx.f_H_hz)
            crec = {
                "collision_type": bx.status,
                "primary_branch": bx.branch,
                "local_start": int(cs0),
                "local_end": int(cs1),
                "fc_offset_hz": round(fc_c, 2),
                "bw_coarse_hz": round(bx.f_H_hz - bx.f_L_hz, 2),
                "duration_ms": round((cs1 - cs0) / cfg.fs_raw_hz * 1e3, 5),
                "inband_snr_db": round(bx.inband_snr_db, 3),
                "fs_eff_hz": float(cfg.fs_raw_hz),
                "slice_local_start": int(cs0),
                "slice_local_end": int(cs1),
                "clean_num_samples": 0,
                "pre_norm_rms": 0.0,
                "iq_norm": None,
            }
            if sample_collision_iq and not sampled_c:
                wlen = min(32768, cs1 - cs0)
                if wlen >= 2048:
                    mid = (cs0 + cs1) // 2
                    w0 = max(0, min(n_total - wlen, mid - wlen // 2))
                    w1 = w0 + wlen
                    seg_c = x[w0:w1]
                    rms_c = math.sqrt(float(np.mean(seg_c.real.astype(np.float64) ** 2 + seg_c.imag.astype(np.float64) ** 2)))
                    if rms_c > 1e-15 and math.isfinite(rms_c):
                        crec["iq_norm"] = (seg_c / np.float32(rms_c)).astype(np.complex64)
                        crec["slice_local_start"] = int(w0)
                        crec["slice_local_end"] = int(w1)
                        crec["clean_num_samples"] = int(wlen)
                        crec["pre_norm_rms"] = float(rms_c)
                        sampled_c = True
            collision_list.append(crec)

    # ---------------- Stages 4 & 5: Fine Welch PSD, Matched Decimation M, Kaiser FIR DDC & Trimming ----------------
    clean_out: List[CleanBurstOut] = []
    min_tw_hz = 3.92 * cfg.fs_raw_hz / 1025.0  # 65 dB Kaiser transition width floor for <= 1025 taps

    for cand in candidates:
        n_1 = cand.m_1 * cfg.hop
        n_2 = min(n_total, cand.m_2 * cfg.hop + cfg.n_fft)
        if n_2 - n_1 < 1024:
            bump("core_lt_1024")
            continue

        f_w, p_w = welch_psd(x[n_1:n_2], cfg.fs_raw_hz, nperseg=min(1024, n_2 - n_1))
        n0_w = np.interp(f_w, freqs_pass, n0_pass, left=float(n0_pass[0]), right=float(n0_pass[-1]))
        p_w_db = 10.0 * np.log10(p_w)
        n0_w_db = 10.0 * np.log10(np.maximum(n0_w, 1e-25))

        is_wide = cand.branch == cfg.wide_label
        pad_search = 1.0e6 if is_wide else 0.5e6
        in_s = (f_w >= max(-cfg.passband_half_hz - 1e6, cand.f_L_hz - pad_search)) & (f_w <= min(cfg.passband_half_hz + 1e6, cand.f_H_hz + pad_search))
        if np.sum(in_s) < 5:
            continue

        sm_bins = 7 if is_wide else 3
        p_sm_db = ndimage.uniform_filter1d(p_w_db, size=sm_bins, mode="nearest")
        sub_db = p_sm_db[in_s]
        p_plat_db = float(np.median(sub_db[sub_db >= float(np.percentile(sub_db, 80.0))]))
        thresh_db = max(p_plat_db - 10.0, float(np.median(n0_w_db[in_s])) + 6.0)
        above = in_s & (p_sm_db >= thresh_db)
        if np.sum(above) < 2:
            continue

        runs = close_1d_gaps(bool_runs_1d(above), max_gap=(12 if is_wide else 3))
        idx_L, idx_H = max(runs, key=lambda ab: float(np.sum(p_w[ab[0] : ab[1] + 1])))

        if idx_L > 0 and p_sm_db[idx_L] > p_sm_db[idx_L - 1]:
            frL = float(np.clip((thresh_db - p_sm_db[idx_L - 1]) / max(p_sm_db[idx_L] - p_sm_db[idx_L - 1], 1e-9), 0.0, 1.0))
            f_L_fine = float(f_w[idx_L - 1] + frL * (f_w[idx_L] - f_w[idx_L - 1]))
        else:
            f_L_fine = float(f_w[idx_L])

        if idx_H + 1 < len(f_w) and p_sm_db[idx_H] > p_sm_db[idx_H + 1]:
            frH = float(np.clip((p_sm_db[idx_H] - thresh_db) / max(p_sm_db[idx_H] - p_sm_db[idx_H + 1], 1e-9), 0.0, 1.0))
            f_H_fine = float(f_w[idx_H] + frH * (f_w[idx_H + 1] - f_w[idx_H]))
        else:
            f_H_fine = float(f_w[idx_H])

        f_c = 0.5 * (f_L_fine + f_H_fine)
        bw_fine = f_H_fine - f_L_fine
        if is_wide:
            if not (cfg.wide_bw_min_hz <= bw_fine <= cfg.wide_bw_max_hz):
                bump("fine_bw_out_of_range_wide")
                continue
        else:
            if not (cfg.narrow_bw_min_hz <= bw_fine <= cfg.narrow_bw_max_hz):
                bump("fine_bw_out_of_range_narrow")
                continue

        in_fine = (f_w >= f_L_fine) & (f_w <= f_H_fine)
        if np.sum(in_fine) < 2:
            in_fine = slice(idx_L, idx_H + 1)
        p_in = float(np.mean(p_w[in_fine]))
        n0_in = max(float(np.mean(n0_w[in_fine])), 1e-25)
        snr_db = 10.0 * math.log10(max(p_in - n0_in, 1e-25) / n0_in)
        if snr_db < 10.0:
            bump("fine_snr_lt_10db")
            continue

        # Matched integer decimation factor M
        est_len = max(1024, (n_2 - n_1) - cfg.n_fft)
        chosen_M = 1
        if is_wide:
            for m_try in cfg.m_cands_wide:
                if (cfg.fs_raw_hz / m_try) >= 2.4 * bw_fine and (est_len // m_try) >= 2048:
                    chosen_M = m_try
        else:
            for m_try in cfg.m_cands_narrow:
                if (cfg.fs_raw_hz / m_try) >= 4.0 * bw_fine and (est_len // m_try) >= 2048:
                    chosen_M = m_try
            if chosen_M == 1:
                for m_try in cfg.m_cands_narrow:
                    if (cfg.fs_raw_hz / m_try) >= 4.0 * bw_fine and (est_len // m_try) >= 1150:
                        chosen_M = m_try

        fs_eff = cfg.fs_raw_hz / chosen_M
        osr_eff = fs_eff / bw_fine

        fscale = 1.15 if is_wide else cfg.narrow_fpass_scale
        f_pass = min(fscale * 0.5 * bw_fine, 0.39 * fs_eff)
        f_stop = min(f_pass + max(0.20 * bw_fine, 0.05 * fs_eff), 0.46 * fs_eff)
        if (f_stop - f_pass) < min_tw_hz and (f_pass + min_tw_hz) <= 0.46 * fs_eff:
            f_stop = f_pass + min_tw_hz

        tw_nyq = max((f_stop - f_pass) / (0.5 * cfg.fs_raw_hz), 1e-4)
        n_taps, beta = signal.kaiserord(65.0, tw_nyq)
        if n_taps % 2 == 0:
            n_taps += 1
        n_taps = max(15, min(1025, n_taps))
        d_group = (n_taps - 1) // 2
        h_fir = signal.firwin(n_taps, cutoff=0.5 * (f_pass + f_stop), window=("kaiser", beta), fs=cfg.fs_raw_hz).astype(np.float32)

        l_pad = 2 * n_taps + 2048
        np0 = max(0, n_1 - l_pad)
        np1 = min(n_total, n_2 + l_pad)
        x_pad = x[np0:np1]
        r_idx = np.arange(len(x_pad), dtype=np.float64)
        y_mix = x_pad * np.exp(-1j * (2.0 * math.pi * f_c / cfg.fs_raw_hz) * r_idx).astype(np.complex64)
        y_filt = signal.fftconvolve(y_mix, h_fir, mode="full")[d_group : d_group + len(y_mix)].astype(np.complex64)

        core_0 = max(np0, n_1 - 1024)
        core_1 = min(np1, n_2 + 1024)
        z = y_filt[core_0 - np0 : core_1 - np0][::chosen_M]
        if len(z) < 1024:
            bump("decimated_lt_1024")
            continue

        # Stage 5: -6 dB envelope trimming with transient_guard_us
        w_env = max(4, int(round(2.0e-6 * fs_eff)))
        p_inst = z.real.astype(np.float64) ** 2 + z.imag.astype(np.float64) ** 2
        env = ndimage.uniform_filter1d(p_inst, size=w_env, mode="nearest")
        q_lo = len(env) // 4
        q_hi = max(q_lo + 4, (3 * len(env)) // 4)
        e_med = float(np.median(env[q_lo:q_hi]))
        if e_med <= 1e-25:
            continue

        env_runs = close_1d_gaps(bool_runs_1d(env >= 0.25 * e_med), max_gap=max(4, int(round(15.0e-6 * fs_eff))))
        if not env_runs:
            continue
        u_on, u_off = max(env_runs, key=lambda ab: ab[1] - ab[0])

        guard_us = 4.0 if is_wide else cfg.transient_guard_us
        u_guard = max(4, int(round(guard_us * 1e-6 * fs_eff)))
        u_start = max(0, u_on - u_guard)
        u_stop = min(len(z), u_off + 1 + u_guard)
        z_clean = z[u_start:u_stop]
        if len(z_clean) < 1024:
            bump("gate1_len_lt_1024")
            continue

        raw_s0 = int(core_0 + u_start * chosen_M)
        raw_s1 = int(min(n_total, core_0 + u_stop * chosen_M))

        p_clean = z_clean.real.astype(np.float64) ** 2 + z_clean.imag.astype(np.float64) ** 2
        n_blk64 = len(p_clean) // 64
        env_occ = float(np.mean(p_clean[: n_blk64 * 64].reshape(n_blk64, 64).mean(axis=1) > (0.10 * e_med)))
        min_occ = 0.90 if is_wide else cfg.min_env_occupancy
        if env_occ < min_occ:
            bump("gate2_low_env_occupancy")
            continue

        f_z, p_z = welch_psd(z_clean, fs_eff, nperseg=min(512, len(z_clean)))
        centroid_norm = abs(float(np.sum(f_z * p_z) / max(float(np.sum(p_z)), 1e-30))) / fs_eff
        if centroid_norm > 0.03:
            bump("gate3_centroid_misaligned")
            continue

        edge_mask = np.abs(f_z) >= (0.46 * fs_eff)
        main_mask = np.abs(f_z) <= max(0.5 * bw_fine, 2.0 * (fs_eff / len(f_z)))
        p_main = p_z[main_mask]
        p_plat = float(np.median(p_main[p_main >= np.percentile(p_main, 75.0)])) if p_main.size else float(np.max(p_z))
        edge_rel_db = 10.0 * math.log10(max(float(np.mean(p_z[edge_mask])) if np.any(edge_mask) else 1e-25, 1e-30) / max(p_plat, 1e-30))
        if edge_rel_db >= -45.0:
            bump("gate4_stopband_fail")
            continue

        dur_clean_ms = len(z_clean) / fs_eff * 1e3
        abs_fc_mhz = rf_center_mhz + (f_c / 1e6)
        amp_kurt = float(np.mean(p_clean ** 2)) / max(float(np.mean(p_clean)) ** 2, 1e-30)

        if cfg.filter_ble_beacons and abs(rf_center_mhz - 2440.0) < 5.0 and dur_clean_ms <= 0.43 and 0.65e6 <= bw_fine <= 1.48e6:
            if any(abs(abs_fc_mhz - bf) <= 0.48 for bf in (2402.0, 2426.0, 2480.0)) and amp_kurt < 1.45:
                bump("ble_advertising_clutter")
                continue

        r_raw = math.sqrt(float(np.mean(p_clean)))
        if r_raw <= 1e-15 or not math.isfinite(r_raw):
            continue
        z_norm = (z_clean / np.float32(r_raw)).astype(np.complex64)
        dc_ratio = float(np.abs(np.mean(z_norm, dtype=np.complex128)) ** 2)
        sw_sc, cp_pk, cp_lag, cp_z = compute_modulation_probes_generic(z_norm, fs_eff, bw_fine)
        sym_rate_norm = estimate_blind_baud_rate_norm(z_norm, bw_fine / fs_eff) if not is_wide else 0.0

        cand.status = "accepted"
        cand.inband_snr_db = snr_db
        clean_out.append(
            CleanBurstOut(
                burst_type=cand.branch,
                raw_start=raw_s0,
                raw_end=raw_s1,
                fc_offset_hz=float(f_c),
                fc_norm=float(f_c / cfg.fs_raw_hz),
                bw_10db_hz=float(bw_fine),
                bw_norm=float(bw_fine / fs_eff),
                est_sym_rate_norm=float(sym_rate_norm),
                duration_ms=float(dur_clean_ms),
                inband_snr_db=float(snr_db),
                decimation_M=int(chosen_M),
                fs_eff_hz=float(fs_eff),
                osr_eff=float(osr_eff),
                clean_num_samples=int(len(z_norm)),
                pre_norm_rms=float(r_raw),
                dc_power_ratio=float(dc_ratio),
                envelope_occupancy=float(env_occ),
                transient_guard_us=float(guard_us),
                amp_kurtosis=float(amp_kurt),
                sweep_or_chirp_score=float(sw_sc),
                ofdm_cp_corr_peak=float(cp_pk),
                ofdm_cp_lag_us=float(cp_lag),
                ofdm_cp_zscore=float(cp_z),
                nyquist_edge_rel_db=float(edge_rel_db),
                iq_norm=z_norm,
            )
        )

    clean_out.sort(key=lambda b: (b.raw_start, b.fc_offset_hz))
    return BlockDSPOutput(
        is_empty_block=False,
        active_pixel_ratio_8db=active_ratio,
        noise_floor_quiet_db=n_quiet_db,
        freqs_pass_hz=freqs_pass,
        n0_pass=n0_pass,
        clean_bursts=clean_out,
        collision_events=collision_list,
        quiet_noise_windows=quiet_wins,
        boxes_2d=all_boxes,
        rejection_counts=rej_counts,
    )
