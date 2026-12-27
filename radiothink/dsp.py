"""Baseband DSP utilities for wideband anchor extraction, subband channelization, and waveform recovery."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import fft, signal

SUBBAND_CENTERS = np.array([-0.320, -0.110, 0.110, 0.320], dtype=np.float64)
FB10_OFFSETS = np.linspace(-0.01125, 0.01125, 10, dtype=np.float64)
H_CH_257 = signal.firwin(257, cutoff=0.091, window=("kaiser", 8.6), fs=1.0).astype(np.float64)

_W512 = np.hanning(512)
_KER17 = np.hanning(17)
_KER17 /= _KER17.sum()
_FREQS_4K = np.linspace(-0.5, 0.5, 4096, endpoint=False)
_M_SB = np.abs(_FREQS_4K) <= 0.088
_IDX_SB = np.flatnonzero(_M_SB)
_F_SB = _FREQS_4K[_M_SB]
_WIN_1024 = np.hanning(1024)
_N_AX_1024 = np.arange(1024, dtype=np.float64)
_FFTF_8K = fft.fftfreq(8192)
_FFTF_16K = fft.fftfreq(16384)
_FR_16K = fft.rfftfreq(16384)
_LP_193_CACHE: Dict[float, np.ndarray] = {}


def as_iq_batch(iq: np.ndarray) -> np.ndarray:
    arr = np.asarray(iq)
    if arr.ndim == 2 and arr.shape == (2, 1024):
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1] != 2 or arr.shape[2] != 1024 or arr.shape[0] < 1:
        raise ValueError(f"Expected I/Q array of shape (N, 2, 1024), got {tuple(arr.shape)}")
    out = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError("Input I/Q array contains non-finite values")
    return out


def normalize_unit_rms(iq: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = as_iq_batch(iq).astype(np.float64)
    c = (arr[:, 0] + 1j * arr[:, 1]) - np.mean(arr[:, 0] + 1j * arr[:, 1], axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.abs(c) ** 2, axis=1, keepdims=True) + eps)
    cn = c / rms
    return np.stack([cn.real, cn.imag], axis=1).astype(np.float32)


def kaiser_193(cutoff_one_sided: float) -> np.ndarray:
    key = round(float(np.clip(cutoff_one_sided, 0.018, 0.095)), 4)
    if key not in _LP_193_CACHE:
        _LP_193_CACHE[key] = signal.firwin(193, cutoff=key, window=("kaiser", 8.5), fs=1.0).astype(np.float64)
    return _LP_193_CACHE[key]


def extract_wideband_anchors(x_wide: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    f, pxx = signal.welch(x_wide, fs=1.0, nperseg=64, noverlap=32, return_onesided=False)
    idx = np.argsort(f)
    f, pxx = f[idx], np.maximum(pxx[idx], 1e-18)
    p_tot = max(float(np.sum(pxx)), 1e-18)
    bounds = [(-0.42, -0.22), (-0.21, -0.02), (0.02, 0.21), (0.22, 0.42)]
    c_fcs = np.zeros(4, dtype=np.float32)
    w_ft = np.zeros((4, 5), dtype=np.float32)
    crest_w = float(np.max(np.abs(x_wide)) / max(float(np.sqrt(np.mean(np.abs(x_wide) ** 2))), 1e-12))
    for k, (lo, hi) in enumerate(bounds):
        m = (f >= lo) & (f <= hi)
        fk_arr, pk_arr = f[m], pxx[m]
        ipk = int(np.argmax(pk_arr))
        fc_k = float(fk_arr[ipk])
        abv = pk_arr > float(pk_arr[ipk]) * 0.22
        bw_k = float(np.clip(np.sum(abv) * (fk_arr[1] - fk_arr[0]), 0.045, 0.175))
        rel_db = float(10.0 * math.log10(max(float(np.sum(pk_arr)) / p_tot, 1e-12)))
        c_fcs[k] = fc_k
        w_ft[k] = [fc_k, bw_k, rel_db, crest_w, -1.0 if SUBBAND_CENTERS[k] < 0 else 1.0]
    return c_fcs, w_ft


def cancel_conjugate_image_wl(zr: np.ndarray, zo: np.ndarray, n_ax: np.ndarray = _N_AX_1024) -> Tuple[np.ndarray, float, float, float]:
    n_len = len(zr)
    pk = max(float(np.mean(np.abs(zr) ** 2)), 1e-18)
    po = max(float(np.mean(np.abs(zo) ** 2)), 1e-18)
    win = _WIN_1024 if n_len == 1024 else np.hanning(n_len)
    p_im = np.abs(fft.fft(zr * zo * win, n=8192)) ** 2
    j_im = int(np.argmax(p_im))
    d_im = 0.5 * (p_im[(j_im + 1) % 8192] - p_im[(j_im - 1) % 8192]) / max(
        2.0 * p_im[j_im] - p_im[(j_im - 1) % 8192] - p_im[(j_im + 1) % 8192], 1e-12
    )
    f_im = float(_FFTF_8K[j_im] + np.clip(d_im, -0.5, 0.5) / 8192.0)
    gam = float(np.clip(abs(np.sum(zr * zo * np.exp(-2j * math.pi * f_im * n_ax))) / (n_len * math.sqrt(pk * po) + 1e-18), 0.0, 1.0))
    if po > 2.5 * pk and 0.08 < gam < 0.88:
        rc = np.conj(zo) * np.exp(2j * math.pi * f_im * n_ax)
        t_lin = (n_ax - 0.5 * n_len) / (0.5 * n_len)
        b_mat = np.column_stack([rc, rc * t_lin])
        w_ls, _, _, _ = np.linalg.lstsq(b_mat, zr, rcond=None)
        zr = zr - b_mat @ w_ls
    return zr, pk, po, gam


def probe_subband_channelizer(x_wide: np.ndarray, slot_k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_len = len(x_wide)
    n_ax = _N_AX_1024 if n_len == 1024 else np.arange(n_len, dtype=np.float64)
    f_ch = float(SUBBAND_CENTERS[slot_k])

    z_k = signal.fftconvolve(x_wide * np.exp(-2j * math.pi * f_ch * n_ax), H_CH_257, mode="same")
    z_opp = signal.fftconvolve(x_wide * np.exp(-2j * math.pi * (-f_ch) * n_ax), H_CH_257, mode="same")
    z_clean, p_k, _, gam = cancel_conjugate_image_wl(z_k, z_opp, n_ax)

    z_c = z_clean - np.mean(z_clean)
    z_n = z_c / max(float(np.sqrt(np.mean(np.abs(z_c) ** 2))), 1e-12)
    iq_zoom = np.stack([np.clip(z_n.real, -12.0, 12.0), np.clip(z_n.imag, -12.0, 12.0)], axis=0).astype(np.float16).astype(np.float32)

    f_w, pxx = signal.welch(z_n, fs=1.0, window="hann", nperseg=256, noverlap=192, nfft=4096, return_onesided=False)
    ix = np.argsort(f_w)
    f_w, pxx = f_w[ix], pxx[ix]
    mw = np.abs(f_w) <= 0.088
    fw, sw = f_w[mw], pxx[mw]
    fl = float(np.percentile(sw, 10))
    wsig = np.maximum(sw - fl, 0.0)
    cs = np.cumsum(wsig + 1e-18)
    cs /= float(cs[-1])
    bw_sub = float(np.clip(fw[min(len(fw) - 1, np.searchsorted(cs, 0.94))] - fw[np.searchsorted(cs, 0.06)], 0.042, 0.160))

    sn_w = wsig / (float(np.max(wsig)) + 1e-15)
    abv = np.flatnonzero(sn_w >= 0.42)
    df_box = float(np.clip(0.5 * (fw[abv[0]] + fw[abv[-1]]), -0.015, 0.015)) if len(abv) >= 2 else 0.0
    sym_f = signal.fftconvolve(sn_w, sn_w, mode="full")
    fg = fw[0] + 0.5 * np.arange(2 * len(sn_w) - 1) * float(fw[1] - fw[0])
    vs = np.abs(fg) <= 0.015
    df_sym0 = float(fg[vs][int(np.argmax(sym_f[vs]))])

    df0 = 0.5 * (df_box + df_sym0)
    z_g = signal.fftconvolve(z_n * np.exp(-2j * math.pi * df0 * n_ax), kaiser_193(0.52 * bw_sub + 0.015), mode="same")
    z_g /= max(float(np.sqrt(np.mean(np.abs(z_g) ** 2))), 1e-12)
    env = np.abs(z_g)
    env2 = env ** 2
    env_cv = float(np.std(env) / max(float(np.mean(env)), 1e-12))

    e_fft = np.abs(fft.rfft((env2 - np.mean(env2)) * _WIN_1024, n=16384))
    mb = (_FR_16K >= 0.018) & (_FR_16K <= 0.155)
    ib = int(np.argmax(e_fft[mb]))
    r_sub = float(_FR_16K[mb][ib])
    cyc_snr = float(math.log(max(float(e_fft[mb][ib]) / max(float(np.median(e_fft[mb])), 1e-15), 1.0)))

    scf_acc = np.zeros(4096, dtype=np.complex128)
    f_scf = (np.arange(4096) - 2048) / 4096.0
    w_s = np.hanning(384)
    for st_s in range(0, n_len - 384 + 1, 128):
        seg = z_g[st_s : st_s + 384] * w_s
        ns = n_ax[st_s : st_s + 384]
        scf_acc += fft.fftshift(fft.fft(seg * np.exp(-1j * math.pi * r_sub * ns), n=4096)) * np.conj(
            fft.fftshift(fft.fft(seg * np.exp(+1j * math.pi * r_sub * ns), n=4096))
        )
    smag0 = signal.fftconvolve(np.abs(scf_acc), np.ones(17) / 17.0, mode="same")
    ms0 = np.abs(f_scf) <= 0.008
    j_sc = int(np.argmax(smag0[ms0]))
    df_gard = float(np.clip(df0 + float(f_scf[ms0][j_sc]), -0.016, 0.016))
    s_gard = float(math.log(max(float(smag0[ms0][j_sc]) / max(float(np.median(smag0[ms0])), 1e-15), 1.0)))

    theta = 2.0 * math.pi * max(r_sub, 0.02) * n_ax
    clk = np.sum(env2 * np.exp(-1j * theta))
    taper = (0.55 + 0.45 * np.cos(theta + np.angle(clk))) ** 2
    u_ph = z_g / (env + 1e-9)

    def nl_line(sig_nl: np.ndarray, m_ord: int) -> Tuple[float, float]:
        p_nl = np.abs(fft.fft(sig_nl, n=16384)) ** 2
        use = np.abs(_FFTF_16K) < min(0.40, m_ord * 0.0070)
        for kb in (1, 2, 3):
            use = use & (np.abs(np.abs(_FFTF_16K) - kb * r_sub) > 0.004)
        if not np.any(use):
            use = np.abs(_FFTF_16K) < 0.015
        j = int(np.argmax(np.where(use, p_nl, 0.0)))
        pk_v = float(p_nl[j])
        med_v = max(float(np.median(p_nl[use])), 1e-18)
        d = 0.5 * (p_nl[(j + 1) % 16384] - p_nl[(j - 1) % 16384]) / max(
            2.0 * pk_v - p_nl[(j - 1) % 16384] - p_nl[(j + 1) % 16384], 1e-12
        )
        df_v = float(np.clip(df0 + float(_FFTF_16K[j] + np.clip(d, -0.5, 0.5) / 16384.0) / float(m_ord), -0.016, 0.016))
        return df_v, float(math.log(max(pk_v / med_v, 1.0)))

    q70 = float(np.percentile(env, 70))
    df_m2, s_m2 = nl_line((u_ph ** 2) * _WIN_1024 * taper * np.minimum(env, 1.5) ** 2, 2)
    df_m4p, s4p = nl_line((u_ph ** 4) * _WIN_1024 * taper, 4)
    df_m4q, s4q = nl_line((z_g ** 4) * _WIN_1024 * taper * np.where(env >= q70, 1.0, 0.04), 4)
    df_m4, s_m4 = (df_m4q, s4q) if s4q > s4p + 0.12 else (df_m4p, s4p)
    df_m8, s8 = nl_line((u_ph ** 8) * _WIN_1024 * taper, 8)
    df_m12, s12 = nl_line((z_g ** 12) * _WIN_1024 * taper * np.where(env >= q70, 1.0, 0.02), 12)
    df_hi, s_hi = (df_m12, s12) if s12 > s8 + 0.30 else (df_m8, s8)

    base_c16 = f_ch + np.array([df_box, df_sym0, df_gard, df_m2, df_m4, df_hi, *FB10_OFFSETS.tolist()], dtype=np.float64)

    spec_z = np.abs(np.fft.fft(z_g)) ** 2
    spec_flat = float(np.exp(np.mean(np.log(spec_z[:96] + 1e-15))) / max(float(np.mean(spec_z[:96])), 1e-15))
    snr_sub_db = float(np.clip(10.0 * math.log10(max(float(np.mean(wsig)), 1e-15) / max(fl, 1e-15)), -8.0, 32.0))
    s_box = float(math.log(max(float(np.max(wsig)) / max(fl, 1e-15), 1.0)))
    e6 = np.array([
        float(np.mean(sn_w[np.abs(fw - f_off) <= 0.45 * bw_sub])) if np.any(np.abs(fw - f_off) <= 0.45 * bw_sub) else 0.0
        for f_off in np.linspace(-0.011, 0.011, 6)
    ], dtype=np.float32)

    diag20 = np.concatenate([
        np.array([
            f_ch + df0, bw_sub, 10.0 * math.log10(p_k + 1e-15), snr_sub_db,
            gam, env_cv, spec_flat, r_sub * 2.0,
            s_box, cyc_snr, s_gard, s_m2, s_m4, s_hi,
        ], dtype=np.float32),
        e6,
    ])

    z_q = iq_zoom[0].astype(np.complex128) + 1j * iq_zoom[1].astype(np.complex128)
    z_q = (z_q - np.mean(z_q)) / max(float(np.sqrt(np.mean(np.abs(z_q) ** 2))), 1e-12)
    p512 = np.mean([np.abs(fft.fftshift(fft.fft(z_q[s : s + 512] * _W512, n=4096))) ** 2 for s in (0, 128, 256, 384, 512)], axis=0)
    ps512 = np.convolve(p512, _KER17, mode="same")[_M_SB]
    cl = np.maximum(ps512 - 1.10 * float(np.percentile(ps512, 15)), 0.0)
    sn = cl / (float(np.max(cl)) + 1e-18)

    edges = []
    for thr in (0.52, 0.38, 0.26, 0.18):
        ab = np.flatnonzero(sn >= thr)
        if len(ab) >= 4:
            edges.append(0.5 * (float(_F_SB[ab[0]]) + float(_F_SB[ab[-1]])))
    df_edge = float(np.clip(np.median(edges) if edges else (base_c16[0] - f_ch), -0.015, 0.015))

    g_pow = sn ** 0.80
    conv = signal.fftconvolve(g_pow, g_pow, mode="full")
    ci = float(np.argmax(conv)) * 0.5
    i0 = int(np.clip(math.floor(ci), 0, len(_IDX_SB) - 2))
    fr = ci - i0
    df_sym = float(np.clip(_F_SB[i0] * (1.0 - fr) + _F_SB[i0 + 1] * fr, -0.015, 0.015))
    df_anchor = 0.5 * (df_edge + df_sym)

    cands16 = base_c16.copy()
    cands16[0] = f_ch + df_edge
    cands16[1] = f_ch + df_sym

    zg2 = signal.fftconvolve(z_q * np.exp(-2j * math.pi * df_anchor * n_ax), kaiser_193(0.52 * bw_sub + 0.012), mode="same")
    zg2 /= max(float(np.sqrt(np.mean(np.abs(zg2) ** 2))), 1e-12)
    ev = np.abs(zg2)
    ev2 = ev ** 2
    ef2 = np.abs(fft.rfft((ev2 - np.mean(ev2)) * _WIN_1024, n=16384))
    r_sub2 = float(_FR_16K[mb][int(np.argmax(ef2[mb]))])

    scf2 = np.zeros(4096, dtype=np.complex128)
    for st_s in range(0, 1024 - 384 + 1, 128):
        seg = zg2[st_s : st_s + 384] * w_s
        ns = n_ax[st_s : st_s + 384]
        scf2 += fft.fftshift(fft.fft(seg * np.exp(-1j * math.pi * r_sub2 * ns), n=4096)) * np.conj(
            fft.fftshift(fft.fft(seg * np.exp(+1j * math.pi * r_sub2 * ns), n=4096))
        )
    smag2 = np.convolve(np.abs(scf2), np.ones(13) / 13.0, mode="same")
    med_scf = max(float(np.median(smag2[np.abs(_FREQS_4K) <= 0.014])), 1e-18)

    th2 = 2.0 * math.pi * max(r_sub2, 0.02) * n_ax
    clk2 = np.sum(ev2 * np.exp(-1j * th2))
    tap2 = (0.55 + 0.45 * np.cos(th2 + np.angle(clk2))) ** 2
    u2 = zg2 / (ev + 1e-9)
    q70_2 = float(np.percentile(ev, 70))

    pm1 = np.abs(fft.fft(zg2 * _WIN_1024, n=16384)) ** 2
    pm2 = np.abs(fft.fft((u2 ** 2) * _WIN_1024 * tap2 * np.minimum(ev, 1.5) ** 2, n=16384)) ** 2
    pm4p = np.abs(fft.fft((u2 ** 4) * _WIN_1024 * tap2, n=16384)) ** 2
    pm4q = np.abs(fft.fft((zg2 ** 4) * _WIN_1024 * tap2 * np.where(ev >= q70_2, 1.0, 0.04), n=16384)) ** 2
    pm8 = np.abs(fft.fft((u2 ** 8) * _WIN_1024 * tap2, n=16384)) ** 2

    def med_band(p_arr: np.ndarray, m_o: int) -> float:
        use = np.abs(_FFTF_16K) < min(0.42, m_o * 0.014)
        if m_o > 1:
            for kb in (1, 2, 3):
                use = use & (np.abs(np.abs(_FFTF_16K) - kb * r_sub2) > 0.004)
        return max(float(np.median(p_arr[use])) if np.any(use) else float(np.median(p_arr)), 1e-18)

    med1, med2 = med_band(pm1, 1), med_band(pm2, 2)
    med4p, med4q, med8 = med_band(pm4p, 4), med_band(pm4q, 4), med_band(pm8, 8)

    def lookup_nl(p_arr: np.ndarray, m_o: int, med_v: float, df_rel: float) -> float:
        f_t = m_o * df_rel
        if abs(f_t) >= 0.45:
            return 0.0
        j0 = int(round(f_t * 16384)) % 16384
        pk_loc = float(max(p_arr[(j0 - 1) % 16384], p_arr[j0], p_arr[(j0 + 1) % 16384]))
        return math.log(max(pk_loc / med_v, 1.0))

    cand_feats16 = np.zeros((16, 12), dtype=np.float32)
    u_grid = np.linspace(0.002, 0.48 * float(np.clip(bw_sub, 0.040, 0.160)), 24)
    for m in range(16):
        dfc = float(cands16[m] - f_ch)
        df_rel = dfc - df_anchor
        p_pos = np.interp(dfc + u_grid, _F_SB, sn, left=0.0, right=0.0)
        p_neg = np.interp(dfc - u_grid, _F_SB, sn, left=0.0, right=0.0)
        in_e = float(0.5 * (np.mean(p_pos) + np.mean(p_neg)))
        sym_c = float(np.dot(p_pos, p_neg) / max(math.sqrt(float(np.dot(p_pos, p_pos) * np.dot(p_neg, p_neg))), 1e-12))
        bal = -abs(math.log(max(float(np.sum(p_pos)) + 1e-6, 1e-6) / max(float(np.sum(p_neg)) + 1e-6, 1e-6)))
        idx_scf = int(np.clip(round((df_rel + 0.5) * 4096), 0, 4095))
        g_val = math.log(max(float(smag2[idx_scf]) / med_scf, 1.0))
        l4 = max(lookup_nl(pm4p, 4, med4p, df_rel), lookup_nl(pm4q, 4, med4q, df_rel))
        cand_feats16[m] = [
            dfc / 0.015, df_rel / 0.006, in_e, sym_c, bal, g_val / 5.0,
            lookup_nl(pm1, 1, med1, df_rel) / 8.0, lookup_nl(pm2, 2, med2, df_rel) / 8.0,
            l4 / 8.0, lookup_nl(pm8, 8, med8, df_rel) / 8.0,
            1.0 if m < 6 else 0.0, float(m) / 15.0,
        ]
    return iq_zoom, diag20, cands16.astype(np.float32), cand_feats16.astype(np.float16).astype(np.float32)


def recover_target_waveform(obs_iq: np.ndarray, fc_hat: np.ndarray, bw_hat: np.ndarray) -> np.ndarray:
    iq_b = as_iq_batch(obs_iq)
    n_items = len(iq_b)
    out = np.empty((n_items, 1024), dtype=np.complex128)
    for i in range(n_items):
        xw = iq_b[i, 0].astype(np.complex128) + 1j * iq_b[i, 1].astype(np.complex128)
        fc = float(np.clip(fc_hat[i], -0.44, 0.44))
        bw = float(np.clip(bw_hat[i], 0.035, 0.175))
        h_lp = kaiser_193(0.5 * bw + 0.007)
        zr = signal.fftconvolve(xw * np.exp(-2j * math.pi * fc * _N_AX_1024), h_lp, mode="same")
        zo = signal.fftconvolve(xw * np.exp(-2j * math.pi * (-fc) * _N_AX_1024), h_lp, mode="same")
        zr, _, _, _ = cancel_conjugate_image_wl(zr, zo, _N_AX_1024)
        rms = max(float(np.sqrt(np.mean(np.abs(zr) ** 2))), 1e-12)
        out[i] = zr / rms
    return out


def reconstruct_and_correlate(
    obs_iq: np.ndarray,
    ref_iq: np.ndarray,
    fc_hat: np.ndarray,
    bw_hat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    zr_batch = recover_target_waveform(obs_iq, fc_hat, bw_hat)
    ref_b = as_iq_batch(ref_iq)
    n_items = len(zr_batch)
    corrs1024 = np.empty(n_items, dtype=np.float32)
    corrs64 = np.empty(n_items, dtype=np.float32)
    for i in range(n_items):
        rf = ref_b[i, 0].astype(np.complex128) + 1j * ref_b[i, 1].astype(np.complex128)
        zr = zr_batch[i]
        corrs1024[i] = float(abs(np.vdot(rf, zr)) / math.sqrt(max(float(np.vdot(rf, rf).real * np.vdot(zr, zr).real), 1e-24)))
        rb = rf.reshape(16, 64)
        eb = zr.reshape(16, 64)
        num = float(np.sum(np.abs(np.sum(np.conj(rb) * eb, axis=1))))
        den = max(float(np.sum(np.sqrt(np.maximum(np.sum(np.abs(rb) ** 2, 1) * np.sum(np.abs(eb) ** 2, 1), 1e-24)))), 1e-24)
        corrs64[i] = float(num / den)
    return corrs1024, corrs64
