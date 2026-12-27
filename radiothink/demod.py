"""RRC matched-filter constellation EVM/SER and 2-FSK discriminator demodulation scoring."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import fft, signal

from .dsp import recover_target_waveform

_RRC_CACHE: Dict[Tuple[int, float, int], np.ndarray] = {}


def rrc_taps(sps: int, rolloff: float, span_sym: int = 8) -> np.ndarray:
    key = (int(sps), round(float(rolloff), 4), span_sym)
    if key in _RRC_CACHE:
        return _RRC_CACHE[key]
    t = np.arange(-span_sym * sps, span_sym * sps + 1, dtype=np.float64) / float(sps)
    h = np.zeros_like(t)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[i] = 1.0 + rolloff * (4.0 / math.pi - 1.0)
        elif rolloff > 1e-9 and abs(abs(ti) - 1.0 / (4.0 * rolloff)) < 1e-9:
            h[i] = (rolloff / math.sqrt(2.0)) * (
                (1.0 + 2.0 / math.pi) * math.sin(math.pi / (4.0 * rolloff))
                + (1.0 - 2.0 / math.pi) * math.cos(math.pi / (4.0 * rolloff))
            )
        else:
            num = math.sin(math.pi * ti * (1.0 - rolloff)) + 4.0 * rolloff * ti * math.cos(math.pi * ti * (1.0 + rolloff))
            den = math.pi * ti * (1.0 - (4.0 * rolloff * ti) ** 2)
            h[i] = num / den
    h /= math.sqrt(float(np.sum(h ** 2)))
    _RRC_CACHE[key] = h
    return h


def get_constellation(mod_name: str) -> Optional[np.ndarray]:
    if mod_name == "BPSK":
        return np.array([-1.0 + 0j, 1.0 + 0j], dtype=np.complex128)
    if mod_name == "QPSK":
        return np.exp(1j * (2.0 * math.pi * np.arange(4) / 4.0 + math.pi / 4.0))
    if mod_name == "16-QAM":
        ax = np.array([-3.0, -1.0, 1.0, 3.0])
        gx, gy = np.meshgrid(ax, ax)
        c = (gx.ravel() + 1j * gy.ravel()).astype(np.complex128)
        return c / math.sqrt(float(np.mean(np.abs(c) ** 2)))
    if mod_name == "64-QAM":
        ax = np.arange(-7.0, 8.0, 2.0)
        gx, gy = np.meshgrid(ax, ax)
        c = (gx.ravel() + 1j * gy.ravel()).astype(np.complex128)
        return c / math.sqrt(float(np.mean(np.abs(c) ** 2)))
    return None


def demodulate_burst(
    zr: np.ndarray,
    mod_name: str,
    sps: int,
    rolloff: float,
    syms_ref: np.ndarray,
    pre_pad: int = 256,
) -> Tuple[float, float]:
    n_len = len(zr)
    if mod_name == "2-FSK":
        z_n = zr / max(float(np.sqrt(np.mean(np.abs(zr) ** 2))), 1e-12)
        dph = np.angle(z_n[1:] * np.conj(z_n[:-1]))
        dph = np.append(dph, dph[-1])
        k0 = int(math.ceil((pre_pad + 2 * sps) / float(sps)))
        k1 = int(math.floor((pre_pad + n_len - 2 * sps) / float(sps)))
        gt = np.real(syms_ref[k0:k1])
        best_ser = 1.0
        for tau in range(-3, 4):
            soft = np.array([
                float(np.mean(dph[k * sps - pre_pad + tau + 1 : k * sps - pre_pad + tau + sps - 1]))
                for k in range(k0, k1)
            ])
            soft_c = soft - np.mean(soft)
            s_hat = soft_c / max(float(np.sqrt(np.mean(soft_c ** 2))), 1e-12)
            ser = float(np.mean((np.sign(s_hat) != np.sign(gt)).astype(np.float64)))
            if ser < best_ser:
                best_ser = ser
        return float("nan"), best_ser * 100.0

    const = get_constellation(mod_name)
    if const is None:
        raise ValueError(f"Unsupported modulation scheme: {mod_name}")
    h_rrc = rrc_taps(sps, rolloff, span_sym=8)
    mf = signal.fftconvolve(zr, h_rrc[::-1].conj(), mode="same")
    k0 = int(math.ceil((pre_pad + 4 * sps) / float(sps)))
    k1 = int(math.floor((pre_pad + n_len - 4 * sps) / float(sps)))
    gt = syms_ref[k0:k1].astype(np.complex128)
    m_sym = len(gt)
    base_idx = np.arange(k0, k1) * sps - pre_pad
    gt_idx = np.argmin(np.abs(const[None, :] - gt[:, None]) ** 2, axis=1)

    mf_4x = signal.resample(mf, n_len * 4)
    m_ax = np.arange(m_sym, dtype=np.float64)
    win_m = np.hanning(m_sym)
    fftf_8k = fft.fftfreq(8192)
    valid_bins = np.abs(fftf_8k) <= min(0.45, 0.018 * float(sps))

    best_evm = 999.0
    best_ser = 100.0
    for d_sub in range(-12, 13):
        idx4 = base_idx * 4 + d_sub
        if idx4[0] < 0 or idx4[-1] >= len(mf_4x):
            continue
        y = mf_4x[idx4].astype(np.complex128)
        y = y / max(float(np.sqrt(np.mean(np.abs(y) ** 2))), 1e-12)
        p_f = np.abs(fft.fft(y * np.conj(gt) * win_m, n=8192)) ** 2
        j_f = int(np.argmax(np.where(valid_bins, p_f, -1.0)))
        d_f = 0.5 * (p_f[(j_f + 1) % 8192] - p_f[(j_f - 1) % 8192]) / max(
            2.0 * p_f[j_f] - p_f[(j_f - 1) % 8192] - p_f[(j_f + 1) % 8192], 1e-12
        )
        f_sym = float(fftf_8k[j_f] + np.clip(d_f, -0.5, 0.5) / 8192.0)
        y_rot = y * np.exp(-2j * math.pi * f_sym * m_ax)
        ph0 = float(np.angle(np.vdot(gt, y_rot)))
        y_cal = y_rot * complex(math.cos(ph0), -math.sin(ph0))
        evm = float(math.sqrt(np.mean(np.abs(y_cal - gt) ** 2) / np.mean(np.abs(gt) ** 2)) * 100.0)
        preds = np.argmin(np.abs(const[None, :] - y_cal[:, None]) ** 2, axis=1)
        ser = float(np.mean((preds != gt_idx).astype(np.float64)) * 100.0)
        if evm < best_evm:
            best_evm = evm
            best_ser = ser
    return best_evm, best_ser


def evaluate_demod_batch(
    obs_iq: np.ndarray,
    fc_hat: np.ndarray,
    bw_hat: np.ndarray,
    lock_mask: np.ndarray,
    demod_meta: Dict[str, np.ndarray],
) -> Dict[str, object]:
    zrs = recover_target_waveform(obs_iq, fc_hat, bw_hat)
    n = len(zrs)
    evms = np.full(n, np.nan, dtype=np.float64)
    sers = np.zeros(n, dtype=np.float64)
    pre_pad = int(demod_meta["pre_pad"])
    for i in range(n):
        evms[i], sers[i] = demodulate_burst(
            zrs[i],
            str(demod_meta["mod_name"][i]),
            int(demod_meta["sps_wide"][i]),
            float(demod_meta["rolloff"][i]),
            demod_meta["tx_syms"][i],
            pre_pad=pre_pad,
        )
    lin_m = ~np.isnan(evms)
    lk_m = np.asarray(lock_mask) == 1
    lk_lin = lk_m & lin_m
    return {
        "n_locked_linear": int(np.sum(lk_lin)),
        "n_locked_all": int(np.sum(lk_m)),
        "locked_evm_pct": round(float(np.mean(evms[lk_lin])), 2) if np.any(lk_lin) else 999.0,
        "locked_ser_pct": round(float(np.mean(sers[lk_m])), 2) if np.any(lk_m) else 100.0,
        "all_ser_pct": round(float(np.mean(sers)), 2),
        "per_sample_evm": evms,
        "per_sample_ser": sers,
    }
