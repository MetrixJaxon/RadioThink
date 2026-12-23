"""Shared compact IQ textualization (for text LLMs / AGI APIs) and fair,
permissive response parsing across JSON + standard AMC modulation strings.

v2 Unbiased Textbook-DSP Protocol:
  Computes strictly label-free, zero-parameter physical statistics from each 2x1024
  unit-RMS waveform segment:
    - Envelope & 4th-order cumulants (`amp_std`, `amp_p95`, `c40_abs`, `c42`)
    - Smoothed 256-pt Hann Welch PSD passband center (`fc_pass`), -10 dB / -6 dB
      occupied widths (`bw_10db`, `bw_6db`), passband-to-floor SNR (`est_snr_db`),
      Wiener spectral flatness (`spec_flat`), and multi-lobe separation (`bimod_gap_bins`)
    - Cyclostationary squared-envelope harmonic peaks (`cyc_sym_peaks`) and M4/M2 fine CFO (`cfo_m4`)
    - 16-point decimated complex IQ trace (`iq_decim16`)
"""
import json
import math
import re
from typing import Dict, Optional, Tuple

import numpy as np

from ext_common import ADJUDICATION_STATES, FAMILY_NAMES, ORDER_BINS, SCHEME_NAMES

SCH_MAP = {s: i for i, s in enumerate(SCHEME_NAMES)}
FAM_MAP = {s: i for i, s in enumerate(FAMILY_NAMES)}
ORD_MAP = {v: i for i, v in enumerate(ORDER_BINS)}
ADJ_MAP = {s: i for i, s in enumerate(ADJUDICATION_STATES)}

MOD_STR_TO_HIER: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("128APSK", (0, 3, 128)),
    ("64APSK", (0, 3, 64)),
    ("32APSK", (0, 3, 32)),
    ("16APSK", (0, 3, 16)),
    ("256QAM", (0, 2, 256)),
    ("128QAM", (0, 2, 128)),
    ("64QAM", (0, 2, 64)),
    ("32QAM", (0, 2, 32)),
    ("16QAM", (0, 2, 16)),
    ("4QAM", (0, 2, 4)),
    ("8PSK", (0, 1, 8)),
    ("16PSK", (0, 1, 16)),
    ("32PSK", (0, 1, 32)),
    ("OQPSK", (0, 1, 4)),
    ("QPSK", (0, 1, 4)),
    ("BPSK", (0, 1, 2)),
    ("2PSK", (0, 1, 2)),
    ("4PSK", (0, 1, 4)),
    ("4ASK", (0, 0, 4)),
    ("8ASK", (0, 0, 8)),
    ("2ASK", (0, 0, 2)),
    ("OOK", (0, 0, 2)),
    ("PAM4", (0, 0, 4)),
    ("PAM2", (0, 0, 2)),
    ("ASK", (0, 0, 2)),
    ("GMSK", (0, 4, 2)),
    ("CPFSK", (0, 4, 2)),
    ("GFSK", (0, 4, 2)),
    ("16FSK", (0, 4, 16)),
    ("8FSK", (0, 4, 8)),
    ("4FSK", (0, 4, 4)),
    ("2FSK", (0, 4, 2)),
    ("BFSK", (0, 4, 2)),
    ("FSK", (0, 4, 2)),
    ("MSK", (0, 4, 2)),
    ("AM-SSB-WC", (0, 5, 0)),
    ("AM-SSB-SC", (0, 5, 0)),
    ("AM-DSB-WC", (0, 5, 0)),
    ("AM-DSB-SC", (0, 5, 0)),
    ("FM", (0, 6, 0)),
    ("OFDM", (1, 7, 0)),
    ("LORA", (2, 8, 0)),
    ("CSS", (2, 8, 0)),
    ("CHIRP", (2, 8, 0)),
    ("FHSS", (3, 9, 0)),
)


def iq_spectral_summary(iq_2xL: np.ndarray) -> str:
    """Unbiased textbook-DSP textualization of a 2x1024 IQ segment for text LLMs."""
    i_v = iq_2xL[0].astype(np.float64)
    q_v = iq_2xL[1].astype(np.float64)
    z = i_v + 1j * q_v
    scale = max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-8)
    zn = z / scale
    amp = np.abs(zn)
    L = len(zn)

    # 1.Centered 256-pt Hann-windowed Welch PSD (50% overlap, normalized window energy)
    nfft = 256
    win = np.hanning(nfft)
    u_w = float(np.sum(win ** 2))
    psd = np.zeros(nfft, dtype=np.float64)
    cnt = 0
    for st in range(0, max(1, L - nfft + 1), nfft // 2):
        seg = zn[st : st + nfft]
        if len(seg) < nfft:
            continue
        sp = (np.abs(np.fft.fftshift(np.fft.fft(seg * win))) ** 2) / max(u_w, 1e-12)
        psd += sp
        cnt += 1
    psd /= max(cnt, 1)
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0))
    df = float(freqs[1] - freqs[0])

    # 5-bin smoothing for robust plateau & edge measurement
    ps = np.convolve(psd, np.ones(5, dtype=np.float64) / 5.0, mode="same")
    nf_15 = float(np.percentile(ps, 15))
    nf_20 = float(np.percentile(ps, 20))
    pk_i = int(np.argmax(ps))
    pk_val = float(ps[pk_i])
    pk_f = float(freqs[pk_i])

    if pk_val <= nf_20 * 1.25:
        fc_pass = 0.0
        bw_10db = float(np.clip(float(np.mean(ps >= nf_20 * 1.15)), 0.03, 0.50))
        bw_6db = bw_10db
    else:
        thr_10 = nf_20 + 0.16 * (pk_val - nf_20)
        left = pk_i
        while left > 0 and ps[left - 1] >= thr_10:
            left -= 1
        right = pk_i
        while right < nfft - 1 and ps[right + 1] >= thr_10:
            right += 1
        fc_pass = float(np.clip(0.5 * (freqs[left] + freqs[right]), -0.48, 0.48))
        bw_10db = float(np.clip((right - left + 1) * df, 0.015, 0.96))
        thr_6 = nf_15 + 0.25 * max(pk_val - nf_15, 1e-12)
        bw_6db = float(np.clip(float(np.mean(ps >= thr_6)), 0.015, 0.96))

    # Passband-to-noise-floor in-band SNR estimate (dB)
    mask_in = np.abs(freqs - fc_pass) <= max(0.45 * bw_6db, 0.045)
    p_in = float(np.mean(ps[mask_in])) if np.any(mask_in) else pk_val
    snr_lin = max((p_in - nf_20) / max(nf_20, 1e-12), 1e-3)
    est_snr_db = float(np.clip(10.0 * math.log10(snr_lin), -20.0, 35.0))

    # Spectral flatness & multi-lobe collision gap
    spec_flat = float(np.exp(np.mean(np.log(np.maximum(ps, 1e-12)))) / max(float(np.mean(ps)), 1e-12))
    thr_lobe = nf_20 + 0.25 * max(pk_val - nf_20, 1e-12)
    idx_above = np.flatnonzero(ps >= thr_lobe)
    bimod_gap = int(np.max(np.diff(idx_above))) if len(idx_above) >= 4 else 0

    # Top-5 raw PSD bins
    top_idx = np.argsort(-psd)[:5]
    p_ref = max(float(psd[top_idx[0]]), 1e-12)
    top_str = ",".join(f"{freqs[k]:+.3f}:{10.0*math.log10(max(psd[k]/p_ref, 1e-4)):.0f}dB" for k in top_idx)

    # 2. Cyclostationary squared-envelope spectrum |DFT(|z|^2 - mean(|z|^2))|
    sq = amp ** 2 - float(np.mean(amp ** 2))
    cyc_mag = np.abs(np.fft.rfft(sq))
    f_cyc = np.fft.rfftfreq(L, d=1.0)
    m_cyc = (f_cyc >= 0.02) & (f_cyc <= 0.48)
    cyc_sub = cyc_mag[m_cyc]
    f_sub = f_cyc[m_cyc]
    cyc_med = max(float(np.median(cyc_sub)), 1e-12)
    order_c = np.argsort(-cyc_sub)
    chosen_c = []
    for idx_c in order_c:
        if all(abs(int(idx_c) - prev) >= 8 for prev in chosen_c):
            chosen_c.append(int(idx_c))
        if len(chosen_c) == 3:
            break
    cyc_str = ",".join(
        f"{f_sub[c]:+.3f}:{20.0*math.log10(max(float(cyc_sub[c])/cyc_med, 1e-3)):+.1f}dB"
        for c in chosen_c
    )

    # 3. Fourth-order cumulants & M4/M2 fine CFO proxy
    m20 = complex(np.mean(zn ** 2))
    m40 = complex(np.mean(zn ** 4))
    c40_abs = float(abs(m40 - 3.0 * (m20 ** 2)))
    c42 = float(np.mean(amp ** 4) - abs(m20) ** 2 - 2.0)
    r1 = complex(np.sum(zn[1:] * np.conj(zn[:-1])))
    r4 = complex(np.sum((zn[1:] ** 4) * np.conj(zn[:-1] ** 4)))
    cfo_m4 = float(np.clip(0.5 * (math.atan2(r4.imag, r4.real) / (8.0 * math.pi) + math.atan2(r1.imag, r1.real) / (2.0 * math.pi)), -0.005, 0.005))

    iq_sample = ";".join(f"{zn[k].real:+.2f}{zn[k].imag:+.2f}j" for k in range(0, min(L, 256), 16))
    return (
        f"[IQ_SUMMARY] amp_std={float(np.std(amp)):.3f}; amp_p95={float(np.percentile(amp,95)):.2f}; "
        f"c40_abs={c40_abs:.2f}; c42={c42:+.2f}; fc_pass={fc_pass:+.3f}; bw_10db={bw_10db:.3f}; "
        f"bw_6db={bw_6db:.3f}; est_snr_db={est_snr_db:+.1f}; spec_flat={spec_flat:.3f}; "
        f"lobe_gap_bins={bimod_gap}; cfo_m4={cfo_m4:+.5f}; spec_pk={pk_f:+.3f}; "
        f"cyc_sym_peaks=[{cyc_str}]; top_bins=[{top_str}]; iq_decim16=[{iq_sample}]"
    )


def build_task_instruction(task_kind: str, fs_hz: float, fsk: int, clen: int, rms: float, include_text_iq: bool, iq_2xL: Optional[np.ndarray] = None) -> str:
    fs_s = f"{float(fs_hz) / 1e6:.4f}MHz" if (int(fsk) and float(fs_hz) > 0) else "UNKNOWN"
    phy = f"[PHY] fs={fs_s}; clk={int(fsk)}; N={int(clen)}; rms={float(rms):.4f}"
    iq_txt = ("\n" + iq_spectral_summary(iq_2xL)) if (include_text_iq and iq_2xL is not None) else ""
    if task_kind == "T1":
        body = (
            "[TASK] Classify the RF signal modulation hierarchy as strict JSON with keys: "
            '{"scheme": one of ["Single_Carrier","OFDM_MultiCarrier","CSS_ChirpSpread","FHSS_FreqHopping"], '
            '"family": one of ["ASK_OOK","PSK","QAM","APSK","FSK_CPM","AM","FM","OFDM_MC","CSS_CHIRP","FHSS_BURST"], '
            '"order": integer in [0,2,4,8,16,32,64,128,256] or "DEFERRED", '
            '"status": "IDENTIFIABLE_CLEAN" or "AMBIGUOUS_LOW_SNR_ORDER"}. Output JSON only.'
        )
    elif task_kind == "T3A":
        body = (
            "[TASK] Estimate physical parameters of this centered single-carrier signal (using cyc_sym_peaks/bw_6db for symbol rate, "
            "est_snr_db for in-band SNR, bw_10db/bw_6db ratio for roll-off, and cfo_m4 for fine CFO) as strict JSON with keys: "
            '{"sym_rate": float in [0.0,0.5], "snr_db": float in [-20,35], "rolloff": float in [0.0,1.0] or "NA", '
            '"cfo_fine": float in [-0.005,0.005]}. Output JSON only.'
        )
    elif task_kind == "T3B":
        body = (
            "[TASK] Estimate normalized off-center subband carrier offset fc_norm in [-0.25,0.25] and -10dB occupied bandwidth "
            "bw_norm in [0.0,0.5] (using fc_pass and bw_10db) as strict JSON: "
            '{"fc_norm": float, "bw_norm": float}. Output JSON only.'
        )
    elif task_kind == "T5":
        body = (
            "[TASK] Diagnose signal identifiability and spectral coexistence as strict JSON with key "
            '"adjudication" in ["IDENTIFIABLE_CLEAN","AMBIGUOUS_LOW_SNR_ORDER","CLOCK_UNKNOWN_NORM_ONLY",'
            '"COCHANNEL_COLLISION","THERMAL_NOISE_EMPTY"]. Output JSON only.'
        )
    else:
        raise ValueError(task_kind)
    return f"{phy}{iq_txt}\n{body}"


def _extract_json(text: str) -> Tuple[Dict, bool]:
    s = text.strip()
    i0, i1 = s.find("{"), s.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            obj = json.loads(s[i0 : i1 + 1])
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            pass
    return {}, False


def parse_t1_response(text: str) -> Tuple[int, int, int, bool, bool]:
    js, ok = _extract_json(text)
    pr_sch, pr_fam, pr_ord, pr_def = -1, -1, 0, False
    up = text.upper()
    if ok:
        s_v = str(js.get("scheme", "")).strip()
        f_v = str(js.get("family", "")).strip()
        o_v = js.get("order", 0)
        st_v = str(js.get("status", "")).strip()
        if s_v in SCH_MAP:
            pr_sch = SCH_MAP[s_v]
        if f_v in FAM_MAP:
            pr_fam = FAM_MAP[f_v]
        if str(o_v).upper() == "DEFERRED" or "AMBIGUOUS" in st_v.upper():
            pr_def = True
        try:
            pr_ord = ORD_MAP.get(int(o_v), 0)
        except Exception:
            pr_ord = 0
    if pr_fam < 0 or pr_sch < 0:
        clean_up = re.sub(r"[-_\s]", "", up)
        for token, (sc, fm, od) in MOD_STR_TO_HIER:
            if token.replace("-", "") in clean_up:
                if pr_sch < 0:
                    pr_sch = sc
                if pr_fam < 0:
                    pr_fam = fm
                if pr_ord == 0 and od > 0:
                    pr_ord = ORD_MAP.get(od, 0)
                break
        if pr_sch < 0:
            for s_name, s_id in SCH_MAP.items():
                if s_name.upper() in up:
                    pr_sch = s_id
                    break
        if pr_fam < 0:
            for f_name, f_id in FAM_MAP.items():
                if f_name.upper() in up:
                    pr_fam = f_id
                    break
    if ("AMBIGUOUS" in up or "DEFER" in up or "LOW_SNR" in up or "INSUFFICIENT" in up) and not pr_def:
        pr_def = True
    return pr_sch, pr_fam, pr_ord, pr_def, ok


def _parse_float(val, default: float, lo: float, hi: float) -> float:
    try:
        x = float(val)
        if math.isfinite(x):
            return float(np.clip(x, lo, hi))
    except Exception:
        pass
    return default


def parse_t3a_response(text: str) -> Tuple[float, float, float, float]:
    js, ok = _extract_json(text)
    sym, snr, rol, cfo = 0.20, 7.5, 0.35, 0.0
    if ok:
        sym = _parse_float(js.get("sym_rate"), sym, 0.0, 0.5)
        snr = _parse_float(js.get("snr_db"), snr, -20.0, 35.0)
        if str(js.get("rolloff", "")).upper() != "NA":
            rol = _parse_float(js.get("rolloff"), rol, 0.0, 1.0)
        cfo = _parse_float(js.get("cfo_fine"), cfo, -0.005, 0.005)
    else:
        m_sym = re.search(r"sym_rate[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_snr = re.search(r"snr(?:_db)?[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_rol = re.search(r"rolloff[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_cfo = re.search(r"cfo(?:_fine)?[\"']?\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)", text, re.I)
        if m_sym:
            sym = _parse_float(m_sym.group(1), sym, 0.0, 0.5)
        if m_snr:
            snr = _parse_float(m_snr.group(1), snr, -20.0, 35.0)
        if m_rol:
            rol = _parse_float(m_rol.group(1), rol, 0.0, 1.0)
        if m_cfo:
            cfo = _parse_float(m_cfo.group(1), cfo, -0.005, 0.005)
    return sym, snr, rol, cfo


def parse_t3b_response(text: str) -> Tuple[float, float]:
    js, ok = _extract_json(text)
    fc, bw = 0.0, 0.20
    if ok:
        fc = _parse_float(js.get("fc_norm"), fc, -0.25, 0.25)
        bw = _parse_float(js.get("bw_norm"), bw, 0.03, 0.46)
    else:
        m_fc = re.search(r"fc_norm[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        m_bw = re.search(r"bw_norm[\"']?\s*[:=]\s*([-+]?\d*\.?\d+)", text)
        if m_fc:
            fc = _parse_float(m_fc.group(1), fc, -0.25, 0.25)
        if m_bw:
            bw = _parse_float(m_bw.group(1), bw, 0.03, 0.46)
    return fc, bw


def parse_t5_response(text: str) -> Tuple[int, bool]:
    js, ok = _extract_json(text)
    av = str(js.get("adjudication", "")).strip() if ok else ""
    if av in ADJ_MAP:
        return ADJ_MAP[av], ok
    up = text.upper()
    for st_name, st_id in ADJ_MAP.items():
        if st_name in up:
            return st_id, ok
    if "COLLISION" in up or "INTERFER" in up or "CO-CHANNEL" in up or "COCHANNEL" in up:
        return 3, ok
    if "EMPTY" in up or "THERMAL" in up or "NOISE_ONLY" in up or "NO SIGNAL" in up:
        return 4, ok
    if "CLOCK" in up or "UNKNOWN" in up or "NORM_ONLY" in up:
        return 2, ok
    if "AMBIGUOUS" in up or "LOW_SNR" in up or "LOW SNR" in up:
        return 1, ok
    return 0, ok
