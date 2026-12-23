"""Symmetric seven-candidate physical prompt builders and query exporter for T3/T4."""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
from scipy import fft, signal

SEALED_ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SEALED_ROOT / "model/src"), str(SEALED_ROOT / "model/upstream/v4/src")]

import t4phy41 as tp
from frequency import recover, rho

SYM_UPPER_BY_REV = {"v2": 0.50, "v1_archived": 0.45}


def build_fair_t3a_prompt(iq_2x1024: np.ndarray, protocol_rev: str = "v2"):
    """Build unanchored T3 parameter-estimation prompt (`v2` sets sym_rate upper bound to physical 0.50;
    `v1_archived` reproduces the archived 150-item prompt bound 0.45)."""
    sym_hi = SYM_UPPER_BY_REV[protocol_rev]
    z = iq_2x1024[0].astype(np.float64) + 1j * iq_2x1024[1].astype(np.float64)
    z -= np.mean(z)
    zn = z / max(float(np.sqrt(np.mean(np.abs(z) ** 2))), 1e-8)
    amp = np.abs(zn)
    n_pts = len(zn)

    nfft = 256
    win = np.hanning(nfft)
    u_w = max(float(np.sum(win ** 2)), 1e-12)
    segs = [zn[s : s + nfft] * win for s in range(0, n_pts - nfft + 1, nfft // 2)]
    psd = np.mean([(np.abs(fft.fftshift(fft.fft(seg))) ** 2) / u_w for seg in segs], axis=0)
    freqs = fft.fftshift(fft.fftfreq(nfft, d=1.0))
    df = float(freqs[1] - freqs[0])
    ps = np.convolve(psd, np.ones(5, dtype=np.float64) / 5.0, mode="same")

    nf_20 = float(np.percentile(ps, 20))
    center_mask = np.abs(freqs) <= 0.26
    pk_i = int(np.where(center_mask, ps, -1.0).argmax())
    pk_val = float(ps[pk_i])

    def width_at(rel_frac: float) -> float:
        if pk_val <= nf_20 * 1.2:
            return 0.12
        thr = nf_20 + rel_frac * (pk_val - nf_20)
        l_i, r_i = pk_i, pk_i
        while l_i > 0 and ps[l_i - 1] >= thr and abs(freqs[l_i - 1]) <= 0.28:
            l_i -= 1
        while r_i < nfft - 1 and ps[r_i + 1] >= thr and abs(freqs[r_i + 1]) <= 0.28:
            r_i += 1
        return float(np.clip((r_i - l_i + 1) * df, 0.02, 0.48))

    bw_3db, bw_6db, bw_10db = width_at(0.50), width_at(0.25), width_at(0.10)
    mask_in = np.abs(freqs) <= max(0.5 * bw_6db, 0.04)
    p_in = float(np.mean(ps[mask_in])) if np.any(mask_in) else pk_val
    est_snr_db = float(np.clip(10.0 * math.log10(max((p_in - nf_20) / max(nf_20, 1e-12), 1e-3)), -15.0, 32.0))
    spec_flat = float(np.exp(np.mean(np.log(np.maximum(ps[center_mask], 1e-12)))) / max(float(np.mean(ps[center_mask])), 1e-12))

    sq = amp ** 2 - float(np.mean(amp ** 2))
    cyc_mag = np.abs(fft.rfft(sq * np.hanning(n_pts)))
    f_cyc = fft.rfftfreq(n_pts, d=1.0)
    m_cyc = (f_cyc >= 0.025) & (f_cyc <= sym_hi)
    cyc_sub, f_sub = cyc_mag[m_cyc], f_cyc[m_cyc]
    cyc_med = max(float(np.median(cyc_sub)), 1e-12)
    chosen_c = []
    for idx_c in np.argsort(-cyc_sub):
        if all(abs(int(idx_c) - prev) >= 8 for prev in chosen_c):
            chosen_c.append(int(idx_c))
        if len(chosen_c) == 3:
            break
    cyc_str = ", ".join(f"{f_sub[c]:.4f} ({20.0*math.log10(max(float(cyc_sub[c])/cyc_med, 1e-3)):+.1f}dB)" for c in chosen_c)
    top_cyc_rate = float(f_sub[chosen_c[0]]) if chosen_c else bw_3db

    m20, m40 = complex(np.mean(zn ** 2)), complex(np.mean(zn ** 4))
    c40_abs = float(abs(m40 - 3.0 * (m20 ** 2)))
    c42 = float(np.mean(amp ** 4) - abs(m20) ** 2 - 2.0)

    taps = signal.firwin(65, min(0.46, max(0.06, 0.75 * bw_10db)), window=("kaiser", 5.0))
    zb = signal.filtfilt(taps, [1.0], zn)
    zb /= max(float(np.sqrt(np.mean(np.abs(zb) ** 2))), 1e-8)

    r1 = complex(np.mean(zb[1:] * np.conj(zb[:-1])))
    cfo_lag1 = float(np.clip(math.atan2(r1.imag, r1.real) / (2.0 * math.pi), -0.005, 0.005))

    n_fine = 16384
    ff = fft.fftfreq(n_fine)
    cfo_m, coh_m = {}, {}
    for m_ord in (2, 4):
        use_f = np.abs(ff) <= 0.005 * m_ord
        pm = np.abs(fft.fft((zb / (np.abs(zb) + 1e-9)) ** m_ord, n=n_fine)) ** 2
        ji = int(np.where(use_f, pm, 0.0).argmax())
        pk_m, med_m = float(pm[ji]), float(np.median(pm[use_f])) + 1e-12
        dp = 0.5 * (pm[(ji + 1) % n_fine] - pm[(ji - 1) % n_fine]) / max(2.0 * pk_m - pm[(ji - 1) % n_fine] - pm[(ji + 1) % n_fine], 1e-12)
        cfo_m[m_ord] = float(np.clip((ff[ji] + np.clip(dp, -0.5, 0.5) / n_fine) / m_ord, -0.005, 0.005))
        coh_m[m_ord] = float(10.0 * math.log10(max(pk_m / med_m, 1.0)))

    rule_roll = float(np.clip((bw_10db / max(top_cyc_rate, 0.03)) - 1.0, 0.05, 0.95))
    cands_cfo = [(coh_m[4], cfo_m[4]), (coh_m[2], cfo_m[2])]
    best_coh, best_cfo = max(cands_cfo, key=lambda x: x[0])
    rule_cfo = best_cfo if best_coh >= 9.0 else 0.0

    prompt = (
        f"[BLIND_IQ_DESCRIPTORS] N=1024; fs=UNKNOWN; unit_rms=1.000\n"
        f"- Envelope & Cumulants: amp_std={float(np.std(amp)):.3f}; amp_p95={float(np.percentile(amp,95)):.2f}; "
        f"|C40|={c40_abs:.3f}; C42={c42:+.3f}\n"
        f"- Centered Welch Passband: bw_3dB={bw_3db:.4f}; bw_6dB={bw_6db:.4f}; bw_10dB={bw_10db:.4f}; "
        f"psd_snr_est={est_snr_db:+.2f}dB; spectral_flatness={spec_flat:.3f}\n"
        f"- Top-3 Cyclostationary Baud-Rate Peaks (cycles/sample): [{cyc_str}]\n"
        f"- In-Band Carrier Phase Proxies (cycles/sample): lag1_cfo={cfo_lag1:+.5f} (|r1|={abs(r1):.3f}); "
        f"m2_line_cfo={cfo_m[2]:+.5f} (peak_snr={coh_m[2]:.1f}dB); "
        f"m4_line_cfo={cfo_m[4]:+.5f} (peak_snr={coh_m[4]:.1f}dB)\n"
        f"[TASK] Estimate the 4 physical parameters of this blind single-carrier signal: normalized symbol rate "
        f"`sym_rate` in [0.02, {sym_hi:.2f}], in-band `snr_db` in [-15.0, 32.0], pulse-shaping `rolloff` in [0.0, 1.0] "
        f"(or \"NA\" if constant-envelope/unshaped), and fine carrier frequency offset `cfo_fine` in [-0.005, 0.005]. "
        f"Synthesize all spectral, cyclostationary, cumulant, and phase-line confidence cues rather than copying a single noisy proxy. "
        f"Output strict JSON only: {{\"sym_rate\": float, \"snr_db\": float, \"rolloff\": float or \"NA\", \"cfo_fine\": float}}."
    )
    return prompt, {"sym_rate": top_cyc_rate, "snr_db": est_snr_db, "rolloff": rule_roll, "cfo_fine": rule_cfo}


def build_fair_t3b_7cand_prompt(iq_2x1024: np.ndarray):
    z0, cand = tp.initial(iq_2x1024[None].astype(np.float32))
    u, c = z0[0], cand[0]
    f_box, bw_rc, r_rc, al_rc = float(u[0]), float(u[1]), float(u[2]), float(u[3])
    snr_top_bg_db = float(10.0 * u[6] / math.log(10.0))

    zc = iq_2x1024[0].astype(np.float64) + 1j * iq_2x1024[1].astype(np.float64)
    zc -= np.mean(zc)
    zc /= max(float(np.sqrt(np.mean(np.abs(zc) ** 2))), 1e-8)
    amp = np.abs(zc)
    m20, m40 = complex(np.mean(zc ** 2)), complex(np.mean(zc ** 4))
    c40_abs = float(abs(m40 - 3.0 * (m20 ** 2)))
    c42 = float(np.mean(amp ** 4) - abs(m20) ** 2 - 2.0)

    z_derot = (zc * np.exp(-2j * np.pi * f_box * np.arange(1024)))[None]
    line_info = {}
    for m_ord, c_idx in ((2, 4), (4, 5), (8, 6)):
        _, l_stats = tp.line(z_derot, m_ord, np.array([bw_rc]))
        line_info[m_ord] = (
            float(c[c_idx]),
            float(10.0 * l_stats[0, 3] / math.log(10.0)),
            float(10.0 * l_stats[0, 2] / math.log(10.0)),
        )

    win = np.hanning(256)
    psd = np.mean([np.abs(fft.fftshift(fft.fft(zc[i : i + 256] * win))) ** 2 for i in range(0, 769, 128)], axis=0)
    ps = np.convolve(psd, np.ones(5) / 5.0, mode="same")
    nf, pk = float(np.percentile(ps, 20)), float(np.max(ps))
    bw_10db = float(np.clip(np.mean(ps >= nf + 0.16 * max(pk - nf, 1e-12)), 0.03, 0.48))
    bw_6db = float(np.clip(np.mean(ps >= nf + 0.25 * max(pk - nf, 1e-12)), 0.03, 0.48))

    prompt = (
        f"[BLIND_SUBBAND_7CANDIDATES] N=1024; fs=UNKNOWN; unit_rms=1.000\n"
        f"- Spectral & Envelope Context: passband_snr_est={snr_top_bg_db:+.1f}dB; amp_std={float(np.std(amp)):.3f}; "
        f"|C40|={c40_abs:.3f}; C42={c42:+.3f}\n"
        f"- Bandwidth Estimates (cycles/sample): rc_profile_bw={bw_rc:.4f} (est_rate={r_rc:.4f}, est_rolloff={al_rc:.2f}); "
        f"welch_bw_6dB={bw_6db:.4f}; welch_bw_10dB={bw_10db:.4f}\n"
        f"- Same 7 First-Pass Physical Carrier Candidates (cycles/sample in [-0.25, +0.25]):\n"
        f"  c0_psd_shape  = {float(c[0]):+.5f}  (raised-cosine PSD profile fit center)\n"
        f"  c1_sym_axis   = {float(c[1]):+.5f}  (passband spectral symmetry axis)\n"
        f"  c2_centroid   = {float(c[2]):+.5f}  (in-band spectral power centroid)\n"
        f"  c3_dc_origin  = {float(c[3]):+.5f}  (zero-IF origin)\n"
        f"  c4_m2_line    = {line_info[2][0]:+.5f}  (z^2 nonlinear carrier line: peak_to_bg={line_info[2][1]:+.1f}dB, margin_over_2nd={line_info[2][2]:+.1f}dB)\n"
        f"  c5_m4_line    = {line_info[4][0]:+.5f}  (z^4 nonlinear carrier line: peak_to_bg={line_info[4][1]:+.1f}dB, margin_over_2nd={line_info[4][2]:+.1f}dB)\n"
        f"  c6_m8_line    = {line_info[8][0]:+.5f}  (z^8 nonlinear carrier line: peak_to_bg={line_info[8][1]:+.1f}dB, margin_over_2nd={line_info[8][2]:+.1f}dB)\n"
        f"[TASK] Determine the normalized subband carrier frequency `fc_norm` in [-0.25, 0.25] and occupied filter bandwidth "
        f"`bw_norm` in [0.03, 0.48] to coherently demodulate this 1024-sample window. "
        f"Evaluate all 7 candidates: M-th power harmonic lines (c4_m2 for BPSK/ASK, c5_m4 for QPSK/QAM, c6_m8 for 8PSK) provide "
        f"exact phase-coherent sub-bin lock when their peak_to_bg and margin_over_2nd are strong, whereas c0_psd_shape/c1_sym_axis "
        f"are safer when all nonlinear lines have weak margins due to noise or spurs. "
        f"Output strict JSON only: {{\"fc_norm\": float, \"bw_norm\": float}}."
    )
    best_m = max((2, 4, 8), key=lambda k: line_info[k][2])
    fc_line = line_info[best_m][0] if line_info[best_m][2] >= 3.5 else float(c[0])
    return prompt, {"fc_norm": float(c[0]), "bw_norm": bw_rc}, {"fc_norm": fc_line, "bw_norm": bw_rc}


def export_inference_queries_only(panel_jsonl: Path, out_queries_jsonl: Path, domain: str) -> int:
    assert domain in ("archival", "b210"), domain
    recs = [json.loads(s) for s in panel_jsonl.read_text(encoding="utf-8").splitlines() if s.strip()]
    items = [
        {"routing_id": f"{domain}:{r['task']}:{r['qid']}", "domain": domain, "task": str(r["task"]), "qid": str(r["qid"]), "prompt": str(r["prompt"])}
        for r in recs
    ]
    assert len({x["routing_id"] for x in items}) == len(items)
    out_queries_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_queries_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    return len(items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-jsonl", type=Path, required=True)
    ap.add_argument("--domain", choices=["archival", "b210"], required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    args = ap.parse_args()
    n = export_inference_queries_only(args.panel_jsonl, args.out_jsonl, args.domain)
    print(f"Exported {n} queries ({args.domain}) -> {args.out_jsonl}")
