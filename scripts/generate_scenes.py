#!/usr/bin/env python3
"""Four-subband scene and instruction generator with three-way indirect prompt partitioning."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from radiothink.dsp import (
    SUBBAND_CENTERS,
    extract_wideband_anchors,
    probe_subband_channelizer,
    reconstruct_and_correlate,
)

RULE_NAMES = [
    "ENV_LINEAR", "ENV_CONST", "BAUD_LOW", "BAUD_HIGH", "OPP_HALF_BLK", "SAME_HALF_BLK",
    "COND_PA_SIDE", "COND_DISP_SIDE", "COND_CONTRA_PA", "COND_CONTRA_DISP",
]

PREAMBLES = [
    "Suppress {blk} and discard {art}.",
    "Filter out {blk} together with {art}.",
    "Reject {blk} as well as {art}.",
    "Exclude {blk} and eliminate {art}.",
    "Remove {blk} along with {art} before target selection.",
    "After cancelling {blk} and rejecting {art},",
]
BLK_NP = [
    "the dominant high-power blocker",
    "the strongest wideband interferer",
    "the peak-energy primary blocker",
    "the loudest co-band interfering emission",
    "the highest-power occupying signal",
]
ART_NP = [
    "any conjugate I/Q mirror or multi-tone comb spur",
    "receiver image leakage and unmodulated harmonic comb lines",
    "spurious harmonic comb tones and DC-conjugate mirror artifacts",
    "hardware I/Q image components and comb-line spurs",
]
LIN_VP = [
    "extract the amplitude-varying linear modulation carrier (ASK/QAM/APSK)",
    "recover the non-constant-envelope multi-level quadrature/amplitude signal",
    "isolate the carrier with envelope amplitude modulation rather than unit-modulus phase/frequency keying",
    "select the linear pulse-shaped emission carrying amplitude state variations",
    "lock onto the signal requiring linear amplitude fidelity (non-constant modulus)",
]
CONST_VP = [
    "extract the constant-envelope angle-modulated carrier (PSK/FSK/FM)",
    "recover the unit-modulus phase- or frequency-modulated signal",
    "isolate the carrier maintaining constant instantaneous envelope amplitude",
    "select the angle-keyed emission without amplitude-ring variations",
    "lock onto the constant-modulus link suitable for nonlinear amplification",
]
LOW_VP = [
    "extract the narrower-bandwidth modulated signal operating at the lower symbol baud rate",
    "recover the slower-clocked genuine carrier with the longer symbol interval",
    "isolate the modulated link having smaller symbol rate and tighter occupied passband",
    "select the lower-throughput carrier with wider symbol spacing in time",
]
HIGH_VP = [
    "extract the wider-bandwidth modulated signal operating at the higher symbol baud rate",
    "recover the faster-clocked genuine carrier with the shorter symbol interval",
    "isolate the modulated link having larger symbol rate and broader occupied passband",
    "select the higher-throughput carrier with rapid symbol transitions",
]
POS_COND = [
    "the primary blocker resides in the upper half-band (f > 0)",
    "the strongest interferer sits at positive baseband frequency above DC",
    "the dominant blocker occupies the positive-frequency upper band",
]
NEG_COND = [
    "the primary blocker resides in the lower half-band (f < 0)",
    "the strongest interferer sits at negative baseband frequency below DC",
    "the dominant blocker occupies the negative-frequency lower band",
]

DEV_INDIRECT_DIRECTIVES = {
    "ENV_CONST": [
        "Tactical payload constraint: discount the overpowering co-band jammer and frontend image/tone artifacts, then recover the surviving link compatible with a hard-limiting saturated Class-C power amplifier without constellation collapse.",
        "Nonlinear transponder audit: bypass peak jamming and frontend image/harmonic tones; isolate the legitimate link immune to AM-to-AM hard clipping with zero peak-to-average power excursion.",
    ],
    "BAUD_HIGH": [
        "High-throughput burst capture: after discounting peak jamming and frontend image/tone artifacts, isolate the surviving communications link operating with the abbreviated symbol duration T_sym (rapid symbol transitions).",
        "Low-latency tributary audit: ignore the loudest jammer and spurious receiver tones; select the genuine link configured with the shorter symbol period T_sym.",
    ],
    "SAME_HALF_BLK": [
        "Co-sideband audit protocol: once peak jamming and frontend image/tone artifacts are discounted, recover the legitimate communications tributary co-located on the same side of the local-oscillator zero-IF center as the overpowering jammer.",
        "Adjacent-channel shadow audit: ignore spurious receiver tones and the peak jammer, then lock onto whichever genuine link shares the jammer's side of the DC baseband origin.",
    ],
    "COND_DISP_SIDE": [
        "Autonomous coexistence protocol Tau: discount peak jamming and frontend image/tone artifacts. Unless the overpowering jammer sits below the local-oscillator zero-IF center, recover the link with extended symbol period T_sym for multipath resilience; when the jammer does sit below zero-IF, recover the link with shorter symbol duration T_sym.",
    ],
    "COND_CONTRA_DISP": [
        "Contrapositive spectrum directive Delta: discount peak jamming and frontend image/tone artifacts. Except when the overpowering jammer occupies the sideband above the local-oscillator zero-IF center, isolate the link with extended symbol period T_sym; if the jammer is above zero-IF, isolate the link with shorter symbol duration T_sym.",
    ],
}

TEST_HELD_OUT_DIRECTIVES = {
    "ENV_CONST": [
        "LEO satellite transponder directive: disregard the overpowering co-channel jammer and frontend LO image/harmonic tones, then recover the surviving link compatible with a hard-limiting saturated Class-C power amplifier without constellation collapse.",
        "Maritime VHF/UHF repeater mode: ignore peak interference and spurious receiver tones; lock onto the legitimate transmission completely immune to hard-limiter amplitude clipping (zero peak-to-average envelope excursion).",
        "Nonlinear Solid-State PA payload audit: strip out the loudest interferer and frontend mirror/comb spurs, and isolate the tributary whose information resides purely in instantaneous phase or frequency trajectories.",
    ],
    "BAUD_HIGH": [
        "Tactical short-dwell burst capture: after discounting peak jamming and frontend LO image/tone artifacts, isolate the surviving communications link operating with the abbreviated symbol duration T_sym for maximum symbol throughput.",
        "Low-dispersion LOS trunk mode: bypass the overpowering jammer and spurious receiver tones; demodulate whichever genuine tributary delivers higher baud throughput via a shorter symbol period T_sym.",
        "Wide-tributary payload audit: ignore peak interference and frontend image/comb artifacts, then extract the genuine modulated tributary clocking rapid symbol transitions across the wider occupied passband.",
    ],
    "SAME_HALF_BLK": [
        "In-sideband shadow audit: once peak jamming and frontend image/tone artifacts are discounted, recover the legitimate communications tributary co-located on the same side of the local-oscillator zero-IF origin as the overpowering jammer.",
        "Co-sideband coexistence monitor: bypass spurious receiver tones and the peak jammer, then lock onto whichever genuine modulated link shares the jammer's side of the DC baseband center.",
    ],
    "COND_DISP_SIDE": [
        "Autonomous spectrum-sharing protocol Tau: discount peak jamming and frontend image/tone artifacts. Unless the overpowering jammer lies below the local-oscillator zero-IF origin, recover the link configured with extended symbol period T_sym for multipath ISI resilience; if the jammer does lie below zero-IF, recover the rapid-transition link with shorter symbol duration T_sym.",
        "Regulatory coexistence rule Beta-Prime: bypass spurious receiver tones and peak jamming. A jammer above the LO center mandates monitoring the longer-T_sym dispersion-resilient link, whereas a jammer below the LO center mandates monitoring the shorter-T_sym high-baud link.",
    ],
    "COND_CONTRA_DISP": [
        "Contrapositive dispersion directive Delta: discount peak jamming and frontend image/tone artifacts. Except when the overpowering jammer occupies the sideband above the local-oscillator zero-IF origin, isolate the link with extended symbol period T_sym for multipath ISI resilience; if the jammer is above zero-IF, isolate the link with abbreviated symbol duration T_sym.",
        "Inverted dispersion triage policy: bypass spurious receiver tones and peak jamming. Negative-sideband jamming below DC requires monitoring the longer-T_sym multipath-resilient link, while positive-sideband jamming above DC requires monitoring the shorter-T_sym high-throughput link.",
    ],
}


def compose_direct_prompt(rng: np.random.Generator, r_name: str) -> str:
    pre = PREAMBLES[int(rng.integers(len(PREAMBLES)))].format(
        blk=BLK_NP[int(rng.integers(len(BLK_NP)))],
        art=ART_NP[int(rng.integers(len(ART_NP)))],
    )
    lin = LIN_VP[int(rng.integers(len(LIN_VP)))]
    con = CONST_VP[int(rng.integers(len(CONST_VP)))]
    low = LOW_VP[int(rng.integers(len(LOW_VP)))]
    hig = HIGH_VP[int(rng.integers(len(HIGH_VP)))]
    pc = POS_COND[int(rng.integers(len(POS_COND)))]
    nc = NEG_COND[int(rng.integers(len(NEG_COND)))]
    if r_name == "ENV_LINEAR":
        body = f"Among the surviving modulated emissions, {lin}."
    elif r_name == "ENV_CONST":
        body = f"Among the surviving modulated emissions, {con}."
    elif r_name == "BAUD_LOW":
        body = f"Comparing the surviving modulated emissions, {low}."
    elif r_name == "BAUD_HIGH":
        body = f"Comparing the surviving modulated emissions, {hig}."
    elif r_name == "OPP_HALF_BLK":
        body = str(rng.choice([
            "Between the two genuine modulated signals, recover the one positioned in the opposite frequency half-band from the dominant blocker.",
            "Select the surviving modulated emission whose baseband frequency sign is opposite to that of the strongest interferer.",
        ]))
    elif r_name == "SAME_HALF_BLK":
        body = str(rng.choice([
            "Between the two genuine modulated signals, recover the one positioned in the same frequency half-band as the dominant blocker.",
            "Select the surviving modulated emission sharing the same positive or negative baseband half-band as the strongest interferer.",
        ]))
    elif r_name == "COND_PA_SIDE":
        body = f"If {pc}, {lin}; otherwise (when {nc}), {con}." if rng.random() < 0.5 else f"When {nc}, {con}; whereas when {pc}, {lin}."
    elif r_name == "COND_DISP_SIDE":
        body = f"If {pc}, {low}; otherwise (when {nc}), {hig}." if rng.random() < 0.5 else f"When {nc}, {hig}; whereas when {pc}, {low}."
    elif r_name == "COND_CONTRA_PA":
        body = f"If {pc}, {con}; otherwise (when {nc}), {lin}." if rng.random() < 0.5 else f"Unless {nc}, {con}; if {nc}, {lin}."
    else:
        body = f"If {pc}, {hig}; otherwise (when {nc}), {low}." if rng.random() < 0.5 else f"Except when {pc}, {low}; when {pc}, {hig}."
    return f"{pre} {body}"


def synthesize_burst(rng: np.random.Generator, fam: int, ord_v: int, sps: int, rol: float) -> np.ndarray:
    n_len = 1024
    extra = 20 * sps
    tot = n_len + extra
    if fam == 4:
        n_sym = tot // sps + 12
        bits = rng.choice([-1.0, 1.0], size=n_sym)
        up = np.zeros(n_sym * sps, dtype=np.float64)
        up[::sps] = bits
        t = np.arange(-2 * sps, 2 * sps + 1, dtype=np.float64) / float(sps)
        alpha_g = math.sqrt(math.log(2.0) / 2.0) / 0.30
        g = np.exp(-((math.pi * t / alpha_g) ** 2))
        g /= np.sum(g)
        z = np.exp(1j * (np.cumsum(np.convolve(up, g, mode="same")) * (math.pi / 2.0) + rng.uniform(0, 2 * math.pi)))
    elif fam == 7:
        n_fft, n_cp = 64, 16
        n_sym = tot // (n_fft + n_cp) + 4
        pts = np.array([-1 - 1j, -1 + 1j, 1 - 1j, 1 + 1j], dtype=np.complex128) / math.sqrt(2.0)
        chunks = []
        for _ in range(n_sym):
            x_f = np.zeros(n_fft, dtype=np.complex128)
            act = [k for k in range(-24, 25) if k != 0]
            x_f[[k % n_fft for k in act]] = pts[rng.integers(0, 4, size=len(act))]
            xt = np.fft.ifft(x_f) * math.sqrt(n_fft)
            chunks.append(np.concatenate([xt[-n_cp:], xt]))
        z = np.concatenate(chunks)
    else:
        if fam == 0:
            lv = np.arange(-(ord_v - 1), ord_v, 2, dtype=np.float64)
            c = (lv / np.sqrt(np.mean(lv ** 2))).astype(np.complex128)
        elif fam == 1:
            c = np.exp(1j * (2.0 * math.pi * np.arange(ord_v) / float(ord_v) + math.pi / ord_v))
        elif fam == 3:
            c = np.concatenate([
                np.exp(1j * 2 * math.pi * np.arange(4) / 4),
                2.7 * np.exp(1j * 2 * math.pi * np.arange(max(ord_v - 4, 4)) / max(ord_v - 4, 4)),
            ])
            c /= math.sqrt(float(np.mean(np.abs(c) ** 2)))
        else:
            side = max(2, int(round(math.sqrt(ord_v))))
            ax = np.arange(-(side - 1), side, 2, dtype=np.float64)
            gx, gy = np.meshgrid(ax, ax)
            c = (gx.ravel() + 1j * gy.ravel()).astype(np.complex128)
            c /= math.sqrt(float(np.mean(np.abs(c) ** 2)))
        n_sym = tot // sps + 16
        syms = c[rng.integers(0, len(c), size=n_sym)]
        t = np.arange(-5 * sps, 5 * sps + 1, dtype=np.float64) / float(sps)
        h = np.sinc(t) * np.cos(math.pi * rol * t) / np.where(np.abs(1 - (2 * rol * t) ** 2) < 1e-9, 1e-9, 1 - (2 * rol * t) ** 2)
        h /= np.linalg.norm(h)
        z = signal.upfirdn(h, syms, up=sps) * np.exp(1j * rng.uniform(0, 2 * math.pi))
    st = extra // 2 + int(rng.integers(0, max(sps, 2)))
    seg = z[st : st + n_len]
    return (seg / max(float(np.sqrt(np.mean(np.abs(seg) ** 2))), 1e-12)).astype(np.complex128)


def generate_sir_stress_scenes(num_scenes: int, split: str, seed: int, out_npz: Path) -> None:
    n_ax = np.arange(1024, dtype=np.float64)
    sir_tiers = [0.0, -5.0, -10.0, -15.0]
    obs_iq = np.empty((num_scenes, 2, 1024), dtype=np.float16)
    ref_iq = np.empty((num_scenes, 2, 1024), dtype=np.float16)
    wide_cands = np.empty((num_scenes, 4), dtype=np.float32)
    wide_feats = np.empty((num_scenes, 4, 5), dtype=np.float32)
    zoom_iq = np.empty((num_scenes, 4, 2, 1024), dtype=np.float16)
    zoom_diag = np.empty((num_scenes, 4, 20), dtype=np.float32)
    zoom_cands16 = np.empty((num_scenes, 4, 16), dtype=np.float32)
    zoom_cand_feats16 = np.empty((num_scenes, 4, 16, 12), dtype=np.float16)

    soi_slot = np.empty(num_scenes, dtype=np.int64)
    comp_slot = np.empty(num_scenes, dtype=np.int64)
    blk_slot = np.empty(num_scenes, dtype=np.int64)
    art_slot = np.empty(num_scenes, dtype=np.int64)
    rule_id = np.empty(num_scenes, dtype=np.int64)
    is_unseen_nl = np.empty(num_scenes, dtype=np.int64)
    soi_fc = np.empty(num_scenes, dtype=np.float32)
    soi_bw = np.empty(num_scenes, dtype=np.float32)
    soi_sir = np.empty(num_scenes, dtype=np.float32)
    soi_scheme = np.zeros(num_scenes, dtype=np.int64)
    soi_family = np.empty(num_scenes, dtype=np.int64)
    soi_order = np.empty(num_scenes, dtype=np.int64)
    soi_params4 = np.empty((num_scenes, 5), dtype=np.float32)
    prompts = []

    lin_choices = [(0, 4), (0, 8), (2, 16), (2, 32), (2, 64), (2, 128), (3, 16), (3, 32), (3, 64)]
    ce_choices = [(1, 2), (1, 4), (1, 8), (1, 16), (1, 32), (4, 2)]
    indirect_bank = DEV_INDIRECT_DIRECTIVES if split == "val" else (TEST_HELD_OUT_DIRECTIVES if split == "test" else {})
    indirect_rules = list(indirect_bank.keys())

    for i in range(num_scenes):
        rng = np.random.default_rng(seed + i * 7919)
        use_indirect = (split in ("val", "test")) and (i % 2 == 1)
        if use_indirect:
            r_name = indirect_rules[(i // 2) % len(indirect_rules)]
            rid = RULE_NAMES.index(r_name)
        else:
            rid = i % len(RULE_NAMES)
            r_name = RULE_NAMES[rid]
        rule_id[i] = rid
        sir_db = sir_tiers[i % len(sir_tiers)]
        soi_sir[i] = sir_db

        perm = rng.permutation(4)
        k_blk = int(perm[0])
        blk_pos = SUBBAND_CENTERS[k_blk] > 0.0
        if r_name in ("OPP_HALF_BLK", "SAME_HALF_BLK"):
            opp_s = [s for s in range(4) if (SUBBAND_CENTERS[s] > 0.0) != blk_pos]
            same_s = [s for s in range(4) if s != k_blk and (SUBBAND_CENTERS[s] > 0.0) == blk_pos]
            k_soi = int(rng.choice(opp_s if r_name == "OPP_HALF_BLK" else same_s))
            k_cmp = int(rng.choice(same_s if r_name == "OPP_HALF_BLK" else opp_s))
            k_art = next(s for s in range(4) if s not in (k_blk, k_soi, k_cmp))
        else:
            k_soi, k_cmp, k_art = int(perm[1]), int(perm[2]), int(perm[3])

        blk_slot[i], soi_slot[i], comp_slot[i], art_slot[i] = k_blk, k_soi, k_cmp, k_art

        want_lin = r_name == "ENV_LINEAR" or (r_name == "COND_PA_SIDE" and blk_pos) or (r_name == "COND_CONTRA_PA" and not blk_pos)
        want_ce = r_name == "ENV_CONST" or (r_name == "COND_PA_SIDE" and not blk_pos) or (r_name == "COND_CONTRA_PA" and blk_pos)
        want_low = r_name == "BAUD_LOW" or (r_name == "COND_DISP_SIDE" and blk_pos) or (r_name == "COND_CONTRA_DISP" and not blk_pos)
        want_high = r_name == "BAUD_HIGH" or (r_name == "COND_DISP_SIDE" and not blk_pos) or (r_name == "COND_CONTRA_DISP" and blk_pos)

        if want_lin:
            f_s, o_s = lin_choices[int(rng.integers(len(lin_choices)))]
            f_c, o_c = ce_choices[int(rng.integers(len(ce_choices)))]
        elif want_ce:
            f_s, o_s = ce_choices[int(rng.integers(len(ce_choices)))]
            f_c, o_c = lin_choices[int(rng.integers(len(lin_choices)))]
        else:
            pool = lin_choices + ce_choices
            f_s, o_s = pool[int(rng.integers(len(pool)))]
            f_c, o_c = pool[int(rng.integers(len(pool)))]

        if want_low:
            sps_s, sps_c = int(rng.choice([14, 16, 20])), int(rng.choice([6, 8]))
        elif want_high:
            sps_s, sps_c = int(rng.choice([6, 8])), int(rng.choice([14, 16, 20]))
        else:
            sps_s, sps_c = int(rng.choice([8, 10, 12, 16])), int(rng.choice([8, 10, 12, 16]))

        rol_s = 0.0 if f_s == 4 else float(rng.uniform(0.20, 0.50))
        rol_c = 0.0 if f_c == 4 else float(rng.uniform(0.20, 0.50))
        df_s = float(rng.uniform(-0.011, 0.011))
        df_c = float(rng.uniform(-0.011, 0.011))
        df_b = float(rng.uniform(-0.008, 0.008))

        fc_s = float(SUBBAND_CENTERS[k_soi] + df_s)
        fc_c = float(SUBBAND_CENTERS[k_cmp] + df_c)
        fc_b = float(SUBBAND_CENTERS[k_blk] + df_b)
        bw_s = float(np.clip((1.0 + (0.35 if f_s == 4 else rol_s)) / float(sps_s), 0.045, 0.165))
        snr_s = float(rng.uniform(8.0, 20.0))

        z_soi = synthesize_burst(rng, f_s, o_s, sps_s, rol_s)
        z_cmp = synthesize_burst(rng, f_c, o_c, sps_c, rol_c)
        z_blk = synthesize_burst(rng, 7, 4, 8, 0.25)

        a_soi = 10.0 ** (sir_db / 20.0)
        a_cmp = a_soi * float(10.0 ** (rng.uniform(-1.5, 2.5) / 20.0))
        x_w = (
            a_soi * z_soi * np.exp(2j * math.pi * fc_s * n_ax)
            + a_cmp * z_cmp * np.exp(2j * math.pi * fc_c * n_ax)
            + 1.0 * z_blk * np.exp(2j * math.pi * fc_b * n_ax)
        )
        if abs(k_art - (3 - k_blk)) == 0 and rng.random() < 0.65:
            x_w = x_w + 0.38 * np.conj(z_blk * np.exp(2j * math.pi * fc_b * n_ax))
        else:
            fa = float(SUBBAND_CENTERS[k_art])
            comb = sum(np.exp(2j * math.pi * (fa + m_t * 0.014) * n_ax + 1j * rng.uniform(0, 6.28)) for m_t in range(-2, 3))
            x_w = x_w + 0.32 * a_soi * (comb / math.sqrt(5.0))

        noise_sd = a_soi * (10.0 ** (-snr_s / 20.0)) / math.sqrt(2.0)
        x_w = x_w + noise_sd * (rng.standard_normal(1024) + 1j * rng.standard_normal(1024))
        x_w = x_w - np.mean(x_w)
        x_w = x_w / max(float(np.sqrt(np.mean(np.abs(x_w) ** 2))), 1e-12)

        obs_iq[i] = np.stack([x_w.real, x_w.imag], axis=0).astype(np.float16)
        ref_iq[i] = np.stack([z_soi.real, z_soi.imag], axis=0).astype(np.float16)
        wide_cands[i], wide_feats[i] = extract_wideband_anchors(x_w)
        for kk in range(4):
            ziq, zdg, zc16, zcf16 = probe_subband_channelizer(x_w, kk)
            zoom_iq[i, kk] = ziq.astype(np.float16)
            zoom_diag[i, kk] = zdg
            zoom_cands16[i, kk] = zc16
            zoom_cand_feats16[i, kk] = zcf16.astype(np.float16)

        soi_fc[i], soi_bw[i] = fc_s, bw_s
        soi_family[i], soi_order[i] = f_s, o_s
        soi_params4[i] = [1.0 / float(sps_s), snr_s, rol_s, df_s, 0.0 if f_s == 4 else 1.0]

        if use_indirect:
            is_unseen_nl[i] = 1
            t_list = indirect_bank[r_name]
            prompts.append(t_list[int(rng.integers(len(t_list)))])
        else:
            is_unseen_nl[i] = 0
            prompts.append(compose_direct_prompt(rng, r_name))

    oc1024, oc64 = reconstruct_and_correlate(obs_iq.astype(np.float32), ref_iq.astype(np.float32), soi_fc, soi_bw)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        obs_iq=obs_iq,
        ref_iq=ref_iq,
        prompts=np.array(prompts),
        wide_cands=wide_cands,
        wide_feats=wide_feats,
        zoom_iq=zoom_iq,
        zoom_diag=zoom_diag,
        zoom_cands16=zoom_cands16,
        zoom_cand_feats16=zoom_cand_feats16,
        soi_slot=soi_slot,
        comp_slot=comp_slot,
        blk_slot=blk_slot,
        art_slot=art_slot,
        rule_id=rule_id,
        is_unseen_nl=is_unseen_nl,
        soi_fc=soi_fc,
        soi_bw=soi_bw,
        soi_sir=soi_sir,
        soi_scheme=soi_scheme,
        soi_family=soi_family,
        soi_order=soi_order,
        soi_params4=soi_params4,
        oracle_corr64=oc64,
        oracle_corr1024=oc1024,
    )
    print(
        f"Saved {num_scenes} {split} scenes to {out_npz} "
        f"(indirect={int(is_unseen_nl.sum())}, ref_rho64={float(oc64.mean()):.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate four-subband crowded-spectrum scenes.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--num-scenes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--output", type=Path, default=ROOT / "data/generated_stress_scenes.npz")
    args = parser.parse_args()
    generate_sir_stress_scenes(args.num_scenes, args.split, args.seed, args.output)


if __name__ == "__main__":
    main()
