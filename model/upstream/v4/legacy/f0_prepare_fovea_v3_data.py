"""Phase F0 v3: Metadata-Invariant, Class-Balanced and Hardware-Robust SFT / GRPO Data Builder.

Fixes diagnosed in D0 (metadata shortcut learning):
  1. Every SFT trajectory and GRPO prompt receives class-independent randomized metadata (sampling rate, clock flag,
     burst length, pre-normalization RMS). The clock flag keeps its definitional role only for CLOCK_UNKNOWN_NORM_ONLY.
     Each v2 trajectory is emitted K=2 times with independent metadata draws.
  2. Coexistence (T5) supervision is rebalanced to ~9k waveforms per state and diversified across sources:
       - IDENTIFIABLE_CLEAN    : real clean bursts + high-SNR hierarchy waveforms (narrowband single-carrier included)
       - CLOCK_UNKNOWN_NORM_ONLY: real + high-SNR hierarchy waveforms (clock flag = 0)
       - AMBIGUOUS_LOW_SNR_ORDER: real low-SNR high-order + high-order waveforms re-noised to SNR in [-6, 0] dB
       - COCHANNEL_COLLISION   : real hardware collisions + physically synthesized two-emitter superpositions
                                 (random power ratio, frequency offset and partial packet overlap)
       - THERMAL_NOISE_EMPTY   : real noise windows + band-shaped complex Gaussian noise (optional DC spur)
  3. Hierarchy (T1) and clean-type coexistence records are flagged for on-the-fly RF front-end impairment augmentation.
"""
import argparse
import json
import math
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fovea_v2_config import ADJUDICATION_STATES, V2_RUN, atomic_json, format_phy_prompt, randomize_meta, task_body_of

T5_BODY = "Adjudicate physical identifiability and coexistence state of this RF observation."
K_META = 2
T5_TARGET = 9000


def unit(z):
    return z / max(math.sqrt(float(np.mean(np.abs(z) ** 2))), 1e-12)


def to_c(iq):
    return iq[0].astype(np.float64) + 1j * iq[1].astype(np.float64)


def to_iq(z, dtype):
    return np.stack([z.real, z.imag], 0).astype(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()
    t0 = time.time()
    run_dir = Path(args.run_dir)
    cache = run_dir / "cache"
    vp = run_dir / "val_panels"
    coord = run_dir / "coord"
    for d in (cache, vp, coord):
        d.mkdir(parents=True, exist_ok=True)
    done_p = coord / "f0_v3_data_ready.json"
    if done_p.is_file():
        print("[SKIP] F0 v3 data already built", flush=True)
        return

    for fn in ("task1_hierarchy_panel.npz", "task2_lora_rff_panel.npz", "task2_dronerfb_rff_panel.npz",
               "task2_dronerfb_zoom4_panel.npz", "task2_fovea_rff_val_pairs.jsonl", "task3_4_param_recovery_panel.npz",
               "task5_adjudication_panel.npz", "zoom4_rff_metrics.json"):
        if (V2_RUN / "val_panels" / fn).is_file() and not (vp / fn).is_file():
            shutil.copy2(V2_RUN / "val_panels" / fn, vp / fn)

    rng = np.random.default_rng(20261717)
    pool = np.load(V2_RUN / "cache/fovea_iq_pool.npy")
    cond = np.load(V2_RUN / "cache/fovea_iq_cond.npy")
    dt = pool.dtype
    n_base = len(pool)
    print(f"[F0 v3] base pool {pool.shape} {dt}", flush=True)
    rms_all = np.concatenate([
        np.sqrt(np.mean(np.sum(pool[i:i + 8192].astype(np.float32) ** 2, axis=1), axis=1))
        for i in range(0, n_base, 8192)
    ])

    v2 = [json.loads(ln) for ln in open(V2_RUN / "cache/fovea_sft_trajectories.jsonl", encoding="utf-8") if ln.strip()]
    # Hierarchy-labelled waveforms (from the v2 T1 trajectories) with an empirical in-band SNR estimate
    sch_names = ("Single_Carrier", "OFDM_MultiCarrier", "CSS_ChirpSpread", "FHSS_FreqHopping")
    t1_meta = {}
    for r in v2:
        if r["task"].startswith("T1_"):
            try:
                js = json.loads(r["turn1_ans"].split("</think>", 1)[-1])
                o = js.get("order", 0)
                o = 16 if str(o).upper() == "DEFERRED" else int(o)
                t1_meta[int(r["iq_idx_1"])] = (sch_names.index(js["scheme"]), o)
            except Exception:
                continue
    t1_w = np.array(sorted(t1_meta), dtype=np.int64)
    t1_sch = np.array([t1_meta[w][0] for w in t1_w])
    t1_ord = np.array([t1_meta[w][1] for w in t1_w])
    win = np.hanning(256)
    wn = float(np.sum(win ** 2))
    t1_snr = np.zeros(len(t1_w), dtype=np.float32)
    for i in range(0, len(t1_w), 2048):
        x = pool[t1_w[i:i + 2048]].astype(np.float32)
        z = x[:, 0] + 1j * x[:, 1]
        segs = np.stack([z[:, s:s + 256] * win for s in range(0, z.shape[1] - 255, 64)], 1)
        pw = np.mean(np.abs(np.fft.fft(segs, axis=-1)) ** 2, axis=1) / wn
        ps = np.sort(pw, axis=-1)
        n0 = np.maximum(ps[:, 20:60].mean(-1), 1e-6)
        sg = np.maximum(ps[:, 215:252].mean(-1) - n0, 1e-5)
        t1_snr[i:i + 2048] = np.clip(10 * np.log10(sg / n0) - 4.5, -20, 32)
    d1_agree = float(len(t1_w))
    print(f"[F0 v3] hierarchy-labelled waveforms: {len(t1_w)} (empirical SNR median {np.median(t1_snr):.1f} dB)", flush=True)

    # ---- T5 think tags & existing T5 waveforms per state ----
    think_tag = {}
    t5_real = defaultdict(list)
    tag_cnt = defaultdict(Counter)
    for r in v2:
        if r["task"] == "T5_NEURAL_ADJUD":
            pre, js = r["turn1_ans"].split("</think>", 1)
            st = json.loads(js)["adjudication"]
            tag_cnt[st][pre + "</think>"] += 1
            t5_real[st].append(int(r["iq_idx_1"]))
    for st in ADJUDICATION_STATES:
        think_tag[st] = tag_cnt[st].most_common(1)[0][0]
    print("[F0 v3] think tags:", think_tag, {k: len(v) for k, v in t5_real.items()}, flush=True)

    # ---- candidate hierarchy-waveform sets (exclude waveforms already used as T5 supervision) ----
    t5_used = set(int(x) for v in t5_real.values() for x in v)
    keep = np.array([int(w) not in t5_used for w in t1_w])
    hi = t1_w[keep & (t1_snr >= 20.0)].copy()
    hi_sc_hiord = t1_w[keep & (t1_snr >= 18.0) & (t1_sch == 0) & (t1_ord >= 16)]
    low_real = t1_w[keep & (t1_snr <= 0.0) & (t1_sch == 0) & (t1_ord >= 16)]
    rng.shuffle(hi)
    hi = hi[: 2 * T5_TARGET]
    half = len(hi) // 2
    clean_extra, clock_extra = hi[:half], hi[half:]
    print(f"[F0 v3] hierarchy hi-SNR={len(hi)} hiord-hiSNR={len(hi_sc_hiord)} lowSNR-hiord={len(low_real)}", flush=True)
    assert len(hi) > 1000 and len(hi_sc_hiord) > 100, "insufficient high-SNR hierarchy waveforms"

    synth_iq, synth_lab = [], []

    def add_synth(z, ref_rms, lab):
        synth_iq.append(to_iq(unit(z) * ref_rms, dt))
        synth_lab.append(lab)

    # Low-SNR re-noising
    n_low_syn = max(0, T5_TARGET - len(t5_real["AMBIGUOUS_LOW_SNR_ORDER"]) - len(low_real))
    for k in range(n_low_syn):
        w = int(hi_sc_hiord[k % len(hi_sc_hiord)])
        z = unit(to_c(pool[w].astype(np.float32)))
        snr = rng.uniform(-6.0, 0.0)
        nz = (rng.normal(size=z.shape) + 1j * rng.normal(size=z.shape)) * math.sqrt(10 ** (-snr / 10.0) / 2.0)
        add_synth(z + nz, rms_all[w], "AMBIGUOUS_LOW_SNR_ORDER")

    # Two-emitter collisions
    clean_srcs = np.concatenate([hi, np.array(t5_real["IDENTIFIABLE_CLEAN"], dtype=np.int64)])
    n_coll_syn = max(0, T5_TARGET - len(t5_real["COCHANNEL_COLLISION"]))
    L = pool.shape[2]
    n_ax = np.arange(L)
    for k in range(n_coll_syn):
        wa, wb = (int(x) for x in rng.choice(clean_srcs, 2, replace=False))
        a = unit(to_c(pool[wa].astype(np.float32))) * np.exp(1j * 2 * math.pi * rng.uniform(-0.15, 0.15) * n_ax)
        b = unit(to_c(pool[wb].astype(np.float32))) * 10 ** (rng.uniform(-8.0, 3.0) / 20.0)
        dfb = rng.uniform(-0.05, 0.05) if rng.random() < 0.3 else rng.choice([-1, 1]) * rng.uniform(0.05, 0.35)
        b = b * np.exp(1j * 2 * math.pi * dfb * n_ax)
        if rng.random() < 0.6:
            seg = int(L * rng.uniform(0.25, 0.85))
            st = int(rng.integers(0, L - seg + 1))
            g = np.zeros(L)
            g[st:st + seg] = 1.0
            g = np.convolve(g, np.ones(16) / 16.0, mode="same")
            b = b * g
        snr = rng.uniform(8.0, 30.0)
        nz = (rng.normal(size=L) + 1j * rng.normal(size=L)) * math.sqrt(10 ** (-snr / 10.0) / 2.0)
        add_synth(a + b + nz, rms_all[wa], "COCHANNEL_COLLISION")

    # Band-shaped thermal noise
    n_noise_syn = max(0, T5_TARGET - len(t5_real["THERMAL_NOISE_EMPTY"]))
    noise_rms_ref = rms_all[np.array(t5_real["THERMAL_NOISE_EMPTY"], dtype=np.int64)] if t5_real["THERMAL_NOISE_EMPTY"] else np.array([0.01])
    for k in range(n_noise_syn):
        z = rng.normal(size=L + 128) + 1j * rng.normal(size=L + 128)
        cut = rng.uniform(0.25, 0.5)
        m = np.arange(129) - 64
        h = 2 * cut * np.sinc(2 * cut * m) * np.kaiser(129, 5.0)
        z = np.convolve(z, h / h.sum(), mode="valid")[:L]
        z = unit(z)
        if rng.random() < 0.35:
            z = z + complex(rng.normal(0, 0.15), rng.normal(0, 0.15))
        add_synth(z, float(rng.choice(noise_rms_ref)), "THERMAL_NOISE_EMPTY")

    synth_iq = np.stack(synth_iq, 0) if synth_iq else np.zeros((0, 2, L), dt)
    new_pool = np.concatenate([pool, synth_iq], 0)
    syn_w = np.arange(n_base, n_base + len(synth_iq))
    new_cond = np.concatenate([cond, np.tile(np.array([[0.0, 0.0, 1024.0, 0.05]], dtype=cond.dtype), (len(synth_iq), 1))], 0)
    np.save(cache / "fovea_iq_pool.npy", new_pool)
    np.save(cache / "fovea_iq_cond.npy", new_cond)
    print(f"[F0 v3] new pool {new_pool.shape}, synth={Counter(synth_lab)} ({time.time()-t0:.0f}s)", flush=True)

    # ---- T5 waveform lists per state (balanced) ----
    syn_lab = np.array(synth_lab)
    t5_w = {
        "IDENTIFIABLE_CLEAN": list(t5_real["IDENTIFIABLE_CLEAN"]) + [int(x) for x in clean_extra],
        "CLOCK_UNKNOWN_NORM_ONLY": list(rng.permutation(t5_real["CLOCK_UNKNOWN_NORM_ONLY"])[: max(0, T5_TARGET - len(clock_extra))]) + [int(x) for x in clock_extra],
        "AMBIGUOUS_LOW_SNR_ORDER": list(t5_real["AMBIGUOUS_LOW_SNR_ORDER"]) + [int(x) for x in low_real] + [int(x) for x in syn_w[syn_lab == "AMBIGUOUS_LOW_SNR_ORDER"]],
        "COCHANNEL_COLLISION": list(t5_real["COCHANNEL_COLLISION"]) + [int(x) for x in syn_w[syn_lab == "COCHANNEL_COLLISION"]],
        "THERMAL_NOISE_EMPTY": list(t5_real["THERMAL_NOISE_EMPTY"]) + [int(x) for x in syn_w[syn_lab == "THERMAL_NOISE_EMPTY"]],
    }
    for st in t5_w:
        lst = [int(x) for x in t5_w[st]]
        rng.shuffle(lst)
        t5_w[st] = lst[: int(T5_TARGET * 1.25)]
    print("[F0 v3] T5 waveforms per state:", {k: len(v) for k, v in t5_w.items()}, flush=True)

    def meta_for(task, state=None):
        if task == "T5":
            return randomize_meta(rng, clock_unknown=(state == "CLOCK_UNKNOWN_NORM_ONLY"))
        return randomize_meta(rng, clock_unknown=None)

    out = []
    cnt = Counter()
    for r in v2:
        if r["task"] == "T5_NEURAL_ADJUD":
            continue
        body = task_body_of(r["prompt"])
        for _ in range(K_META):
            fs, fsk, clen, rms = meta_for("other")
            rr = dict(r)
            rr["prompt"] = format_phy_prompt(fs, fsk, clen, rms, body)
            rr["cond1"] = [fs, float(fsk), float(clen), rms]
            rr["aug"] = 1 if r["task"].startswith("T1_") else 0
            out.append(rr)
            cnt[r["task"]] += 1
    for st, ws in t5_w.items():
        for w in ws:
            for _ in range(K_META):
                fs, fsk, clen, rms = meta_for("T5", st)
                out.append({
                    "task": "T5_NEURAL_ADJUD", "iq_idx_1": int(w), "iq_idx_2": -1,
                    "prompt": format_phy_prompt(fs, fsk, clen, rms, T5_BODY),
                    "turn1_ans": think_tag[st] + json.dumps({"adjudication": st}, separators=(",", ":")),
                    "obs_text": "", "turn2_ans": "",
                    "cond1": [fs, float(fsk), float(clen), rms],
                    "aug": 1 if st in ("IDENTIFIABLE_CLEAN", "CLOCK_UNKNOWN_NORM_ONLY", "AMBIGUOUS_LOW_SNR_ORDER") else 0,
                    "t5_state": st,
                })
                cnt[f"T5:{st}"] += 1
    rng.shuffle(out)
    with open(cache / "fovea_sft_trajectories.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- GRPO pool ----
    g2 = [json.loads(ln) for ln in open(V2_RUN / "cache/grpo_prompt_pool.jsonl", encoding="utf-8") if ln.strip()]
    gp = []
    for it in g2:
        if it["task_group"] == "T5_ADJUD":
            continue
        fs, fsk, clen, rms = meta_for("other")
        ii = dict(it)
        ii["prompt"] = format_phy_prompt(fs, fsk, clen, rms, task_body_of(it["prompt"]))
        ii["cond1"] = [fs, float(fsk), float(clen), rms]
        ii["aug"] = 1 if it["task_group"] == "T1_BAYES_HIER" else 0
        gp.append(ii)
    for st, ws in t5_w.items():
        for w in rng.choice(ws, size=480, replace=len(ws) < 480):
            fs, fsk, clen, rms = meta_for("T5", st)
            gp.append({"task_group": "T5_ADJUD", "iq_idx_1": int(w), "prompt": format_phy_prompt(fs, fsk, clen, rms, T5_BODY),
                       "live_fovea_obs": "", "truth": {"adjudication": st}, "cond1": [fs, float(fsk), float(clen), rms],
                       "aug": 1 if st in ("IDENTIFIABLE_CLEAN", "CLOCK_UNKNOWN_NORM_ONLY", "AMBIGUOUS_LOW_SNR_ORDER") else 0})
    rng.shuffle(gp)
    with open(cache / "grpo_prompt_pool.jsonl", "w", encoding="utf-8") as f:
        for it in gp:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    doc = {"n_pool": int(len(new_pool)), "n_synth": int(len(synth_iq)), "synth_counts": dict(Counter(synth_lab)),
           "n_sft": len(out), "sft_counts": dict(cnt), "n_grpo": len(gp),
           "grpo_counts": dict(Counter(x["task_group"] for x in gp)), "d1_alignment": round(d1_agree, 4),
           "t5_waveforms_per_state": {k: len(v) for k, v in t5_w.items()}, "k_meta": K_META,
           "elapsed_sec": round(time.time() - t0, 1)}
    atomic_json(done_p, doc)
    print("[F0 v3] COMPLETE", json.dumps(doc, indent=1), flush=True)


if __name__ == "__main__":
    main()
