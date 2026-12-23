"""Construct calibrated mixed-source single-carrier T4 (1,200 windows: 74 RadioML-derived + 1,126 RRC-generated)
and virtual SDR receiver T3/T4 (4,096 windows across 64 virtual front ends each) panels."""
import argparse, hashlib, json, math, sys
from pathlib import Path
import numpy as np
from scipy.signal import upfirdn

REPO = Path(__file__).resolve().parents[3]
PUBLISHED_RML_COUNT = 74
DEFAULT_BASE = Path("./workspace_data/RadioThink_Full_v1")
ARCH_SNR_BINS = ((-2.5, 1.0), (13.5, 19.5), (19.5, 29.0))


def fp16_key(arr: np.ndarray) -> bytes:
    u = np.array(arr, dtype="<f2", copy=True)
    u[u == 0] = 0
    return hashlib.sha256(u.tobytes()).digest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_c(z: np.ndarray) -> np.ndarray:
    return z / np.maximum(np.sqrt(np.mean(np.abs(z) ** 2, axis=-1, keepdims=True)), 1e-12)


def pulse_rc(u: np.ndarray, a: float) -> np.ndarray:
    t = 4.0 * a * u
    with np.errstate(invalid="ignore", divide="ignore"):
        p = ((1.0 - a) * np.sinc((1.0 - a) * u) + 4.0 * a / np.pi * np.cos(np.pi * (1.0 + a) * u)) / (1.0 - t * t)
    sing = a / np.sqrt(2.0) * ((1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * a)) + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * a)))
    return np.where(np.abs(np.abs(t) - 1.0) < 1e-6, sing, p)


def _qam(r, m, n):
    pts = (2 * r.integers(0, m, n) - m + 1) + 1j * (2 * r.integers(0, m, n) - m + 1)
    return pts / math.sqrt(2.0 * (m * m - 1.0) / 3.0)


def _apsk16(r, n):
    j = r.integers(0, 16, n)
    return np.where(j < 4, np.exp(2j * np.pi * (j + 0.5) / 4.0), 2.75 * np.exp(2j * np.pi * (j - 4) / 12.0))


CONSTELLATIONS_T3 = (
    lambda r, n: np.exp(2j * np.pi * (r.integers(0, 2, n) + 0.5) / 2.0),
    lambda r, n: np.exp(2j * np.pi * (r.integers(0, 4, n) + 0.5) / 4.0),
    lambda r, n: np.exp(2j * np.pi * (r.integers(0, 8, n) + 0.5) / 8.0),
    lambda r, n: _qam(r, 4, n),
    _apsk16,
    lambda r, n: _qam(r, 8, n),
)


def make_virtual_sdr_t3_device(dev_id: int, v_seed: int):
    r = np.random.default_rng(np.random.SeedSequence([v_seed + dev_id, 3]))
    regime = dev_id // 16
    n = 4096
    t = np.arange(n, dtype=np.float64)
    f = np.fft.fftfreq(n)
    im = r.uniform(0.005, 0.024) * np.exp(2j * np.pi * r.random())
    dc = r.uniform(0.002, 0.015) * np.exp(2j * np.pi * r.random())
    tau = r.uniform(0.4, 2.5)
    h = (r.uniform(0.03, 0.11) if regime in (1, 3) else 0.0) * np.exp(2j * np.pi * r.random())
    resp = 1.0 + h * np.exp(-2j * np.pi * f * tau)
    ripple = np.exp(0.05 * np.cos(2.0 * np.pi * f * r.uniform(0.8, 2.0) + r.random() * 6.283))
    pa_knee = r.uniform(2.4, 4.2) if regime == 3 else 12.0

    out, labels, details = [], [], []
    for _ in range(64):
        rate = float(r.uniform(0.065, 0.235))
        alpha = float(r.uniform(0.12, 0.78))
        bw = rate * (1.0 + alpha)
        lo_s, hi_s = (-4.5, 0.5) if r.random() < 0.15 else (7.5, 25.5)
        snr = float(r.uniform(lo_s, hi_s))
        fc = float(r.uniform(-0.00135, 0.00135))
        k = int(r.integers(0, 5))
        grid = t * rate + r.random() + 14.0
        idx = grid.astype(np.int32)[:, None] + np.arange(-10, 11)[None, :]
        syms = CONSTELLATIONS_T3[k](r, int(grid[-1]) + 16)
        s = norm_c((syms[idx] * pulse_rc(grid[:, None] - idx, alpha)).sum(1))
        desired = norm_c(np.fft.ifft(np.fft.fft(s) * resp)) if regime in (1, 3) else s
        jitter = r.uniform(0.00015, 0.00050) * np.cumsum(r.standard_normal(n))
        mixed = desired * np.exp(1j * (jitter + 2.0 * np.pi * fc * t + r.random() * 2.0 * np.pi))
        if regime == 3:
            mixed = norm_c(mixed / ((1.0 + (np.abs(mixed) / pa_knee) ** 4) ** 0.25))
        w = (r.standard_normal(n) + 1j * r.standard_normal(n)) / math.sqrt(2.0)
        ps = ripple if regime in (1, 2, 3) else np.ones(n)
        noise = np.fft.ifft(np.fft.fft(w) * ps)
        measured = float(np.mean((ps ** 2) * (np.abs(f - fc) <= 0.5 * bw)))
        noise /= math.sqrt(max(measured, 1e-6) * (10.0 ** (snr / 10.0)))
        x = mixed + noise
        if regime == 2:
            spur_f = (-0.34 if fc >= 0 else 0.34) + r.uniform(-0.05, 0.05)
            x += np.exp(2j * np.pi * (spur_f * t + r.random())) * r.uniform(0.07, 0.22)
        x = x + np.conj(x) * im + dc * math.sqrt(float(np.mean(np.abs(x) ** 2)))
        u = norm_c(x.reshape(-1, 1024))
        out.append(np.stack([u.real, u.imag], axis=1).astype("f4"))
        labels.append([rate, snr, alpha, fc, 1.0])
        details.append([k, regime, dev_id])
    return np.asarray(out, "f4"), np.asarray(labels, "f4"), np.asarray(details, "i4")


def load_radioml_pool(vp_dir: Path, n_ax: np.ndarray):
    from frequency import recover
    from simulator import rms

    path = vp_dir / "task1_hierarchy_panel.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Use --public-only for the two virtual panels and RRC subset.")
    d1 = np.load(path, allow_pickle=False)
    rml_pool = []
    ff = np.fft.fftfreq(32768)
    u4 = np.abs(ff) < 0.06
    for fam, ordv, bw0 in [(1, 4, 0.16875), (2, 16, 0.16875), (2, 64, 0.16875)]:
        mask = (d1["role"] == 1) & (d1["source_id"] == "radioml") & (d1["family_id"] == fam) & (d1["order_val"] == ordv) & (d1["snr_db"] >= 26.0)
        for idx_s, w in enumerate(d1["iq"][mask]):
            z = (w[0].astype(np.float64) + 1j * w[1].astype(np.float64))
            z -= z.mean()
            p4 = np.abs(np.fft.fft((z / (np.abs(z) + 1e-9)) ** 4, n=32768)) ** 2
            j = int(np.where(u4, p4, 0.0).argmax())
            pk, bg = float(p4[j]), float(np.median(p4[u4])) + 1e-12
            if pk / bg >= 18.0:
                dp = 0.5 * (p4[(j + 1) % 32768] - p4[(j - 1) % 32768]) / max(2.0 * pk - p4[(j - 1) % 32768] - p4[(j + 1) % 32768], 1e-12)
                f_res = float((ff[j] + np.clip(dp, -0.5, 0.5) / 32768) / 4.0)
                z0 = z * np.exp(-2j * np.pi * f_res * n_ax)
                rec0 = recover(np.stack([z0.real, z0.imag], 0)[None].astype("f4"), np.array([0.0]), np.array([bw0]))[0]
                zr = rec0[0].astype(np.float64) + 1j * rec0[1].astype(np.float64)
                rml_pool.append((zr / rms(zr), bw0, 300000 + fam * 10000 + ordv * 100 + idx_s, 1.0e6))
    d1.close()
    return rml_pool


def build_all_panels(rt41: Path, rt4: Path, vp_dir: Path, out_dir: Path,
                     skip_overlap_check: bool = False, public_only: bool = False) -> dict:
    if not __debug__:
        raise RuntimeError("Run the benchmark builder without -O or PYTHONOPTIMIZE")
    out_dir.mkdir(parents=True, exist_ok=True)
    if public_only and any(out_dir.iterdir()):
        raise FileExistsError("Choose an empty --output-dir for the public subset")
    sys.path[:0] = [str(rt41 / "src"), str(rt4 / "src"), str(rt4 / "legacy")]
    from simulator import rrc, symbols, cn, rms, L

    n_ax = np.arange(1024, dtype=np.float64)
    rml_pool = [] if public_only else load_radioml_pool(vp_dir, n_ax)
    population = PUBLISHED_RML_COUNT if public_only else len(rml_pool)
    arch_t4_seed = 2026122355
    rng_a = np.random.default_rng(arch_t4_seed)
    rml_sel = rng_a.choice(population, size=min(240, population), replace=False)

    arch_ref = np.empty((1200, 2, 1024), dtype=np.float32)
    arch_cor = np.empty((1200, 2, 1024), dtype=np.float32)
    arch_fc, arch_bw, arch_fs, arch_snr = (np.empty(1200, dtype=np.float32) for _ in range(4))
    arch_grp = np.empty(1200, dtype=np.int64)
    mod_choices = (1, 2, 3, 3, 3, 4, 5, 5)

    for i in range(1200):
        if public_only and i < len(rml_sel):
            # The released run used 74 upstream references, all with the same bandwidth.
            # Draw their channel parameters to keep the RNG aligned. No waveform is substituted.
            zr, bw_i = None, 0.16875
        elif i < len(rml_sel):
            zr, bw_i, grp_i, fs_i = rml_pool[int(rml_sel[i])]
        else:
            k = mod_choices[(i - len(rml_sel)) % len(mod_choices)]
            ratio = float(rng_a.uniform(0.072, 0.205))
            roll = float(rng_a.uniform(0.20, 0.56))
            bw_i = ratio * (1.0 + roll)
            t = (n_ax * ratio + 11.0 + rng_a.random()) * L
            wave = upfirdn(rrc(roll), symbols(rng_a, k, int(t[-1] / L) + 16), up=L)
            j = t.astype(int)
            zr = wave[j] * (1.0 - t + j) + wave[j + 1] * (t - j)
            zr /= rms(zr)
            grp_i, fs_i = 400000 + (i // 2), float(rng_a.choice([1.0e6, 1.5e6, 2.0e6]))

        max_fc = max(0.06, min(0.205, 0.42 - 0.55 * bw_i))
        fc_i = float(rng_a.choice([-1.0, 1.0]) * rng_a.uniform(0.055, max_fc))
        lo_s, hi_s = ARCH_SNR_BINS[int(np.searchsorted((0.05, 0.45), rng_a.random()))]
        snr_db = float(rng_a.uniform(lo_s, hi_s))
        phase = np.exp(1j * (2.0 * np.pi * fc_i * n_ax + np.cumsum(rng_a.normal(0.0, 0.00008, 1024))))
        noise = cn(rng_a, 1024) * (10.0 ** (-snr_db / 20.0))
        tone = None
        if rng_a.random() < 0.42:
            end = (0.36 if fc_i < 0 else -0.36) + rng_a.uniform(-0.035, 0.035)
            tone = np.exp(2j * np.pi * end * n_ax) * rng_a.uniform(0.14, 0.34)
        if zr is None:
            continue
        zc = zr * phase + noise
        if tone is not None:
            zc = zc + tone
        zc /= rms(zc)
        arch_ref[i] = np.stack([zr.real, zr.imag], 0).astype("f4")
        arch_cor[i] = np.stack([zc.real, zc.imag], 0).astype("f4")
        arch_fc[i], arch_bw[i], arch_fs[i], arch_grp[i], arch_snr[i] = fc_i, bw_i, fs_i, grp_i, snr_db

    perm = rng_a.permutation(1200)
    if public_only:
        # Drop every unavailable reference before accessing any panel array.
        row_id = np.flatnonzero(perm >= len(rml_sel))
        perm = perm[row_id]
    arch_ref, arch_cor = arch_ref[perm], arch_cor[perm]
    arch_fc, arch_bw, arch_fs, arch_grp, arch_snr = (a[perm] for a in (arch_fc, arch_bw, arch_fs, arch_grp, arch_snr))

    vsdr_t3_seed = 2026122388
    rows3 = [make_virtual_sdr_t3_device(d, vsdr_t3_seed) for d in range(64)]
    x3, y3, det3 = (np.concatenate([r[i] for r in rows3]) for i in range(3))

    vsdr_t4_seed = 2026122399
    x4_l, y4_l, det4_l, ref4_l = [], [], [], []
    f_ax = np.fft.fftfreq(1024)
    for dev_id in range(64):
        r = np.random.default_rng(np.random.SeedSequence([vsdr_t4_seed + dev_id, 4]))
        regime = dev_id // 16
        im = r.uniform(0.006, 0.022) * np.exp(2j * np.pi * r.random())
        dc = r.uniform(0.002, 0.014) * np.exp(2j * np.pi * r.random())
        tau = r.uniform(0.4, 2.2)
        h = (r.uniform(0.025, 0.085) if regime in (1, 3) else 0.0) * np.exp(2j * np.pi * r.random())
        resp = 1.0 + h * np.exp(-2j * np.pi * f_ax * tau)
        pa_knee = r.uniform(2.6, 4.2) if regime == 3 else 12.0
        for b_i in range(64):
            k = mod_choices[(dev_id + b_i) % len(mod_choices)]
            ratio = float(r.uniform(0.072, 0.205))
            roll = float(r.uniform(0.18, 0.58))
            bw = ratio * (1.0 + roll)
            t = (n_ax * ratio + 11.0 + r.random()) * L
            wave = upfirdn(rrc(roll), symbols(r, k, int(t[-1] / L) + 16), up=L)
            j = t.astype(int)
            s = (wave[j] * (1.0 - t + j) + wave[j + 1] * (t - j))
            s /= rms(s)
            desired = np.fft.ifft(np.fft.fft(s) * resp) if regime in (1, 3) else s
            desired /= rms(desired)
            fc = float(r.choice([-1.0, 1.0]) * r.uniform(0.055, max(0.06, min(0.205, 0.42 - 0.55 * bw))))
            v = desired * np.exp(1j * (2.0 * np.pi * fc * n_ax + np.cumsum(r.normal(0.0, r.uniform(0.00012, 0.00038), 1024)) + r.random() * 2.0 * np.pi))
            if regime == 3:
                v = v / ((1.0 + (np.abs(v) / pa_knee) ** 4) ** 0.25)
                v /= rms(v)
            lo_s, hi_s = (-3.5, 0.8) if r.random() < 0.08 else (12.5, 26.5)
            # Match the archived RNG stream. Draw the SNR before the noise samples.
            snr_db = float(r.uniform(lo_s, hi_s))
            v = v + cn(r, 1024) * (10.0 ** (-snr_db / 20.0))
            if regime in (2, 3) or r.random() < 0.38:
                spur_f = (0.35 if fc < 0 else -0.35) + r.uniform(-0.04, 0.04)
                v = v + np.exp(2j * np.pi * (spur_f * n_ax + r.random())) * r.uniform(0.14, 0.35)
            v = (v + np.conj(v) * im + dc * rms(v))
            v /= rms(v)
            x4_l.append(np.stack([v.real, v.imag], 0).astype("f4"))
            ref4_l.append(np.stack([s.real, s.imag], 0).astype("f4"))
            y4_l.append([fc, bw])
            det4_l.append([k, regime, dev_id])

    x4, ref4, y4, det4 = np.asarray(x4_l, "f4"), np.asarray(ref4_l, "f4"), np.asarray(y4_l, "f4"), np.asarray(det4_l, "i4")

    overlap_checked = False
    if not skip_overlap_check and (rt4 / "stage/t4/train_input.npz").is_file():
        t4_keys = {fp16_key(w) for arr in (arch_cor, arch_ref, x4, ref4) for w in arr}
        for split in ("train", "dev"):
            assert not any(fp16_key(w) in t4_keys for w in np.load(rt4 / f"stage/t4/{split}_input.npz")["iq"])
            assert not any(fp16_key(w) in t4_keys for w in np.load(rt4 / f"stage/t4/{split}_targets.npz")["ref"])
        t3_keys = {fp16_key(w) for blk in x3 for w in blk}
        for tag in ("source_train", "source_dev", "sim_train", "sim_dev", "stress_train", "stress_dev"):
            p = rt4 / f"stage/iq/{tag}.npy"
            if p.is_file():
                assert not any(fp16_key(w) in t3_keys for blk in np.load(p, mmap_mode="r") for w in blk.reshape(-1, 2, 1024))
        overlap_checked = True

    np.save(out_dir / "virtual_sdr_t3_iq1.npy", np.ascontiguousarray(x3[:, 0]))
    np.save(out_dir / "virtual_sdr_t3_iq4.npy", x3)
    np.savez_compressed(out_dir / "virtual_sdr_t3_targets.npz", y=y3, group=det3[:, 2], regime=det3[:, 1], mod=det3[:, 0])
    np.save(out_dir / "virtual_sdr_t4_iq.npy", x4)
    np.savez_compressed(out_dir / "virtual_sdr_t4_targets.npz", ref=ref4, fc=y4[:, 0], bw=y4[:, 1], fs=np.full(len(x4), 1.5e6, dtype="f4"), group=det4[:, 2], regime=det4[:, 1], mod=det4[:, 0])

    sub_seed = 2026122302
    files = ["virtual_sdr_t3_iq1.npy", "virtual_sdr_t3_iq4.npy", "virtual_sdr_t3_targets.npz",
             "virtual_sdr_t4_iq.npy", "virtual_sdr_t4_targets.npz"]
    if public_only:
        subset_iq = "archival_sc_t4_rrc_only_iq.npy"
        subset_targets = "archival_sc_t4_rrc_only_targets.npz"
        np.save(out_dir / subset_iq, arch_cor)
        np.savez_compressed(out_dir / subset_targets, row_id=row_id, ref=arch_ref,
                            fc=arch_fc, bw=arch_bw, fs=arch_fs, group=arch_grp, snr=arch_snr)
        files.extend([subset_iq, subset_targets])
    else:
        np.save(out_dir / "archival_sc_t4_iq.npy", arch_cor)
        np.savez_compressed(out_dir / "archival_sc_t4_targets.npz", ref=arch_ref, fc=arch_fc, bw=arch_bw, fs=arch_fs, group=arch_grp, snr=arch_snr)
        sub150 = np.sort(np.random.default_rng(sub_seed).choice(1200, size=150, replace=False))
        np.savez_compressed(
            out_dir / "archival_sc_t4_llm150.npz",
            ev_idx=sub150, cor_iq=arch_cor[sub150], ref_iq=arch_ref[sub150],
            fc_true=arch_fc[sub150], bw_true=arch_bw[sub150], fs_hz=arch_fs[sub150], snr_db=arch_snr[sub150], group=arch_grp[sub150],
        )
        files.extend(["archival_sc_t4_iq.npy", "archival_sc_t4_targets.npz", "archival_sc_t4_llm150.npz"])

    prov = {
        "builder_version": "calibrated_v3_snr_before_noise",
        "scope": "virtual_and_rrc_only" if public_only else "full",
        "omitted_radioml_references": len(rml_sel) if public_only else 0,
        "mixed_t4_composition": {"radioml_derived": int((arch_grp < 400000).sum()), "rrc_generated": int((arch_grp >= 400000).sum())},
        "seeds": {"archival_sc_t4": arch_t4_seed, "virtual_sdr_t3": vsdr_t3_seed, "virtual_sdr_t4": vsdr_t4_seed, "archival_sc_t4_llm150": sub_seed},
        "fp16_exact_window_non_overlap_checked": overlap_checked,
        "outputs": {fn: {"bytes": int((out_dir / fn).stat().st_size), "sha256": file_sha256(out_dir / fn)} for fn in files},
    }
    if public_only:
        del prov["seeds"]["archival_sc_t4_llm150"]
        verify_public_panels(prov, row_id, arch_fc, arch_bw, arch_fs, arch_grp, y3, det3, y4, det4)
    (out_dir / "panel_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return prov


def verify_public_panels(prov, row_id, fc, bw, fs, group, y3, det3, y4, det4):
    """Compare generated arrays to the saved results only after writing the panels."""
    cal = REPO / "results" / "calibrated"
    inv = json.loads((cal / "server_run_inventory_20261223.json").read_text(encoding="utf-8"))
    for filename in ("virtual_sdr_t3_iq1.npy", "virtual_sdr_t4_iq.npy"):
        if prov["outputs"][filename]["sha256"] != inv["inputs_and_summaries"][filename]["sha256"]:
            raise ValueError(f"I/Q digest mismatch for {filename}. Check the code and environment/versions.json.")
    for name, targets, groups in (
        ("virtual_sdr_t3_parameter_val.npz", y3, det3[:, 2]),
        ("virtual_sdr_t4_subband_val.npz", np.column_stack([y4, np.full(len(y4), 1.5e6)]), det4[:, 2]),
    ):
        with np.load(cal / name, allow_pickle=False) as ref:
            np.testing.assert_array_equal(targets, ref["targets"])
            np.testing.assert_array_equal(groups, ref["frame_group"])
    with np.load(cal / "archival_t4_subband_val.npz", allow_pickle=False) as ref:
        np.testing.assert_array_equal(row_id, np.flatnonzero(ref["frame_group"] >= 400000))
        np.testing.assert_array_equal(group, ref["frame_group"][row_id])
        np.testing.assert_array_equal(np.column_stack([fc, bw, fs]), ref["targets"][row_id])
    print(f"PASS: both virtual I/Q digests, labels and groups. Verified {len(row_id)} RRC row IDs, labels and groups.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rt41-dir", type=Path)
    ap.add_argument("--rt4-dir", type=Path)
    ap.add_argument("--public-only", action="store_true",
                    help="Build and verify both virtual panels and the 1,126 generated mixed-panel rows only")
    ap.add_argument("--val-panels-dir", type=Path, default=DEFAULT_BASE / "fovea_grpo_v3_20261217T0230Z/val_panels")
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--skip-overlap-check", action="store_true")
    args = ap.parse_args()
    rt41 = args.rt41_dir or (REPO / "model" if args.public_only else DEFAULT_BASE / "radiothink_v41_20261217T0746Z")
    rt4 = args.rt4_dir or (rt41 / "upstream/v4" if args.public_only else DEFAULT_BASE / "radiothink_v4_20261217T0458Z")
    dest = args.output_dir or (Path("public_rebuild") if args.public_only else DEFAULT_BASE / "calibrated_eval_20261223")
    build_all_panels(rt41, rt4, args.val_panels_dir, dest, args.skip_overlap_check, args.public_only)


if __name__ == "__main__":
    main()
