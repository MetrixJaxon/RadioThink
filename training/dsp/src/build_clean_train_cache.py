"""Build the locked 16,384-step (2,097,152-window, 16.00 GiB) 7-source Pure-DSP Clean v1
alpha=0.5 balanced SSL training cache + 4,096-window real hardware quiet-noise bank.

Guarantees:
- Strictly split == 'train' only (0 overlap with Corpus v1/v2 validation, RREB cal, or 384 Caption holdout).
- Zero modulation/class/device labels used in sampling or quota computation.
- 0 duplicate (burst_id, sample_offset) addresses across all 2,097,152 windows.
- Sequential per-shard HDF5 reading + 700-window independent readback bit-exact audit.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import duckdb
import h5py
import numpy as np

from verify_config import (
    CLEAN_ROOT,
    CLEAN_SOURCES_7,
    CORPUS_V1_CAPTION_HOLDOUT,
    CORPUS_V1_REC,
    CORPUS_V2_INC_REC,
    RREB_MAN,
    SRC_TO_IDX,
    UNIFIED_CLEAN_PARQUET,
    assert_not_quarantined,
    atomic_csv,
    atomic_json,
    sha256_array,
    sha256_file,
)

STEPS_16K = 16384
GLOBAL_BATCH = 128
TOTAL_WINDOWS = STEPS_16K * GLOBAL_BATCH  # 2,097,152
WIN_LEN = 1024
DATA_SEED = 20261212


def compute_largest_remainder_quotas(capacities: Dict[str, int], total_budget: int, alpha: float = 0.5) -> Dict[str, int]:
    weights = {s: (float(capacities[s]) ** alpha) for s in CLEAN_SOURCES_7}
    w_sum = sum(weights.values())
    exact = {s: total_budget * (weights[s] / w_sum) for s in CLEAN_SOURCES_7}
    floors = {s: int(math.floor(exact[s])) for s in CLEAN_SOURCES_7}
    rem = total_budget - sum(floors.values())
    order = sorted(CLEAN_SOURCES_7, key=lambda s: (-(exact[s] - floors[s]), s))
    for s in order[:rem]:
        floors[s] += 1
    assert sum(floors.values()) == total_budget
    return floors


def mix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def _shard_reader_worker(args_tuple) -> Tuple[int, int]:
    """Read assigned HDF5 shard groups into the pre-allocated memory-mapped .npy cache."""
    iq_mmap_path, shard_tasks = args_tuple
    mm = np.lib.format.open_memmap(iq_mmap_path, mode="r+")
    n_done = 0
    max_bad = 0
    for shard_full_path, reqs in shard_tasks:
        assert_not_quarantined(shard_full_path)
        # reqs is list of (plan_slot, h5_start, win_len) sorted by h5_start
        with h5py.File(shard_full_path, "r", rdcc_nbytes=32 * 1024 * 1024) as hf:
            iq_ds = hf["iq"]
            for slot, h5_off, wlen in reqs:
                seg = np.asarray(iq_ds[h5_off : h5_off + wlen], dtype=np.complex64)
                if seg.shape != (WIN_LEN,):
                    raise RuntimeError(f"Unexpected slice shape {seg.shape} in {shard_full_path} @ {h5_off}")
                if not (np.all(np.isfinite(seg.real)) and np.all(np.isfinite(seg.imag))):
                    max_bad += 1
                    raise RuntimeError(f"Non-finite IQ in {shard_full_path} @ {h5_off}")
                mm[slot, 0, :] = seg.real
                mm[slot, 1, :] = seg.imag
                n_done += 1
    mm.flush()
    del mm
    return n_done, max_bad


def build_hardware_noise_bank(out_npy: Path, target_windows: int = 4096) -> Dict:
    """Extract 4,096 unit-RMS 1024-pt real receiver thermal noise windows from train quiet_noise_pools."""
    pools = [
        ("dronerfa", "dronerfa_full_20261211T154500Z", "catalog/dronerfa_T0000_noise_pool.parquet", 1200),
        ("dronerfb", "dronerfb_20261211T152200Z", "catalog/dronerfb_quiet_bg_pool.parquet", 900),
        ("nist", "nist_20261211T152200Z", "catalog/nist_noise_pool.parquet", 900),
        ("lora_indoor", "lora_indoor_20261211T152600Z", "catalog/lora_indoor_noise_pool.parquet", 840),
        ("powder_pcp", "powder_pcp_20261211T153200Z", "catalog/powder_pcp_noise_pool.parquet", 256),
    ]
    assert sum(p[3] for p in pools) == target_windows
    con = duckdb.connect(":memory:")
    rng = np.random.default_rng(DATA_SEED + 77)
    bank = np.empty((target_windows, 2, WIN_LEN), dtype=np.float32)
    src_tags = np.empty(target_windows, dtype=np.int8)
    cursor = 0
    per_pool_counts = {}

    for ds, sub, cat_rel, quota in pools:
        cat_p = CLEAN_ROOT / sub / cat_rel
        wf_dir = CLEAN_ROOT / sub / "waveforms"
        rows = con.execute(
            f"SELECT h5_shard, h5_offset, clean_num_samples FROM read_parquet('{cat_p}') ORDER BY h5_shard, h5_offset"
        ).fetchall()
        cand = []
        for sh, ho, ns in rows:
            n_w = int(ns) // WIN_LEN
            for w in range(min(n_w, 16)):
                cand.append((sh, int(ho) + w * WIN_LEN))
        if len(cand) < quota:
            # Allow half-window stride if pool is small (powder_pcp 16 x 65536 = 1024 windows -> plenty!)
            raise RuntimeError(f"Noise pool {ds} has only {len(cand)} windows < {quota}")
        sel_idx = rng.choice(len(cand), size=quota, replace=False)
        by_sh = defaultdict(list)
        for local_k, ci in enumerate(sel_idx):
            sh, off = cand[int(ci)]
            by_sh[sh].append((cursor + local_k, off))
        for sh, reqs in sorted(by_sh.items()):
            reqs.sort(key=lambda x: x[1])
            with h5py.File(wf_dir / sh, "r") as hf:
                ds_iq = hf["iq"]
                for dst_i, off in reqs:
                    z = np.asarray(ds_iq[off : off + WIN_LEN], dtype=np.complex64)
                    rms = math.sqrt(float(np.mean(z.real.astype(np.float64) ** 2 + z.imag.astype(np.float64) ** 2)))
                    z = z / np.float32(max(rms, 1e-12))
                    bank[dst_i, 0, :] = z.real
                    bank[dst_i, 1, :] = z.imag
                    src_tags[dst_i] = SRC_TO_IDX[ds]
        cursor += quota
        per_pool_counts[ds] = quota
    con.close()
    assert cursor == target_windows and np.all(np.isfinite(bank))
    tmp = out_npy.with_name("clean_noise_bank.building.npy")
    np.save(tmp, bank)
    os.replace(tmp, out_npy)
    np.save(out_npy.with_name("clean_noise_bank_src.npy"), src_tags)
    return {
        "path": str(out_npy),
        "shape": list(bank.shape),
        "sha256": sha256_file(out_npy),
        "per_pool_windows": per_pool_counts,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t_start = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    cache_dir = run_dir / "cache"
    man_dir = run_dir / "manifests"
    tab_dir = run_dir / "tables"
    for d in (cache_dir, man_dir, tab_dir):
        d.mkdir(parents=True, exist_ok=True)

    iq_path = cache_dir / "clean_train_16k_iq.npy"
    meta_path = cache_dir / "clean_train_16k_meta.npz"
    noise_path = cache_dir / "clean_noise_bank.npy"
    audit_path = man_dir / "clean_train_plan_audit.json"
    if audit_path.is_file() and iq_path.is_file() and meta_path.is_file() and noise_path.is_file():
        print(f"[SKIP] Clean training cache already built & audited at {audit_path}")
        return

    print("[1/5] Auditing partition isolation & querying unified_7source_clean_bursts.parquet...", flush=True)
    con = duckdb.connect(":memory:")
    con.execute("SET threads=4")

    # Load forbidden validation recording IDs & 384 caption holdout rows
    val_recs = set(
        r[0]
        for r in con.execute(
            f"""
            SELECT recording_id FROM read_parquet('{CORPUS_V1_REC}') WHERE split != 'train'
            UNION ALL
            SELECT recording_id FROM read_parquet('{CORPUS_V2_INC_REC}') WHERE split != 'train'
            """
        ).fetchall()
    )
    caption_holdout = set(int(x) for x in json.loads(CORPUS_V1_CAPTION_HOLDOUT.read_text())["parent_rows"])
    assert len(caption_holdout) == 384
    with np.load(RREB_MAN / "amc_panel.npz", allow_pickle=False) as z:
        rml_all_rows = z["row_id"]
        rml_nt = int(z["train_n"])
        rml_cal_rows = set(int(x) for x in rml_all_rows[rml_nt:])

    cap_rows = con.execute(
        f"""
        SELECT dataset_id, count(*) AS n_bursts,
               sum(CAST(floor(clean_num_samples / 1024.0) AS BIGINT)) AS win1024
        FROM read_parquet('{UNIFIED_CLEAN_PARQUET}')
        GROUP BY dataset_id
        """
    ).fetchall()
    capacities = {r[0]: int(r[2]) for r in cap_rows}
    burst_totals = {r[0]: int(r[1]) for r in cap_rows}
    quotas = compute_largest_remainder_quotas(capacities, TOTAL_WINDOWS, alpha=0.5)
    print("Clean capacities (1024-pt windows):", capacities, flush=True)
    print("Clean alpha=0.5 16k quotas:", quotas, flush=True)

    # Uncleaned v2 reference quotas for comparison table
    v2_uncleaned_caps = {
        "radioml": 334560,
        "nist": 23729760,
        "dronerfa": 166239360,
        "dronerfb": 7690914,
        "cspb2018r2": 3213056,
        "lora_indoor": 19140380,
        "powder_pcp": 0,
    }
    v2_uncleaned_bal_16k = {
        "radioml": 44459,
        "nist": 374430,
        "dronerfa": 991041,
        "dronerfb": 213164,
        "cspb2018r2": 137779,
        "lora_indoor": 336279,
        "powder_pcp": 0,
    }

    rng = np.random.default_rng(DATA_SEED)
    selected_per_source: Dict[str, List[Tuple]] = {}
    leak_checks = {"val_recording_overlaps": 0, "caption_holdout_overlaps": 0, "rml_cal_overlaps": 0}

    print("[2/5] Selecting deterministic non-repeating clean windows per source...", flush=True)
    for ds in CLEAN_SOURCES_7:
        need = quotas[ds]
        rows = con.execute(
            f"""
            SELECT burst_id, parent_recording_id, shard_dir, h5_shard, h5_offset,
                   clean_num_samples, fs_eff_hz, sample_rate_known, pre_norm_rms, dc_removed
            FROM read_parquet('{UNIFIED_CLEAN_PARQUET}')
            WHERE dataset_id = '{ds}'
            ORDER BY burst_id
            """
        ).fetchall()

        # Verify zero partition leakage on EVERY row!
        for r in rows:
            prid = r[1]
            if prid in val_recs:
                leak_checks["val_recording_overlaps"] += 1
                raise RuntimeError(f"LEAKAGE: {prid} is in validation split!")
            if ds == "radioml":
                row_num = int(str(prid).rsplit("/", 1)[-1])
                if row_num in caption_holdout:
                    leak_checks["caption_holdout_overlaps"] += 1
                    raise RuntimeError(f"LEAKAGE: RadioML caption holdout row {row_num}")
                if row_num in rml_cal_rows:
                    leak_checks["rml_cal_overlaps"] += 1
                    raise RuntimeError(f"LEAKAGE: RadioML RREB cal row {row_num}")

        perm = rng.permutation(len(rows))
        chosen = []
        # Pass 1: non-overlapping 1024-pt windows (up to 16 evenly spaced windows per burst for locality + diversity)
        max_per_burst_p1 = 32 if ds in ("lora_indoor", "cspb2018r2", "powder_pcp") else 16
        for idx in perm:
            if len(chosen) >= need:
                break
            bid, prid, sdir, hsh, hoff, ns, fs_eff, fs_kn, prms, dc_rem = rows[int(idx)]
            ns_i = int(ns)
            n_w = ns_i // WIN_LEN
            if n_w <= 0:
                continue
            k_take = min(n_w, max_per_burst_p1, need - len(chosen))
            if n_w <= k_take:
                win_indices = np.arange(n_w, dtype=np.int64)
            else:
                win_indices = np.linspace(0, n_w - 1, k_take, dtype=np.int64)
            fs_val = float(fs_eff) if (fs_kn and fs_eff is not None) else 0.0
            is_ddc = 1 if (ds in ("dronerfa", "dronerfb", "nist", "powder_pcp")) else 0
            b_hash = int.from_bytes(hashlib.blake2b(str(bid).encode("utf-8"), digest_size=8).digest(), "little")
            for wi in win_indices:
                rel_off = int(wi) * WIN_LEN
                chosen.append((
                    sdir, hsh, int(hoff) + rel_off, ns_i, fs_val, 1 if fs_kn else 0,
                    float(prms), is_ddc, b_hash, rel_off
                ))
                if len(chosen) >= need:
                    break

        # Pass 2 (only needed if need > Pass-1 yield, e.g. powder_pcp 8,625 -> 15,861): use 512-pt half-step offsets!
        if len(chosen) < need:
            seen_keys = set((c[8], c[9]) for c in chosen)
            for stride_shift in (512, 256, 768):
                if len(chosen) >= need:
                    break
                for idx in rng.permutation(len(rows)):
                    if len(chosen) >= need:
                        break
                    bid, prid, sdir, hsh, hoff, ns, fs_eff, fs_kn, prms, dc_rem = rows[int(idx)]
                    ns_i = int(ns)
                    b_hash = int.from_bytes(hashlib.blake2b(str(bid).encode("utf-8"), digest_size=8).digest(), "little")
                    fs_val = float(fs_eff) if (fs_kn and fs_eff is not None) else 0.0
                    is_ddc = 1 if (ds in ("dronerfa", "dronerfb", "nist", "powder_pcp")) else 0
                    for rel_off in range(stride_shift, ns_i - WIN_LEN + 1, WIN_LEN):
                        if (b_hash, rel_off) in seen_keys:
                            continue
                        seen_keys.add((b_hash, rel_off))
                        chosen.append((
                            sdir, hsh, int(hoff) + rel_off, ns_i, fs_val, 1 if fs_kn else 0,
                            float(prms), is_ddc, b_hash, rel_off
                        ))
                        if len(chosen) >= need:
                            break

        if len(chosen) != need:
            raise RuntimeError(f"Source {ds}: collected {len(chosen)} != quota {need}")
        # Disperse windows from the same burst across the logical stream
        order_within = rng.permutation(len(chosen))
        selected_per_source[ds] = [chosen[int(i)] for i in order_within]
        # Verify 0 duplicate (b_hash, rel_off) inside source
        uniq_pairs = len(set((c[8], c[9]) for c in selected_per_source[ds]))
        assert uniq_pairs == need, f"Duplicate window address in {ds}: {uniq_pairs} != {need}"
        print(f"  -> {ds}: {need} unique windows verified (0 leaks, 0 duplicates)", flush=True)

    con.close()

    print("[3/5] Interleaving 7 sources via Deficit Round-Robin across 16,384 x 128 global slots...", flush=True)
    rates = np.array([quotas[s] / float(TOTAL_WINDOWS) for s in CLEAN_SOURCES_7], dtype=np.float64)
    rem_counts = np.array([quotas[s] for s in CLEAN_SOURCES_7], dtype=np.int64)
    cursors = [0] * len(CLEAN_SOURCES_7)
    deficits = np.zeros(len(CLEAN_SOURCES_7), dtype=np.float64)

    src_idx_arr = np.empty(TOTAL_WINDOWS, dtype=np.int8)
    fs_eff_arr = np.empty(TOTAL_WINDOWS, dtype=np.float32)
    fs_known_arr = np.empty(TOTAL_WINDOWS, dtype=np.uint8)
    clean_len_arr = np.empty(TOTAL_WINDOWS, dtype=np.int32)
    pre_rms_arr = np.empty(TOTAL_WINDOWS, dtype=np.float32)
    is_ddc_arr = np.empty(TOTAL_WINDOWS, dtype=np.uint8)
    stream_keys_arr = np.empty(TOTAL_WINDOWS, dtype=np.uint64)
    offsets_arr = np.empty(TOTAL_WINDOWS, dtype=np.uint64)

    shard_requests = defaultdict(list)

    for step in range(STEPS_16K):
        step_slots = []
        for _ in range(GLOBAL_BATCH):
            deficits += rates
            avail = rem_counts > 0
            masked_def = np.where(avail, deficits, -1e18)
            pick = int(np.argmax(masked_def))
            deficits[pick] -= 1.0
            rem_counts[pick] -= 1
            step_slots.append(pick)
        # Permute source positions within the 128-frame global batch so ranks 0..3 see uniform source mixtures
        step_perm = rng.permutation(GLOBAL_BATCH)
        base_slot = step * GLOBAL_BATCH
        for local_j, p_idx in enumerate(step_perm):
            s_id = step_slots[int(p_idx)]
            ds_name = CLEAN_SOURCES_7[s_id]
            item = selected_per_source[ds_name][cursors[s_id]]
            cursors[s_id] += 1
            g_slot = base_slot + local_j
            sdir, hsh, h5_start, ns_i, fs_val, fs_kn, prms, is_ddc, b_hash, rel_off = item

            src_idx_arr[g_slot] = s_id
            fs_eff_arr[g_slot] = fs_val
            fs_known_arr[g_slot] = fs_kn
            clean_len_arr[g_slot] = ns_i
            pre_rms_arr[g_slot] = prms
            is_ddc_arr[g_slot] = is_ddc
            stream_keys_arr[g_slot] = np.uint64(b_hash)
            offsets_arr[g_slot] = np.uint64(rel_off)

            p_sd = Path(sdir)
            full_h5 = str((p_sd / hsh) if p_sd.name == "waveforms" else (p_sd / "waveforms" / hsh))
            shard_requests[full_h5].append((g_slot, h5_start, WIN_LEN))

    assert int(rem_counts.sum()) == 0
    for s_id, ds_name in enumerate(CLEAN_SOURCES_7):
        assert cursors[s_id] == quotas[ds_name]

    # Sort requests inside each HDF5 shard by h5_start for sequential disk reads!
    sorted_shards = []
    for full_h5, reqs in sorted(shard_requests.items()):
        reqs.sort(key=lambda x: x[1])
        sorted_shards.append((full_h5, reqs))

    print(f"[4/5] Writing {TOTAL_WINDOWS} windows (16.00 GiB) across {len(sorted_shards)} HDF5 shards with {args.workers} workers...", flush=True)
    iq_tmp = iq_path.with_name("clean_train_16k_iq.building.npy")
    mm_init = np.lib.format.open_memmap(str(iq_tmp), mode="w+", dtype=np.float32, shape=(TOTAL_WINDOWS, 2, WIN_LEN))
    mm_init.flush()
    del mm_init

    # Load-balance shard groups across workers by request count
    n_w = max(1, min(args.workers, len(sorted_shards)))
    worker_bins = [[] for _ in range(n_w)]
    worker_loads = [0] * n_w
    for sh_path, reqs in sorted(sorted_shards, key=lambda kv: -len(kv[1])):
        w_pick = int(np.argmin(worker_loads))
        worker_bins[w_pick].append((sh_path, reqs))
        worker_loads[w_pick] += len(reqs)

    t_io = time.perf_counter()
    with mp.get_context("spawn").Pool(processes=n_w) as pool:
        res = pool.map(_shard_reader_worker, [(str(iq_tmp), b) for b in worker_bins if b])
    io_sec = time.perf_counter() - t_io
    tot_written = sum(r[0] for r in res)
    assert tot_written == TOTAL_WINDOWS, f"Expected {TOTAL_WINDOWS} written, got {tot_written}"
    os.replace(iq_tmp, iq_path)
    print(f"  -> Wrote 16.00 GiB clean IQ cache in {io_sec:.1f}s ({TOTAL_WINDOWS / io_sec:.0f} win/s)!", flush=True)

    # Save metadata npz
    meta_tmp = meta_path.with_name("clean_train_16k_meta.building.npz")
    np.savez(
        meta_tmp,
        src_idx=src_idx_arr,
        fs_eff_hz=fs_eff_arr,
        fs_known=fs_known_arr,
        clean_len=clean_len_arr,
        pre_norm_rms=pre_rms_arr,
        is_ddc_zeroif=is_ddc_arr,
        stream_keys=stream_keys_arr,
        offsets=offsets_arr,
    )
    os.replace(meta_tmp, meta_path)

    # Build 4,096-window hardware quiet-noise bank
    noise_info = build_hardware_noise_bank(noise_path, target_windows=4096)

    print("[5/5] Performing 700-window independent HDF5 readback & SHA-256 verification...", flush=True)
    mm_check = np.load(iq_path, mmap_mode="r")
    # Build inverse lookup for 700 sampled slots (100 per source)
    sampled_slots = set()
    for s_id in range(len(CLEAN_SOURCES_7)):
        s_slots = np.flatnonzero(src_idx_arr == s_id)
        picks = s_slots[np.linspace(0, len(s_slots) - 1, min(100, len(s_slots)), dtype=int)]
        sampled_slots.update(int(x) for x in picks)

    max_abs_err = 0.0
    verified_n = 0
    for full_h5, reqs in sorted_shards:
        sub_reqs = [r for r in reqs if r[0] in sampled_slots]
        if not sub_reqs:
            continue
        with h5py.File(full_h5, "r") as hf:
            iq_ds = hf["iq"]
            for slot, h5_off, wlen in sub_reqs:
                ref = np.asarray(iq_ds[h5_off : h5_off + wlen], dtype=np.complex64)
                got_i = mm_check[slot, 0, :]
                got_q = mm_check[slot, 1, :]
                err = max(float(np.max(np.abs(got_i - ref.real))), float(np.max(np.abs(got_q - ref.imag))))
                max_abs_err = max(max_abs_err, err)
                verified_n += 1
    assert verified_n == len(sampled_slots) and max_abs_err == 0.0, f"Readback mismatch: {max_abs_err}"

    iq_sha = sha256_file(iq_path)
    meta_sha = sha256_file(meta_path)

    # Write quota comparison table (Uncleaned Corpus v2 vs Pure-DSP Clean v1)
    quota_table_rows = []
    for s_id, ds in enumerate(CLEAN_SOURCES_7):
        quota_table_rows.append({
            "source_id": ds,
            "uncleaned_v2_capacity_win1024": v2_uncleaned_caps[ds],
            "uncleaned_v2_bal_16k_quota": v2_uncleaned_bal_16k[ds],
            "uncleaned_v2_bal_share_pct": round(100.0 * v2_uncleaned_bal_16k[ds] / TOTAL_WINDOWS, 3),
            "puredsp_clean_v1_bursts": burst_totals[ds],
            "puredsp_clean_v1_capacity_win1024": capacities[ds],
            "puredsp_clean_v1_bal_16k_quota": quotas[ds],
            "puredsp_clean_v1_bal_share_pct": round(100.0 * quotas[ds] / TOTAL_WINDOWS, 3),
        })
    atomic_csv(tab_dir / "clean_vs_uncleaned_quota_exposure.csv", quota_table_rows)

    audit_doc = {
        "status": "PASS",
        "steps": STEPS_16K,
        "global_batch": GLOBAL_BATCH,
        "total_windows": TOTAL_WINDOWS,
        "window_samples": WIN_LEN,
        "alpha": 0.5,
        "data_seed": DATA_SEED,
        "iq_cache_path": str(iq_path),
        "iq_cache_bytes": iq_path.stat().st_size,
        "iq_cache_sha256": iq_sha,
        "meta_cache_path": str(meta_path),
        "meta_cache_sha256": meta_sha,
        "noise_bank": noise_info,
        "clean_capacities_win1024": capacities,
        "clean_quotas_16k": quotas,
        "leak_checks": leak_checks,
        "readback_verified_windows": verified_n,
        "readback_max_abs_error": max_abs_err,
        "io_seconds": round(io_sec, 2),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
    }
    atomic_json(audit_path, audit_doc)
    print(json.dumps(audit_doc, indent=2), flush=True)


if __name__ == "__main__":
    main()
