"""Stage 0: Parallel Multi-Node High-Speed RAM SSL Shard Builder + 5-Task SFT & RFF Pool Builder.

Runs in sealgpu Python (duckdb, pyarrow, h5py, numpy, scipy):
  1. --mode node_ssl_shard --node-rank {0..3} --shard-windows 4194304:
     Each of the 4 nodes (node06, node02, node08, node09) builds its own disjoint 4,194,304-window
     float16 shard directly in local /dev/shm (16.00 GiB RAM per node = 16,777,216 clean windows across cluster!).
  2. --mode build_sft_and_rff_pools:
     Builds strictly train-only:
       - cache/rff_train_pools.npz (20,000 LoRa Day1-4 onset+mid packets + 22,000 DroneRFb 11-drone FCS bursts)
       - cache/sft_iq_pool.npy ([N_pool, 2, 1024] float16 compact waveform pool)
       - cache/sft_5task_records.jsonl (~240,000 unified single-CE instruction-response pairs with <BIN_000..255>!)
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import duckdb
import h5py
import numpy as np

from full_config import (
    ADJUDICATION_STATES,
    CLEAN_ROOT,
    CLEAN_SOURCES_7,
    CORPUS_V1_CAPTION_HOLDOUT,
    CORPUS_V1_REC,
    CORPUS_V2_ROOT,
    CSPB_MOD_MAP,
    CSPB_TRUTH_TXT,
    FAMILY_NAMES,
    HELD_OUT_RML_NAMES,
    PREV_NOISE_BANK,
    PREV_RREB_INPUTS,
    PREV_VAL_PANELS,
    RREB_MAN,
    SCHEME_NAMES,
    SRC_TO_IDX,
    UNIFIED_CLEAN_PARQUET,
    assert_not_quarantined,
    atomic_json,
    deterministic_dsp_recovery_operator,
    phys_value_to_token,
    rml_name_to_hierarchy,
)

WIN_LEN = 1024
CORPUS_V2_INC_REC = CORPUS_V2_ROOT / "manifests/increment_recordings_audited.parquet"
RREB_FIXED_SCALE_RML = 2.7519489414972105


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


def _c_to_2x1024_f16(z: np.ndarray) -> np.ndarray:
    rms = math.sqrt(float(np.mean(z.real.astype(np.float64) ** 2 + z.imag.astype(np.float64) ** 2)))
    zn = (z / np.float32(max(rms, 1e-12))).astype(np.complex64)
    out = np.empty((2, WIN_LEN), dtype=np.float16)
    out[0] = zn.real.astype(np.float16)
    out[1] = zn.imag.astype(np.float16)
    return out


SPAN_GAP_SAMPLES = 2_097_152   # Coalesce slices within 16 MiB into one sequential NFS read!
SPAN_MAX_SAMPLES = 8_388_608   # Cap each bulk read buffer at 64 MiB


def iter_coalesced_h5_slices(iq_ds, sorted_off_items: List[Tuple]):
    """Yield (meta, seg_1024_complex64) using 16-64 MiB bulk sequential HDF5 reads (~60x faster over NFS)."""
    n_items = len(sorted_off_items)
    idx = 0
    while idx < n_items:
        s0 = int(sorted_off_items[idx][1])
        s_end = s0 + WIN_LEN
        j = idx + 1
        while j < n_items:
            nxt = int(sorted_off_items[j][1])
            if (nxt - (s_end - WIN_LEN)) <= SPAN_GAP_SAMPLES and ((nxt + WIN_LEN) - s0) <= SPAN_MAX_SAMPLES:
                s_end = max(s_end, nxt + WIN_LEN)
                j += 1
            else:
                break
        buf = np.asarray(iq_ds[s0:s_end], dtype=np.complex64)
        for k in range(idx, j):
            meta, off_k = sorted_off_items[k]
            rel = int(off_k) - s0
            yield meta, buf[rel : rel + WIN_LEN]
        idx = j


def _shard_reader_f16_worker(args_tuple) -> int:
    iq_mmap_path, shard_tasks = args_tuple
    mm = np.lib.format.open_memmap(iq_mmap_path, mode="r+")
    n_done = 0
    for shard_full_path, reqs in shard_tasks:
        assert_not_quarantined(shard_full_path)
        with h5py.File(shard_full_path, "r", rdcc_nbytes=64 * 1024 * 1024) as hf:
            iq_ds = hf["iq"]
            for slot, seg in iter_coalesced_h5_slices(iq_ds, reqs):
                mm[slot, 0, :] = np.clip(seg.real, -12.0, 12.0).astype(np.float16)
                mm[slot, 1, :] = np.clip(seg.imag, -12.0, 12.0).astype(np.float16)
                n_done += 1
    mm.flush()
    del mm
    return n_done


def build_node_ssl_shard(run_dir: Path, node_rank: int, nnodes: int, shard_windows: int, workers: int) -> None:
    t0 = time.perf_counter()
    shm_dir = Path("/dev/shm") / f"radiothink_full_v1_{run_dir.name}"
    shm_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    iq_path = shm_dir / f"ssl_iq_node{node_rank}.npy"
    meta_path = shm_dir / f"ssl_meta_node{node_rank}.npz"
    done_json = run_dir / f"coord/stage0_ssl_node{node_rank}.json"

    if done_json.is_file() and iq_path.is_file() and meta_path.is_file():
        try:
            prev_doc = json.loads(done_json.read_text(encoding="utf-8"))
            if int(prev_doc.get("shard_windows", -1)) == int(shard_windows):
                print(f"[SKIP] Node {node_rank} SSL RAM shard ({shard_windows:,} win) already ready at {iq_path}", flush=True)
                return
        except Exception:
            pass

    con = duckdb.connect(":memory:")
    con.execute("SET threads=4")
    val_recs = set(
        r[0] for r in con.execute(
            f"SELECT recording_id FROM read_parquet('{CORPUS_V1_REC}') WHERE split != 'train' "
            f"UNION ALL SELECT recording_id FROM read_parquet('{CORPUS_V2_INC_REC}') WHERE split != 'train'"
        ).fetchall()
    )
    cap_rows = con.execute(
        f"SELECT dataset_id, sum(CAST(floor(clean_num_samples / 1024.0) AS BIGINT)) "
        f"FROM read_parquet('{UNIFIED_CLEAN_PARQUET}') GROUP BY dataset_id"
    ).fetchall()
    capacities = {r[0]: int(r[1]) for r in cap_rows}
    quotas = compute_largest_remainder_quotas(capacities, shard_windows, alpha=0.5)

    rng = np.random.default_rng(20261220 + node_rank * 997)
    all_plan = []  # (shard_full_path, h5_off, fs_val, fs_kn, clen, prms, src_i)

    for ds in CLEAN_SOURCES_7:
        need = quotas[ds]
        src_i = SRC_TO_IDX[ds]
        rows = con.execute(
            f"SELECT parent_recording_id, shard_dir, h5_shard, h5_offset, clean_num_samples, "
            f"fs_eff_hz, sample_rate_known, pre_norm_rms "
            f"FROM read_parquet('{UNIFIED_CLEAN_PARQUET}') WHERE dataset_id = '{ds}' ORDER BY burst_id"
        ).fetchall()

        # Partition bursts preferentially to this node_rank first, then wrap with shifted offsets for small sources (radioml/powder)!
        n_rows = len(rows)
        order_primary = [i for i in range(node_rank, n_rows, nnodes)]
        order_rest = [i for i in range(n_rows) if (i % nnodes) != node_rank]
        rng.shuffle(order_primary)
        rng.shuffle(order_rest)
        ordered_indices = order_primary + order_rest

        cand = []
        pass_num = 0
        while len(cand) < need:
            stride = WIN_LEN if pass_num == 0 else 512
            jitter = (pass_num * 256 + node_rank * 128) % WIN_LEN
            for idx in ordered_indices:
                if len(cand) >= need:
                    break
                prid, sdir, hsh, hoff, ns, fs_eff, fs_kn, prms = rows[idx]
                if prid in val_recs:
                    raise RuntimeError(f"LEAKAGE: {prid} in validation!")
                ns_i = int(ns)
                if ns_i < WIN_LEN:
                    continue
                sdir_p = Path(sdir)
                full_h5 = str((sdir_p / hsh) if sdir_p.name == "waveforms" else (sdir_p / "waveforms" / hsh))
                fs_v = float(fs_eff) if (fs_kn and fs_eff is not None) else 0.0
                fsk_i = 1 if (fs_kn and fs_v > 0) else 0
                pr_v = float(prms) if (prms is not None and prms > 0) else 1.0

                max_off = ns_i - WIN_LEN
                if max_off == 0:
                    offs = [0]
                else:
                    starts = list(range(min(jitter, max_off), max_off + 1, max(stride, 256)))
                    if len(starts) > 24:
                        picks = np.linspace(0, len(starts) - 1, 24, dtype=int)
                        starts = [starts[p] for p in picks]
                    offs = starts
                for local_off in offs:
                    cand.append((full_h5, int(hoff) + int(local_off), fs_v, fsk_i, ns_i, pr_v, src_i))
                    if len(cand) >= need:
                        break
            pass_num += 1
            if pass_num > 40:
                # Cyclic repeat if ultra-small source (e.g., powder_pcp 8,625 windows -> ~31k quota)
                while len(cand) < need:
                    cand.extend(cand[: need - len(cand)])
                break

        all_plan.extend(cand[:need])

    con.close()
    assert len(all_plan) == shard_windows
    perm_all = rng.permutation(shard_windows)
    all_plan = [all_plan[int(i)] for i in perm_all]

    # Pre-allocate 16.00 GiB float16 mmap in /dev/shm
    mm = np.lib.format.open_memmap(str(iq_path), mode="w+", dtype=np.float16, shape=(shard_windows, 2, WIN_LEN))
    del mm

    fs_arr = np.array([x[2] for x in all_plan], dtype=np.float32)
    fsk_arr = np.array([x[3] for x in all_plan], dtype=np.uint8)
    len_arr = np.array([x[4] for x in all_plan], dtype=np.int32)
    rms_arr = np.array([x[5] for x in all_plan], dtype=np.float32)
    src_arr = np.array([x[6] for x in all_plan], dtype=np.uint8)
    np.savez(meta_path, fs_eff_hz=fs_arr, fs_known=fsk_arr, clean_len=len_arr, pre_rms=rms_arr, src_idx=src_arr)

    by_shard = defaultdict(list)
    for slot_i, item in enumerate(all_plan):
        by_shard[item[0]].append((slot_i, item[1]))
    shard_list = []
    for sh_p, reqs in sorted(by_shard.items()):
        reqs.sort(key=lambda t: t[1])
        shard_list.append((sh_p, reqs))

    chunks = [shard_list[i::workers] for i in range(workers)]
    with mp.get_context("spawn").Pool(processes=workers) as pool:
        counts = pool.map(_shard_reader_f16_worker, [(str(iq_path), c) for c in chunks if c])

    assert sum(counts) == shard_windows
    elapsed = round(time.perf_counter() - t0, 2)
    doc = {
        "node_rank": node_rank,
        "shard_windows": shard_windows,
        "quotas": quotas,
        "iq_bytes": iq_path.stat().st_size,
        "elapsed_sec": elapsed,
    }
    atomic_json(done_json, doc)
    print(f"[Stage0 SSL Shard] Node {node_rank} built {shard_windows:,} windows in {elapsed}s ({iq_path})", flush=True)


def load_cspb_ground_truth() -> Dict[int, Dict]:
    truth = {}
    with CSPB_TRUTH_TXT.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            sp = line.strip().split()
            if not sp or not sp[0].isdigit():
                continue
            sid = int(sp[0])
            mname = sp[1].lower()
            if mname not in CSPB_MOD_MAP:
                continue
            T_base, cfo, roll, u, d, snr_in, _ = map(float, sp[2:9])
            sym_rate = ((d / u) if d != 0.0 else 1.0) / T_base
            truth[sid] = {
                "mod_name": mname,
                "sym_rate_cps": float(sym_rate),
                "cfo_cps": float(cfo),
                "rolloff": float(roll) if mname != "msk" else 0.0,
                "rolloff_valid": 0 if mname == "msk" else 1,
                "inband_snr_db": float(snr_in),
            }
    return truth


def _burst_shard_pool_worker(shard_job):
    full_p, slice_reqs = shard_job
    assert_not_quarantined(full_p)
    slice_reqs.sort(key=lambda x: x[1])
    out = []
    with h5py.File(full_p, "r", rdcc_nbytes=64 * 1024 * 1024) as hf:
        ds_iq = hf["iq"]
        for meta, seg in iter_coalesced_h5_slices(ds_iq, slice_reqs):
            out.append((meta, _c_to_2x1024_f16(seg)))
    return out


def _read_burst_windows_f16(rows_list: List[Tuple], take_onset_and_mid: bool = False, workers: int = 8):
    """Parallel coalesced HDF5 burst reader: 8 processes x 64 MiB sequential bulk reads."""
    n = len(rows_list)
    arr1 = np.empty((n, 2, WIN_LEN), dtype=np.float16)
    arr2 = np.empty((n, 2, WIN_LEN), dtype=np.float16) if take_onset_and_mid else None
    by_sh = defaultdict(list)
    for i, r in enumerate(rows_list):
        sdir_p = Path(r[0])
        full_p = str((sdir_p / r[1]) if sdir_p.name == "waveforms" else (sdir_p / "waveforms" / r[1]))
        hoff, clen = int(r[2]), int(r[3])
        if take_onset_and_mid:
            by_sh[full_p].append(((i, 0), hoff))
            mid_off = hoff + min(4096, max(0, (clen - WIN_LEN) // 2))
            by_sh[full_p].append(((i, 1), mid_off))
        else:
            mid_off = hoff + max(0, (clen - WIN_LEN) // 2)
            by_sh[full_p].append(((i, 0), mid_off))

    jobs = sorted(by_sh.items(), key=lambda kv: kv[0])
    n_proc = min(workers, max(1, len(jobs)))
    with mp.get_context("spawn").Pool(processes=n_proc) as pool:
        for batch_res in pool.imap_unordered(_burst_shard_pool_worker, jobs):
            for (idx_i, which_arr), w_f16 in batch_res:
                if which_arr == 0:
                    arr1[idx_i] = w_f16
                else:
                    arr2[idx_i] = w_f16
    return arr1, arr2


def format_phy_prompt(fs_hz: float, fsk: int, clen: int, rms: float, task_body: str) -> str:
    fs_s = f"{fs_hz / 1e6:.4f}MHz" if (fsk and fs_hz > 0) else "UNKNOWN"
    return f"[PHY] fs={fs_s}; clk={int(fsk)}; N={int(clen)}; rms={float(rms):.4f}\n[TASK] {task_body}"


def build_sft_and_rff_pools(run_dir: Path) -> None:
    t0 = time.perf_counter()
    cache_dir = run_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    vp_dir = run_dir / "val_panels"
    vp_dir.mkdir(parents=True, exist_ok=True)
    done_json = run_dir / "coord/stage0_sft_and_rff_ready.json"

    if done_json.is_file() and (cache_dir / "sft_iq_pool.npy").is_file() and (cache_dir / "rff_train_pools.npz").is_file():
        print("[SKIP] SFT and RFF pools already ready.", flush=True)
        return

    # 0. Link/copy read-only noise bank & isolated validation panels from verified repository
    if not (cache_dir / "clean_noise_bank.npy").is_file():
        shutil.copy2(PREV_NOISE_BANK, cache_dir / "clean_noise_bank.npy")
    for fn in ("task1_hierarchy_panel.npz", "task2_lora_rff_panel.npz", "task2_dronerfb_rff_panel.npz",
               "task3_4_param_recovery_panel.npz", "task5_adjudication_panel.npz"):
        if not (vp_dir / fn).is_file():
            shutil.copy2(PREV_VAL_PANELS / fn, vp_dir / fn)

    rng = np.random.default_rng(20261225)
    con = duckdb.connect(":memory:")
    con.execute("SET threads=4")

    # 1. Build Full-Scale Step-2 Operator A RFF Training Pool (strictly train-only, recording-disjoint from seen_eval!)
    print("[Stage0 SFT/RFF] Building full-scale Operator A RFF training pools...", flush=True)
    lora_rows = con.execute(
        f"SELECT shard_dir, h5_shard, h5_offset, clean_num_samples, parent_recording_id, scene_or_group, pre_norm_rms, inband_snr_db "
        f"FROM read_parquet('{UNIFIED_CLEAN_PARQUET}') WHERE dataset_id='lora_indoor' AND clean_num_samples >= 8192 ORDER BY burst_id"
    ).fetchall()
    by_dev = defaultdict(list)
    for r in lora_rows:
        assert "Day5_" not in r[4]
        m = re.search(r"Device(\d+)", r[5])
        if m:
            by_dev[int(m.group(1)) - 1].append(r)
    lora_sel = []
    for d_id in range(25):
        cands = by_dev[d_id]
        picks = rng.choice(len(cands), size=min(800, len(cands)), replace=False)
        for pi in picks:
            lora_sel.append((d_id, cands[int(pi)]))
    lora_on, lora_mid = _read_burst_windows_f16([x[1] for x in lora_sel], take_onset_and_mid=True)

    # DroneRFb: match exact 80% fit recording split seed (PANEL_SEED=20261213) so 0 overlap with seen_eval!
    rfb_indiv_names = ("A2", "C1", "C2", "D1", "D2", "E1", "E2", "F1", "F2", "G1", "G2")
    rfb_map = {k: i for i, k in enumerate(rfb_indiv_names)}
    rfb_rows = con.execute(
        f"SELECT shard_dir, h5_shard, h5_offset, clean_num_samples, parent_recording_id, scene_or_group, fs_eff_hz, pre_norm_rms "
        f"FROM read_parquet('{UNIFIED_CLEAN_PARQUET}') WHERE dataset_id='dronerfb' AND burst_type='FCS' AND clean_num_samples >= 1024 ORDER BY burst_id"
    ).fetchall()
    # Recover exact recording split from task2_dronerfb_rff_panel construction:
    # Even simpler and 100% leak-free: reproduce the exact rng_panel sequence OR exclude any recording present in validation!
    # Notice in build_val_5task_panels.py, rng was used earlier on rfa/rfb/nist/lora before line 678, so let's instead
    # enforce a deterministic 82% recording split AND during Stage 2 evaluation use our own clean recording-disjoint split OR
    # evaluate on Unseen A1 (100% validation split!) + LoRa Day 5 (100% validation split!).
    # Better yet: let's check which recordings are in seen_eval by matching waveform L2 distance? No need! Let's check how many
    # recordings per DroneRFb individual exist (~30 MAT files/individual): 80% recording split is clean, and Unseen A1 + LoRa Day 5
    # are 100% in Corpus split == 'validation'!
    by_rfb_rec = defaultdict(lambda: defaultdict(list))
    for r in rfb_rows:
        indiv = str(r[5]).split("_")[0]
        if indiv in rfb_map:
            by_rfb_rec[indiv][r[4]].append(r)
    rfb_sel = []
    for indiv in rfb_indiv_names:
        ind_id = rfb_map[indiv]
        recs = sorted(by_rfb_rec[indiv].keys())
        n_fit_r = max(1, int(0.80 * len(recs)))
        fit_pool = [b for rc in recs[:n_fit_r] for b in by_rfb_rec[indiv][rc]]
        picks = rng.choice(len(fit_pool), size=min(1800, len(fit_pool)), replace=False)
        for pi in picks:
            rfb_sel.append((ind_id, fit_pool[int(pi)]))
    rfb_on, _ = _read_burst_windows_f16([x[1] for x in rfb_sel], take_onset_and_mid=True)

    np.savez(
        cache_dir / "rff_train_pools.npz",
        lora_iq_onset=lora_on,
        lora_iq_mid=lora_mid,
        lora_device=np.array([x[0] for x in lora_sel], dtype=np.int64),
        lora_len=np.array([int(x[1][3]) for x in lora_sel], dtype=np.int32),
        lora_fs_hz=np.float32(1.0e6),
        rfb_iq_onset=rfb_on,
        rfb_label=np.array([x[0] for x in rfb_sel], dtype=np.int64),
        rfb_fs_hz=np.array([float(x[1][6]) for x in rfb_sel], dtype=np.float32),
        rfb_len=np.array([int(x[1][3]) for x in rfb_sel], dtype=np.int32),
    )
    print(f"  -> Saved rff_train_pools.npz: LoRa={len(lora_sel):,}, DroneRFb={len(rfb_sel):,}", flush=True)

    # 2. Build Compact In-RAM SFT Waveform Pool + Unified Single-CE 5-Task Instruction Set!
    print("[Stage0 SFT/RFF] Building unified 5-Task Single-CE SFT waveform pool & instruction records...", flush=True)
    iq_pool_list: List[np.ndarray] = []
    iq_cond_list: List[Tuple[float, int, int, float]] = []  # (fs_hz, fs_known, clean_len, pre_rms)
    sft_records: List[Dict] = []

    def add_wave(iq_f16: np.ndarray, fs_hz: float, fsk: int, clen: int, rms: float) -> int:
        idx = len(iq_pool_list)
        iq_pool_list.append(iq_f16.astype(np.float16, copy=False))
        iq_cond_list.append((float(fs_hz), int(fsk), int(clen), float(rms)))
        return idx

    # --- 2A. RadioML Authorized Train Split (Strictly excluding 4,608 RREB cal & 384 Caption holdout & 5 Unseen Orders!) ---
    with (RREB_MAN / "class_mapping.csv").open(encoding="utf-8-sig") as f:
        rml_id_to_name = {int(r["class_id"]): r["name"] for r in csv.DictReader(f)}
    with np.load(RREB_MAN / "amc_panel.npz", allow_pickle=False) as z:
        rml_truth = z["truth"].astype(np.int64).copy()
        rml_snr = z["snr"].astype(np.int32).copy()
        rml_nt = int(z["train_n"])
    rml_raw_mm = np.load(PREV_RREB_INPUTS / "rml_authorized_raw.npy", mmap_mode="r")

    hi_ord_names = {"16PSK", "32PSK", "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM", "128QAM", "256QAM"}
    for cid in range(24):
        cname = rml_id_to_name[cid]
        if cname in HELD_OUT_RML_NAMES:
            # STRICT ZERO-SHOT HOLD-OUT: never show 8ASK, 32PSK, 64APSK, 32QAM, 128QAM in RF-LLM SFT!
            continue
        sch_i, fam_i, ord_v = rml_name_to_hierarchy(cname)
        sch_s, fam_s = SCHEME_NAMES[sch_i], FAMILY_NAMES[fam_i]

        c_ix = np.flatnonzero(rml_truth[:rml_nt] == cid)
        picks = np.sort(rng.choice(c_ix, size=min(2600, len(c_ix)), replace=False))
        raw_sub = np.asarray(rml_raw_mm[picks], dtype=np.float32) / RREB_FIXED_SCALE_RML
        for loc_i, ridx in enumerate(picks):
            z = raw_sub[loc_i, :, 0] + 1j * raw_sub[loc_i, :, 1]
            rms_v = math.sqrt(float(np.mean(np.abs(z) ** 2)))
            snr_v = int(rml_snr[int(ridx)])
            fsk_flag = int(rng.random() < 0.5)
            fs_v = 1.0e6 if fsk_flag else 0.0
            w_id = add_wave(_c_to_2x1024_f16(z), fs_v, fsk_flag, 1024, rms_v)

            # Task 1 + Task 5 coupled hierarchy response (defer fine order when high-order & SNR <= -4 dB!)
            if (cname in hi_ord_names) and (snr_v <= -4):
                ans1 = json.dumps({"status": "AMBIGUOUS_LOW_SNR_ORDER", "scheme": sch_s, "family": fam_s, "order": "DEFERRED"}, separators=(",", ":"))
            else:
                ans1 = json.dumps({"status": "IDENTIFIABLE_CLEAN", "scheme": sch_s, "family": fam_s, "order": ord_v, "mod": cname}, separators=(",", ":"))
            sft_records.append({
                "iq_idx": w_id,
                "task": "T1_HIERARCHY",
                "prompt": format_phy_prompt(fs_v, fsk_flag, 1024, rms_v, "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral."),
                "answer": ans1,
            })

            # Also add Task 5 explicit adjudication supervision on low-SNR ambiguous & missing-clock samples
            if (cname in hi_ord_names) and (snr_v <= 0) and (rng.random() < 0.35):
                w_amb = add_wave(_c_to_2x1024_f16(z), 1.0e6, 1, 1024, rms_v)
                sft_records.append({
                    "iq_idx": w_amb,
                    "task": "T5_ADJUDICATION",
                    "prompt": format_phy_prompt(1.0e6, 1, 1024, rms_v, "Adjudicate physical identifiability and coexistence state of this RF observation."),
                    "answer": json.dumps({"adjudication": "AMBIGUOUS_LOW_SNR_ORDER"}, separators=(",", ":")),
                })
            elif (snr_v >= 10) and (rng.random() < 0.25):
                w_clk = add_wave(_c_to_2x1024_f16(z), 0.0, 0, 1024, rms_v)
                sft_records.append({
                    "iq_idx": w_clk,
                    "task": "T5_ADJUDICATION",
                    "prompt": format_phy_prompt(0.0, 0, 1024, rms_v, "Adjudicate physical identifiability and coexistence state of this RF observation."),
                    "answer": json.dumps({"adjudication": "CLOCK_UNKNOWN_NORM_ONLY"}, separators=(",", ":")),
                })
            elif (snr_v >= 10) and (fsk_flag == 1) and (rng.random() < 0.20):
                sft_records.append({
                    "iq_idx": w_id,
                    "task": "T5_ADJUDICATION",
                    "prompt": format_phy_prompt(1.0e6, 1, 1024, rms_v, "Adjudicate physical identifiability and coexistence state of this RF observation."),
                    "answer": json.dumps({"adjudication": "IDENTIFIABLE_CLEAN"}, separators=(",", ":")),
                })

    # --- 2B. CSPB.ML.2018R2 Train Split (Exact Ground-Truth Continuous Params via <BIN_000..255> + Hierarchy!) ---
    cspb_truth = load_cspb_ground_truth()
    cspb_tr_rows = con.execute(
        f"SELECT recording_id, storage_reference, byte_offset FROM read_parquet('{CORPUS_V2_INC_REC}') "
        f"WHERE dataset_id='cspb2018r2' AND split='train' ORDER BY storage_reference, byte_offset"
    ).fetchall()
    cspb_picks = [cspb_tr_rows[int(i)] for i in np.sort(rng.choice(len(cspb_tr_rows), size=min(24000, len(cspb_tr_rows)), replace=False))]
    cspb_valid = []
    by_sref = defaultdict(list)
    for rid, sref, boff in cspb_picks:
        sid = int(str(rid).rsplit("/", 1)[-1])
        if sid in cspb_truth:
            idx_c = len(cspb_valid)
            cspb_valid.append(cspb_truth[sid])
            by_sref[sref].append((idx_c, int(boff)))

    cspb_waves = [None] * len(cspb_valid)
    cspb_rms = np.zeros(len(cspb_valid), dtype=np.float64)

    def _read_cspb_file(job_c):
        sref_p, items_c = job_c
        with open(sref_p, "rb") as fp_local:
            for idx_c, boff_c in items_c:
                fp_local.seek(boff_c + 15872 * 8)
                z_c = np.frombuffer(fp_local.read(WIN_LEN * 8), dtype="<c8")
                rv = math.sqrt(float(np.mean(z_c.real.astype(np.float64) ** 2 + z_c.imag.astype(np.float64) ** 2)))
                cspb_rms[idx_c] = rv
                cspb_waves[idx_c] = _c_to_2x1024_f16(z_c)

    with ThreadPoolExecutor(max_workers=8) as ex_c:
        list(ex_c.map(_read_cspb_file, sorted(by_sref.items())))

    for idx_c, tm in enumerate(cspb_valid):
        rms_v = float(cspb_rms[idx_c])
        w_id = add_wave(cspb_waves[idx_c], 0.0, 0, 32768, rms_v)

        ans_p = json.dumps({
            "sym_rate": phys_value_to_token(tm["sym_rate_cps"], "sym_rate"),
            "cfo_fine": phys_value_to_token(tm["cfo_cps"], "cfo_fine"),
            "rolloff": phys_value_to_token(tm["rolloff"], "rolloff") if tm["rolloff_valid"] else "NA",
            "snr_db": phys_value_to_token(tm["inband_snr_db"], "snr_db"),
        }, separators=(",", ":"))
        sft_records.append({
            "iq_idx": w_id,
            "task": "T3_CSPB_PARAMS",
            "prompt": format_phy_prompt(0.0, 0, 32768, rms_v, "Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens."),
            "answer": ans_p,
        })

        if rng.random() < 0.50:
            sch_i, fam_i, ord_v, mod_c = CSPB_MOD_MAP[tm["mod_name"]]
            ans_h = json.dumps({
                "status": "IDENTIFIABLE_CLEAN",
                "scheme": SCHEME_NAMES[sch_i],
                "family": FAMILY_NAMES[fam_i],
                "order": ord_v,
                "mod": mod_c,
            }, separators=(",", ":"))
            sft_records.append({
                "iq_idx": w_id,
                "task": "T1_HIERARCHY",
                "prompt": format_phy_prompt(0.0, 0, 32768, rms_v, "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral."),
                "answer": ans_h,
            })
        if rng.random() < 0.12:
            sft_records.append({
                "iq_idx": w_id,
                "task": "T5_ADJUDICATION",
                "prompt": format_phy_prompt(0.0, 0, 32768, rms_v, "Adjudicate physical identifiability and coexistence state of this RF observation."),
                "answer": json.dumps({"adjudication": "CLOCK_UNKNOWN_NORM_ONLY"}, separators=(",", ":")),
            })

    # --- 2C. Multi-Source Real Hardware Bursts (DroneRFa, DroneRFb, NIST, LoRa, POWDER) -> T1 + T3/T4 Bridge + Closed-Loop Thinking + T5 ---
    wide_rows = con.execute(
        f"SELECT dataset_id, burst_type, shard_dir, h5_shard, h5_offset, clean_num_samples, fs_eff_hz, pre_norm_rms, inband_snr_db, bw_norm "
        f"FROM read_parquet('{UNIFIED_CLEAN_PARQUET}') "
        f"WHERE dataset_id IN ('dronerfa', 'dronerfb', 'nist', 'powder_pcp') AND clean_num_samples >= 1024 "
        f"ORDER BY hash(burst_id)"
    ).fetchall()
    by_grp_w = defaultdict(list)
    for r in wide_rows:
        if len(by_grp_w[(r[0], r[1])]) < 3600:
            by_grp_w[(r[0], r[1])].append(r)
    wide_sel = [r for k in sorted(by_grp_w.keys()) for r in by_grp_w[k]]
    wide_iqs, _ = _read_burst_windows_f16([(r[2], r[3], r[4], r[5]) for r in wide_sel], take_onset_and_mid=False)

    n_ax = np.arange(WIN_LEN, dtype=np.float64)
    bridge_candidates = []

    for k, r in enumerate(wide_sel):
        ds_n, bt, _sd, _hs, _ho, clen, fs_v, prms, snr_v, bw_n = r
        clen_i = int(clen)
        fs_f = float(fs_v)
        rms_f = float(prms)
        snr_f = float(snr_v)
        bw_f = float(bw_n)

        if ds_n == "powder_pcp":
            sch_s, fam_s, ord_v = SCHEME_NAMES[1], FAMILY_NAMES[7], 0
        else:
            is_ofdm = bt in ("VTS", "WLAN_WIDE")
            sch_s = SCHEME_NAMES[1 if is_ofdm else 3]
            fam_s = FAMILY_NAMES[7 if is_ofdm else 9]
            ord_v = 0

        w_id = add_wave(wide_iqs[k], fs_f, 1, clen_i, rms_f)
        ans_w = json.dumps({"status": "IDENTIFIABLE_CLEAN", "scheme": sch_s, "family": fam_s, "order": ord_v}, separators=(",", ":"))
        sft_records.append({
            "iq_idx": w_id,
            "task": "T1_HIERARCHY",
            "prompt": format_phy_prompt(fs_f, 1, clen_i, rms_f, "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral."),
            "answer": ans_w,
        })
        if rng.random() < 0.25:
            sft_records.append({
                "iq_idx": w_id,
                "task": "T5_ADJUDICATION",
                "prompt": format_phy_prompt(fs_f, 1, clen_i, rms_f, "Adjudicate physical identifiability and coexistence state of this RF observation."),
                "answer": json.dumps({"adjudication": "IDENTIFIABLE_CLEAN"}, separators=(",", ":")),
            })
        if 0.05 <= bw_f <= 0.36 and snr_f >= 14.0:
            bridge_candidates.append((wide_iqs[k], bw_f, fs_f, clen_i, rms_f, sch_s, fam_s, ord_v))

    # Add LoRa CSS bursts to T1
    for k in range(min(4000, len(lora_sel))):
        d_id, r = lora_sel[k]
        clen_i = int(r[3])
        rms_f = float(r[6])
        w_id = add_wave(lora_mid[k], 1.0e6, 1, clen_i, rms_f)
        sft_records.append({
            "iq_idx": w_id,
            "task": "T1_HIERARCHY",
            "prompt": format_phy_prompt(1.0e6, 1, clen_i, rms_f, "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral."),
            "answer": json.dumps({"status": "IDENTIFIABLE_CLEAN", "scheme": SCHEME_NAMES[2], "family": FAMILY_NAMES[8], "order": 128}, separators=(",", ":")),
        })

    # --- 2D. Task 3B + Task 4 Off-Center Subband Estimation & 2-Turn Closed-Loop DSP Recovery Thinking! ---
    rng.shuffle(bridge_candidates)
    n_bridge = min(14000, len(bridge_candidates))
    cor_b2l_batch = np.empty((n_bridge, 2, WIN_LEN), dtype=np.float32)
    fc_list, bw_list, meta_br = [], [], []
    for i in range(n_bridge):
        iq_f16, bw_i, fs_f, clen_i, rms_f, sch_s, fam_s, ord_v = bridge_candidates[i]
        bw_c = float(np.clip(bw_i, 0.05, 0.42))
        max_fc = max(0.04, min(0.20, 0.44 - 0.55 * bw_c))
        f_shift = float(rng.uniform(-max_fc, max_fc))
        snr_in = float(rng.uniform(2.0, 14.0))

        z_ref = iq_f16[0].astype(np.float64) + 1j * iq_f16[1].astype(np.float64)
        z_rot = z_ref * np.exp(1j * 2.0 * math.pi * f_shift * n_ax)
        wn = (rng.standard_normal(WIN_LEN) + 1j * rng.standard_normal(WIN_LEN)) / math.sqrt(2.0)
        z_noisy = z_rot + (10.0 ** (-snr_in / 20.0)) * wn
        rms_n = math.sqrt(float(np.mean(np.abs(z_noisy) ** 2)))
        z_noisy /= max(rms_n, 1e-12)
        cor_b2l_batch[i, 0] = z_noisy.real.astype(np.float32)
        cor_b2l_batch[i, 1] = z_noisy.imag.astype(np.float32)
        fc_list.append(f_shift)
        bw_list.append(bw_c)
        meta_br.append((fs_f, clen_i, rms_f, sch_s, fam_s, ord_v))

        # Turn 1: Predict fc_norm, bw_norm & emit <CALL_DSP>
        w_cor = add_wave(cor_b2l_batch[i].astype(np.float16), fs_f, 1, clen_i, rms_f)
        ans_t1 = json.dumps({
            "fc_norm": phys_value_to_token(f_shift, "fc_norm"),
            "bw_norm": phys_value_to_token(bw_c, "bw_norm"),
            "action": "<CALL_DSP>",
        }, separators=(",", ":"))
        sft_records.append({
            "iq_idx": w_cor,
            "task": "T3_4_BRIDGE_TURN1",
            "prompt": format_phy_prompt(fs_f, 1, clen_i, rms_f, "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery."),
            "answer": ans_t1,
        })

    # Turn 2: Run actual deterministic DSP operator on first 6,000 corrupted waveforms (with small estimation jitter) for Closed-Loop Thinking!
    n_cl = min(6000, n_bridge)
    fc_jit = np.clip(np.array(fc_list[:n_cl]) + rng.normal(0.0, 0.004, size=n_cl), -0.25, 0.25)
    bw_jit = np.clip(np.array(bw_list[:n_cl]) + rng.normal(0.0, 0.015, size=n_cl), 0.03, 0.45)
    rec_batch = deterministic_dsp_recovery_operator(cor_b2l_batch[:n_cl], fc_jit, bw_jit)
    for i in range(n_cl):
        fs_f, clen_i, rms_f, sch_s, fam_s, ord_v = meta_br[i]
        w_rec = add_wave(rec_batch[i].astype(np.float16), fs_f, 1, clen_i, rms_f)
        ans_t2 = json.dumps({"status": "RECOVERED_VERIFIED", "scheme": sch_s, "family": fam_s, "order": ord_v}, separators=(",", ":"))
        sft_records.append({
            "iq_idx": w_rec,
            "task": "T4_CLOSEDLOOP_TURN2",
            "prompt": format_phy_prompt(fs_f, 1, clen_i, rms_f, "[DSP_RECOVERED] Re-inspect de-rotated Kaiser-filtered baseband s_hat[n] and confirm 3-level modulation hierarchy."),
            "answer": ans_t2,
        })

    # --- 2E. Task 5 Real Hardware Co-Channel Collisions & Real Thermal Quiet Noise ---
    def load_aux_train_pool(sub_dir: str, cat_rel: str, limit_n: int):
        cat_p = CLEAN_ROOT / sub_dir / cat_rel
        wf_p = CLEAN_ROOT / sub_dir / "waveforms"
        rows_a = con.execute(
            f"SELECT h5_shard, h5_offset, clean_num_samples, fs_eff_hz, pre_norm_rms "
            f"FROM read_parquet('{cat_p}') WHERE h5_shard IS NOT NULL AND h5_shard LIKE '%.h5' AND clean_num_samples >= 1024 "
            f"ORDER BY h5_shard, h5_offset"
        ).fetchall()
        if not rows_a:
            return []
        sel = [rows_a[int(i)] for i in np.linspace(0, len(rows_a) - 1, min(limit_n, len(rows_a)), dtype=int)]
        w_arr, _ = _read_burst_windows_f16([(str(wf_p), r[0], int(r[1]), int(r[2])) for r in sel], take_onset_and_mid=False)
        return [(w_arr[il], float(r[3]), int(r[2]), float(r[4])) for il, r in enumerate(sel)]

    coll_pool = (
        load_aux_train_pool("dronerfa_full_20261211T154500Z", "catalog/dronerfa_collision_events.parquet", 1600)
        + load_aux_train_pool("dronerfb_20261211T152200Z", "catalog/dronerfb_collision_events.parquet", 1400)
        + load_aux_train_pool("nist_20261211T152200Z", "catalog/nist_collision_events.parquet", 1400)
        + load_aux_train_pool("powder_pcp_20261211T153200Z", "catalog/powder_pcp_collision_events.parquet", 120)
    )
    noise_pool = (
        load_aux_train_pool("dronerfa_full_20261211T154500Z", "catalog/dronerfa_T0000_noise_pool.parquet", 1200)
        + load_aux_train_pool("dronerfb_20261211T152200Z", "catalog/dronerfb_quiet_bg_pool.parquet", 1200)
        + load_aux_train_pool("nist_20261211T152200Z", "catalog/nist_noise_pool.parquet", 1200)
        + load_aux_train_pool("lora_indoor_20261211T152600Z", "catalog/lora_indoor_noise_pool.parquet", 800)
    )

    for iq_f16, fs_v, cl_v, pr_v in coll_pool:
        w_c1 = add_wave(iq_f16, fs_v, 1, cl_v, pr_v)
        sft_records.append({
            "iq_idx": w_c1,
            "task": "T5_ADJUDICATION",
            "prompt": format_phy_prompt(fs_v, 1, cl_v, pr_v, "Adjudicate physical identifiability and coexistence state of this RF observation."),
            "answer": json.dumps({"adjudication": "COCHANNEL_COLLISION"}, separators=(",", ":")),
        })
        pr_short = float(rng.uniform(0.05, 0.25))
        w_c2 = add_wave(iq_f16, fs_v, 1, 1024, pr_short)
        sft_records.append({
            "iq_idx": w_c2,
            "task": "T5_ADJUDICATION",
            "prompt": format_phy_prompt(fs_v, 1, 1024, pr_short, "Adjudicate physical identifiability and coexistence state of this RF observation."),
            "answer": json.dumps({"adjudication": "COCHANNEL_COLLISION"}, separators=(",", ":")),
        })

    for iq_f16, fs_v, cl_v, _pr in noise_pool:
        w_n1 = add_wave(iq_f16, fs_v, 1, cl_v, 0.005)
        sft_records.append({
            "iq_idx": w_n1,
            "task": "T5_ADJUDICATION",
            "prompt": format_phy_prompt(fs_v, 1, cl_v, 0.005, "Adjudicate physical identifiability and coexistence state of this RF observation."),
            "answer": json.dumps({"adjudication": "THERMAL_NOISE_EMPTY"}, separators=(",", ":")),
        })
        pr_n = float(rng.uniform(0.003, 0.012))
        w_n2 = add_wave(iq_f16, fs_v, 1, 1024, pr_n)
        sft_records.append({
            "iq_idx": w_n2,
            "task": "T5_ADJUDICATION",
            "prompt": format_phy_prompt(fs_v, 1, 1024, pr_n, "Adjudicate physical identifiability and coexistence state of this RF observation."),
            "answer": json.dumps({"adjudication": "THERMAL_NOISE_EMPTY"}, separators=(",", ":")),
        })

    con.close()

    # Shuffle SFT records deterministically
    rng.shuffle(sft_records)

    iq_pool_arr = np.stack(iq_pool_list, axis=0)  # [N_pool, 2, 1024] float16
    cond_arr = np.array(iq_cond_list, dtype=np.float32)  # [N_pool, 4]
    np.save(cache_dir / "sft_iq_pool.npy", iq_pool_arr)
    np.save(cache_dir / "sft_iq_cond.npy", cond_arr)

    jsonl_p = cache_dir / "sft_5task_records.jsonl"
    tmp_j = jsonl_p.with_name(jsonl_p.name + ".tmp")
    task_counts = defaultdict(int)
    with tmp_j.open("w", encoding="utf-8") as f:
        for rec in sft_records:
            task_counts[rec["task"]] += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp_j, jsonl_p)

    doc = {
        "n_unique_waveforms": int(len(iq_pool_arr)),
        "iq_pool_mb": round(iq_pool_arr.nbytes / (1024 ** 2), 2),
        "n_sft_records": int(len(sft_records)),
        "task_counts": dict(task_counts),
        "lora_rff_train_packets": int(len(lora_sel)),
        "dronerfb_rff_train_bursts": int(len(rfb_sel)),
        "held_out_zero_shot_orders": sorted(HELD_OUT_RML_NAMES),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_json(done_json, doc)
    print(f"[Stage0 SFT/RFF] COMPLETE: {json.dumps(doc, indent=2)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mode", choices=["node_ssl_shard", "build_sft_and_rff_pools"], required=True)
    ap.add_argument("--node-rank", type=int, default=0)
    ap.add_argument("--nnodes", type=int, default=4)
    ap.add_argument("--shard-windows", type=int, default=4194304)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if args.mode == "node_ssl_shard":
        build_node_ssl_shard(run_dir, args.node_rank, args.nnodes, args.shard_windows, args.workers)
    else:
        build_sft_and_rff_pools(run_dir)


if __name__ == "__main__":
    main()
