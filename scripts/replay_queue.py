#!/usr/bin/env python3
"""Replay dynamic-batching GPU Poisson arrivals across Open-Loop, GRPO, and Exhaustive policies."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from radiothink.queue_sim import simulate_dynamic_batch_queue


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-GPU dynamic-batching Poisson queue simulation.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/queue_v100.json")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    arc = np.load(args.data_dir / "predictions/frozen_eval_archive.npz", allow_pickle=False)
    cl_meta_p = args.data_dir / "evaluation/b210_40frame_clusters.json"
    stream_ord = np.arange(len(arc["b210__grpo_4b__lock"]), dtype=np.int64)
    if cl_meta_p.is_file():
        cl_meta = json.loads(cl_meta_p.read_text(encoding="utf-8"))
        if "capture_stream_order" in cl_meta:
            stream_ord = np.asarray(cl_meta["capture_stream_order"], dtype=np.int64)
    pol_cfg = cfg["policies"]

    out = []
    for lam in cfg["arrival_rates_scenes_per_s"]:
        row = {"lambda_scenes_per_s": lam}
        for key in ("open_loop", "grpo_4b", "exhaustive_4subband"):
            t = pol_cfg[key]
            row[key] = simulate_dynamic_batch_queue(
                lam,
                arc[f"b210__{key}__lock"][stream_ord],
                arc[f"b210__{key}__probes"][stream_ord],
                t["batch1_mean_s"],
                t["frame16_mean_s"],
                t["frame16_p95_s"],
                n_arrivals=cfg["num_arrivals"],
                b_max=cfg["max_micro_batch_size"],
                seed=cfg["seed"],
            )
        out.append(row)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
