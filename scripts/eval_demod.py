#!/usr/bin/env python3
"""Evaluate RRC matched-filter EVM and hard-decision SER on simultaneous USRP B210 OTA captures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from radiothink.demod import evaluate_demod_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline symbol demodulation on simultaneous B210 OTA captures.")
    parser.add_argument("--scenes-npz", type=Path, default=ROOT / "data/evaluation/test_b210_simultaneous_300.npz")
    parser.add_argument("--demod-meta", type=Path, default=ROOT / "data/evaluation/test_b210_simultaneous_300_demod_meta.npz")
    parser.add_argument("--predictions-npz", type=Path, default=None, help="NPZ output from infer.py (uses ground-truth fc/bw if omitted).")
    args = parser.parse_args()

    scenes = np.load(args.scenes_npz, allow_pickle=False)
    meta = {k: v for k, v in np.load(args.demod_meta, allow_pickle=False).items()}

    if args.predictions_npz is not None:
        pred = np.load(args.predictions_npz, allow_pickle=False)
        n = len(pred["fc_hat"])
        fc_hat = pred["fc_hat"]
        bw_hat = pred["bw_hat"]
        lock_mask = (pred["pred_subband"] == scenes["soi_slot"][:n]).astype(np.int64)
        obs_iq = scenes["obs_iq"][:n]
        meta = {k: (v[:n] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(scenes["soi_slot"]) else v) for k, v in meta.items()}
    else:
        obs_iq = scenes["obs_iq"]
        fc_hat = scenes["soi_fc"]
        bw_hat = scenes["soi_bw"]
        lock_mask = np.ones(len(fc_hat), dtype=np.int64)

    res = evaluate_demod_batch(obs_iq, fc_hat, bw_hat, lock_mask, meta)
    summary = {k: v for k, v in res.items() if not k.startswith("per_sample_")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
