#!/usr/bin/env python3
"""Download RadioThink checkpoints and evaluation datasets from Hugging Face Hub."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha256_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(base_dir: Path, expected: dict, group_name: str) -> None:
    if not expected:
        raise ValueError(f"Empty checksum table for {group_name}")
    issues = []
    for rel_path, meta in sorted(expected.items()):
        fp = base_dir / rel_path
        if not fp.is_file():
            issues.append(f"missing {rel_path}")
            continue
        size = fp.stat().st_size
        if size != int(meta["bytes"]):
            issues.append(f"size mismatch on {rel_path} ({size} != {meta['bytes']})")
            continue
        digest = sha256_digest(fp)
        if digest != str(meta["sha256"]):
            issues.append(f"checksum mismatch on {rel_path}")
    if issues:
        detail = "\n  ".join(issues[:15])
        raise RuntimeError(f"File check failed for {group_name} ({len(issues)} errors):\n  {detail}")
    print(f"Checked {len(expected)} files in {base_dir} ({group_name}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download RadioThink model weights and evaluation splits.")
    parser.add_argument("--checksums", type=Path, default=ROOT / "configs/checksums.json")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--dataset-only", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Check existing local files without downloading.")
    args = parser.parse_args()

    spec = json.loads(args.checksums.read_text(encoding="utf-8"))
    do_models = not args.dataset_only
    do_data = not args.models_only

    if not args.check_only:
        from huggingface_hub import snapshot_download

        if do_models:
            m = spec["model_repo"]
            print(f"Fetching {m['repo_id']} -> {args.weights_dir} ...")
            snapshot_download(
                repo_id=m["repo_id"],
                repo_type="model",
                revision=m.get("revision"),
                local_dir=str(args.weights_dir),
            )
        if do_data:
            d = spec["dataset_repo"]
            print(f"Fetching datasets/{d['repo_id']} -> {args.data_dir} ...")
            snapshot_download(
                repo_id=d["repo_id"],
                repo_type="dataset",
                revision=d.get("revision"),
                local_dir=str(args.data_dir),
            )

    if do_models:
        check_files(args.weights_dir, spec["model_repo"]["files"], "model_repo")
    if do_data:
        check_files(args.data_dir, spec["dataset_repo"]["files"], "dataset_repo")


if __name__ == "__main__":
    main()
