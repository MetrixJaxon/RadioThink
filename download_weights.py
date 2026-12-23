"""Download and check RadioThink weights, base backbone, and validation data."""
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "RELEASE_MANIFEST.json"
MERLIN_REPO = "eye1patch/merlin"
MERLIN_REV = "6e4e02bef1793bef80705e1bd25bcb27a2594de5"
MERLIN_SHA256 = "7c589da54c1fed1c1128ed887af09e98c9e5aad68ef200116761b459497d52c2"
MINIMAL_RUNS = ("t3_lora4103", "t3_grpo4103", "t4_lora4231", "t4_grpo4231", "t3_small", "t4_small")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def required_model_map(manifest: dict, profile: str, with_base: bool) -> dict:
    files = manifest["repositories"]["hf_model"]["files"]
    keep_all = lambda p: (
        p in ("runtime/encoder.pt", "runtime/grpo.pt")
        or p.startswith(("config/", "weights/trees/", "runtime/base/"))
        or (p.startswith("upstream/v4/") and p.endswith(("/best.pt", "/complete.json")))
        or (p.startswith("weights/t") and p.endswith(("/best.pt", "/done.json", "/meta.json")))
    )
    keep_min = lambda p: keep_all(p) and (
        not p.startswith("weights/t")
        or p.startswith("weights/trees/")
        or p.split("/")[1] in MINIMAL_RUNS
    )
    pred = {"full": keep_all, "minimal": keep_min}[profile]
    req = {f"model/{p}": meta for p, meta in files.items() if pred(p)}
    if with_base:
        bb = manifest["repositories"]["hf_backbone_binary"]
        req["model/runtime/base/weights/merlin/pytorch_model.bin"] = {"sha256": bb["sha256"], "bytes": int(bb["bytes"])}
    return req


def verify_installation(model_dir: Path, dataset_dir: Path, manifest: dict, profile="full", require_base=True, verify_dataset=False) -> dict:
    req = {}
    for k, meta in required_model_map(manifest, profile, require_base).items():
        req[model_dir / k[6:]] = (k, meta["sha256"], int(meta["bytes"]))

    for t in ("3", "4"):
        sp = model_dir / f"config/sealed{t}.json"
        seal = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {"models": {}}
        runs = [m for m in seal["models"] if profile == "full" or m in MINIMAL_RUNS]
        for m in runs:
            p = model_dir / "weights" / m / "best.pt"
            req.setdefault(p, (f"model/weights/{m}/best.pt", seal["models"][m]["hash"], 0))

    if verify_dataset:
        for rel, meta in manifest["repositories"]["hf_dataset"]["files"].items():
            req[dataset_dir / rel] = (f"validation_data/{rel}", meta["sha256"], int(meta["bytes"]))

    missing = [label for p, (label, _, _) in sorted(req.items(), key=lambda x: x[1][0]) if not p.is_file()]
    mismatched = [
        f"{label} (sha256={sha256_file(p)[:12]} bytes={p.stat().st_size})"
        for p, (label, exp_sha, exp_sz) in sorted(req.items(), key=lambda x: x[1][0])
        if p.is_file() and (sha256_file(p) != exp_sha or (exp_sz > 0 and p.stat().st_size != exp_sz))
    ]
    checked_paths = {p.resolve() for p in req if p.is_file()}
    extra = [p for p in model_dir.rglob("*") if p.is_file() and p.resolve() not in checked_paths] if model_dir.is_dir() else []

    if missing or mismatched:
        msg = [f"FAIL [{profile}]: verified={len(req)-len(missing)-len(mismatched)} missing={len(missing)} mismatched={len(mismatched)}"]
        msg += [f"  MISSING: {x}" for x in missing[:20]]
        msg += [f"  MISMATCH: {x}" for x in mismatched[:20]]
        raise RuntimeError("\n".join(msg))

    n_ok = len(req)
    print(f"PASS [{profile}]: {n_ok} required files verified by SHA-256 (untracked_local_files={len(extra)}).")
    return {"verified": n_ok, "missing": missing, "mismatched": mismatched, "untracked": len(extra)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-repo", default="erskine/RadioThink")
    ap.add_argument("--dataset-repo", default="erskine/RadioThink")
    ap.add_argument("--model-revision", default=None)
    ap.add_argument("--dataset-revision", default=None)
    ap.add_argument("--with-dataset", action="store_true")
    ap.add_argument("--skip-base", action="store_true")
    ap.add_argument("--profile", choices=["full", "minimal"], default="full")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    m_rev = args.model_revision or manifest["repositories"]["hf_model"]["revision"]
    d_rev = args.dataset_revision or manifest["repositories"]["hf_dataset"]["revision"]

    if not args.verify_only:
        from huggingface_hub import hf_hub_download, snapshot_download

        allow = (
            ["config/*", "runtime/*", "upstream/*", "weights/trees/*", *[f"weights/{m}/*" for m in MINIMAL_RUNS]]
            if args.profile == "minimal"
            else None
        )
        snapshot_download(
            repo_id=args.model_repo,
            repo_type="model",
            revision=m_rev,
            local_dir=str(ROOT / "model"),
            allow_patterns=allow,
            ignore_patterns=["README.md", ".gitattributes", "assets/*"],
        )
        base_bin = ROOT / "model/runtime/base/weights/merlin/pytorch_model.bin"
        if not args.skip_base and (not base_bin.is_file() or sha256_file(base_bin) != MERLIN_SHA256):
            hf_hub_download(repo_id=MERLIN_REPO, filename="pytorch_model.bin", revision=MERLIN_REV, local_dir=str(base_bin.parent))
        if args.with_dataset:
            snapshot_download(
                repo_id=args.dataset_repo,
                repo_type="dataset",
                revision=d_rev,
                local_dir=str(ROOT / "validation_data"),
                ignore_patterns=["README.md", ".gitattributes", "assets/*"],
            )

    check_ds = args.with_dataset or (args.verify_only and (ROOT / "validation_data/benchmarks").is_dir())
    try:
        verify_installation(ROOT / "model", ROOT / "validation_data", manifest, args.profile, not args.skip_base, check_ds)
    except Exception as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
