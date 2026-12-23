# Reproducibility & Verification Guide

This document defines what can be verified offline on a CPU in seconds, what can be executed on the released validation I/Q waveform slices, and the exact scope of provenance-bound caching and waveform reconstruction.

---

## 1. Three Independent Verification Levels

Start with **Check 1** to inspect reported benchmark statistics, panel stratifications, and paired cluster bootstrap intervals directly from saved per-window and per-item archives.

| Check | Command (from repository root) | Hardware / Network Needed | What This Check Establishes |
| :--- | :--- | :--- | :--- |
| **1. Offline Statistical Score Check** | `python recheck_results.py` | CPU only (`numpy>=1.26`), **no GPU, no weights, no API keys** | Recomputes dual-seed summary rows (`results/01_主结果.csv`), verifies the `74` RadioML + `1,126` RRC-generated row index on mixed-source T4 (`archival_t4_row_index.csv`), checks all 34 rows and 10,000-draw cluster bootstrap CIs of the 17-model Symmetric 7-Candidate LLM benchmark (`02_同题对照.csv`) plus the 149-item prompt-range sensitivity check (`tables/12_T3越界题149题敏感性.csv`), 486 ablation entries (`03_支路消融.csv`), 1,440 USRP B210 decisions (`05_B210配对检验.csv`), and supplementary tables (`S1`, `S4`). |
| **2. Blind Inference on Released I/Q Slices** | `python run.py recover validation_data/iq_samples/val_b210_single_window_iq.npy example_t4.npz` | CUDA GPU (`>=16 GB` VRAM) for 4B models, or CPU for `--model small --cpu` | Executes end-to-end RMS normalization, encoding, physical candidate extraction, prefix KV caching, and active DSP refinement on real validation waveforms (`[N, 2, 1024]` or `[N, 4, 2, 1024]`). Pass a fresh `.npz` output path each run. |
| **3. 11-Route Runtime Smoke Test** | `python smoke.py --all` | CUDA GPU + downloaded checkpoints | Exercises all 11 CLI execution routes (`estimate`, `recover`, `stream`; primary & `--replicate` seeds; `dev`, `never`, `always` budgets; `grpo` & `sft`) on disposable synthetic signals and verifies output invariants. Does not measure benchmark accuracy. |

### Minimal CPU Score Check (Clean Checkout)

Run Python **without** `-O` so assertions remain active:

```bash
python -m pip install "numpy>=1.26"
python recheck_results.py
```

### Full Weight Setup & Waveform Example Inference

```bash
python -m pip install -r requirements.txt
python download_weights.py --with-dataset
python run.py estimate validation_data/iq_samples/val_b210_single_window_iq.npy example_t3.npz
python run.py recover validation_data/iq_samples/val_b210_single_window_iq.npy example_t4.npz
python run.py stream validation_data/iq_samples/val_ota_four_window_stream_iq.npy example_stream.npz
```

> **Disk & Base Backbone Requirement**: [`erskine/RadioThink`](https://huggingface.co/erskine/RadioThink) contains `1.89 GB` (`1.76 GiB`) of RadioThink encoder, projector, LoRA, policy, physical estimator, and calibration files. For 4B inference, `download_weights.py` also downloads the pinned base binary (`pytorch_model.bin`, **`8.44 GB` / `7.86 GiB`**, SHA-256 `7c589da54c1fed1c1128ed887af09e98c9e5aad68ef200116761b459497d52c2`) from [`eye1patch/merlin` @ `6e4e02be`](https://huggingface.co/eye1patch/merlin/tree/6e4e02bef1793bef80705e1bd25bcb27a2594de5) and checks required SHA-256 digests (including `best.pt`, `done.json`, and `meta.json`) against [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json). Both `--profile full` and `--profile minimal` include `t3_small` and `t4_small` for CPU control runs.

---

## 2. Input, Budget, and Per-Script Caching Scope

### Raw I/Q Input Enforcement
- Public inference (`run.py` / `model/infer41.py` / `model/src/live41.py`) accepts **only** floating-point I/Q arrays of shape `[N, 2, 1024]` (`estimate`, `recover`) or `[N, 4, 2, 1024]` (`stream`).
- Production `RFBackbone.rf()` (`model/src/net41.py`) defaults to `allow_preencoded=False` and raises `ValueError` on `[N, 81, 2560]` tensors; pre-encoded token caches require explicit opt-in (`allow_preencoded=True`) in `fit3.py`, `fit4.py`, and `rollout.py`. *(Note: Frozen historical copies under `experiments/ablations/src/` intentionally retain the legacy shape-passthrough logic for token-masking replay — see `experiments/ablations/src/README.md`.)*

### Online Threshold (`dev`) vs. Offline Fixed-Budget (`exact50`)
- `--model grpo --budget dev` applies the development-calibrated scalar utility threshold per window, so secondary DSP call rates vary across domains (`51.39%` on USRP B210 T4, `55.29%` on Mixed-Source Single-Carrier T4, `59.89%` on Virtual SDR T4).
- `exact50` is an offline whole-panel protocol ranking all $N$ windows by predicted utility and selecting top $N/2$ (`50.0%`) across the full panel (`eval_4gpu.py`, `recheck_results.py`).

### Exact Scope of Provenance-Bound Caching Across Scripts
- **`experiments/comparison/src/eval_4gpu.py` and `model/src/predict41.py` (Primary Batch Evaluators)**: Never skip inference on filename existence alone. Companion `.provenance.json` sidecars bind the input I/Q SHA-256, checkpoint & runtime encoder SHA-256 digests, **the saved prediction `.npz` file's own SHA-256 (`output_sha256`)**, and (`eval_4gpu.py`) exact output field names, shapes, and dtypes. `summarize_all()` additionally verifies both input and output SHA-256 digests before aggregating scores.
- **`model/src/controls41.py` and `model/src/rollout.py` (Training/Control Helpers)**: Require `--resume` and verify input-array SHA-256 (`controls41.py`) or parent-checkpoint SHA-256 + split/offset (`rollout.py`).
- **`experiments/ablations/src/` (Historical Ablation Snapshot)**: Retains original cluster filename-resume behavior as an unmodified historical record; do not reuse old scratch directories when running historical ablation scripts.

---

## 3. Scope of Offline Checks vs. Waveform Reconstruction

- `python recheck_results.py` verifies published statistics and bootstrap intervals from saved per-window/per-item evaluation archives; it does not retrain models, call external LLM APIs, or re-run 4B waveform inference.
- The full mixed T4 panel and its 150-item subset require the upstream validation pool (`task1_hierarchy_panel.npz` in `--val-panels-dir`). The released row index documents the 74 RadioML-derived references. It cannot reconstruct their waveforms.

### Rebuild the two virtual panels and 1,126 generated T4 rows on CPU

Run from the GitHub checkout, using a new output directory. Python 3.11 and the numerical package versions in `environment/versions.json` are recommended for checking exact I/Q file digests.

```bash
python -m pip install "numpy==1.26.4" "scipy==1.11.4"
python experiments/comparison/src/build_benchmarks.py --public-only --output-dir public_rebuild
```

The public mode uses `model/upstream/v4/src/simulator.py`. It reconstructs both virtual panels from seeds 2026122388 and 2026122399. For mixed T4 (seed 2026122355) it advances the same random stream through the channel draws associated with the 74 unavailable references, then keeps only the 1,126 RRC-generated rows. Use `archival_sc_t4_rrc_only_iq.npy` for blind inference. The separate `archival_sc_t4_rrc_only_targets.npz` contains the reference data and the original zero-based `row_id` values for scoring. The partial archive cannot stand in for the full 1,200-window panel or 150-item comparison.

After generation, the command checks both virtual evaluation I/Q file digests against the archived server inventory, checks the virtual labels and groups, and checks RRC row IDs, targets and groups against the released tables. A digest mismatch can depend on the numerical environment. Compressed target files may also differ in ZIP metadata across operating systems. A successful check covers the released subset only. It does not run model inference or establish training-set separation. See `panel_provenance.json` for the file list and overlap-check status.

For a full GPU evaluation in the public repository layout, pass `--rt41-dir model --rt4-dir model/upstream/v4` to `eval_4gpu.py`. It sets `RT4` before importing model code and defaults `RUNTIME` to `model/runtime`. Use the complete panel directory and all required weights. The standalone summary also checks the recorded task, run, policy, and tag against the expected prediction filename.
