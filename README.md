# RadioThink: Physics-Anchored Active Signal Processing Refinement for Blind RF Signal Estimation and Subband Waveform Recovery

[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-yellow)](https://huggingface.co/erskine/RadioThink)
[![Validation Data on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Validation%20Subset-blue)](https://huggingface.co/datasets/erskine/RadioThink)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Reference implementation, evaluation archives, and offline verification suite for **RadioThink**, a physics-anchored multimodal language-model framework with cost-aware active digital signal processing (DSP) refinement for blind physical-layer radio frequency (RF) perception, fine-grained parameter estimation, and coherent subband waveform recovery.

- **Trained Model Checkpoints**: [`https://huggingface.co/erskine/RadioThink`](https://huggingface.co/erskine/RadioThink)
- **Validation Benchmark Subset**: [`https://huggingface.co/datasets/erskine/RadioThink`](https://huggingface.co/datasets/erskine/RadioThink)
- **Verification & Protocol Guides**: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) · [`PROTOCOLS.md`](PROTOCOLS.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json)

<p align="center">
  <img src="assets/overview.png" width="96%" alt="RadioThink Framework Overview" />
</p>

---

## How to Check the Reported Results (Start Here)

The public release provides three independent verification checks. Start with **Check 1** to inspect selected reported statistics, cross-table consistency, and paired cluster bootstrap intervals on a CPU without downloading model weights or GPU dependencies:

| Check | Command (from repository root) | What the Check Establishes |
| :--- | :--- | :--- |
| **1. Published Scores (CPU Only)** | `python recheck_results.py` | Uses `numpy` and saved evaluation records under `results/` to recompute selected reported statistics, verify cross-table consistency (including mixed-source T4 stratification and the 149-item T3 prompt-range check), and verify 10,000-draw paired cluster bootstrap intervals. Requires **no GPU, no model download, and no API access**. |
| **2. Blind Inference on Example Waveforms** | `python run.py recover validation_data/iq_samples/val_b210_single_window_iq.npy example_t4.npz` | Runs the sealed model on released raw `[N, 2, 1024]` / `[N, 4, 2, 1024]` validation I/Q slices. The example slices cover a compact subset of test material; pass a fresh `.npz` output path each time. |
| **3. 11-Route CUDA Smoke Test** | `python smoke.py --all` | Exercises all 11 CLI inference routes (`estimate`, `recover`, `stream`; primary & replicate seeds; `dev`, `never`, `always` budgets; `grpo` & `sft`) on disposable synthetic I/Q tensors to verify runtime execution and output invariants. |

Minimal clean-checkout score check (run Python **without** `-O` so assertions are active):

```bash
python -m pip install "numpy>=1.26"
python recheck_results.py
```

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full details on offline score verification vs. waveform-level panel reconstruction, and [`PROTOCOLS.md`](PROTOCOLS.md) for the exact input representation, encoder-sharing status, and readout source of every baseline.

---

## System Architecture

Non-cooperative RF perception and coherent baseband recovery under blind reception (with receiver sampling rate, carrier frequency offset, and front-end gain withheld at inference) face an inherent trade-off between carrier-phase fidelity and secondary DSP latency. **RadioThink** addresses this across three coupled modules:

<p align="center">
  <img src="assets/architecture.png" width="96%" alt="RadioThink Three-Stage Model Architecture" />
</p>

1. **Multi-Domain RF Representation (`RadioMind`)**: Applies per-window root-mean-square (RMS) normalization and masked latent distillation (`encoder.pt`) across `32,498,390` non-overlapping 1024-sample complex I/Q windows from seven RF corpora, concatenating `65` temporal patch tokens with `8` Welch log-power spectral density (PSD) tokens and `8` squared-envelope cyclostationary spectral tokens.
2. **Physics-Anchored Cross-Modal Fusion (`RadioBridge`)**: Embeds bounded first-pass physical candidate banks alongside multi-domain RF soft tokens inside a LoRA-adapted Qwen3-4B backbone (`grpo.pt` + task LoRA checkpoints) for single-pass estimation while preserving a resident 103-token prefix key-value (KV) cache.
3. **Decoupled Cost-Aware Active DSP Refinement (`RadioThink`)**: Freezes the supervised readout trunk and forks a lightweight final-layer policy branch trained via cost-penalized Group-Relative Policy Optimization (GRPO), selectively triggering second-pass cyclostationary zoom or matched-filter harmonic locking only when expected physical gain exceeds observation cost, reusing the cached prefix via a 5-token incremental suffix update.

---

## Pretraining Corpus & Downstream Evaluation Suites

<p align="center">
  <img src="assets/corpus_curation.png" width="56%" alt="Corpus Construction and Benchmark Curation" />
  <img src="assets/taxonomy.png" width="40%" alt="17-Subtask RF-Bench Taxonomy" />
</p>

Pretraining and downstream evaluation panels have distinct provenance and grouping structures (see [`PROTOCOLS.md`](PROTOCOLS.md) for full panel-by-panel mapping):

- **Seven-Source Pretraining Corpus**: Curates `33,426,159,861` cleaned complex baseband samples across `758,187` strictly train-split bursts from *DroneRFa*, *DroneRFb*, *NIST Wireless*, *LoRa Indoor*, *CSPB.ML.2018R2*, *RadioML 2018.01A*, and *POWDER PCP*, yielding `32,498,390` non-overlapping full 1024-sample pretraining windows (`33,278,351,360` windowed samples) sampled under tempered square-root balancing ($\alpha = 0.5$). Upstream dataset citations and public download URLs are documented on [`datasets/erskine/RadioThink`](https://huggingface.co/datasets/erskine/RadioThink).
- **Three Blind Downstream Evaluation Suites** (receiver metadata withheld at inference):
  1. **Archival T3 & Mixed-Source Single-Carrier T4**:
     - **Archival Parameter Estimation (`T3 / archive`)**: `2,400` center-1024 windows across `1,251` group-isolated CSPB validation records.
     - **Mixed-Source Single-Carrier Subband Recovery (`T4`, archived ID `archival_sc`)**: `1,200` windows across `637` group IDs, comprising **`74` RadioML-derived reference waveforms** (`6.17%`, `74` singleton groups, $f_s = 1.0$ MHz) and **`1,126` RRC-generated reference waveforms** (`93.83%`, synthesized from random symbols with root-raised-cosine pulse shaping across $f_s \in \{1.0, 1.5, 2.0\}$ MHz and grouped into `563` index-based pairs `400000 + i // 2`), both subjected to controlled carrier offset, phase random walk, noise, and optional spur injection (`results/calibrated/archival_t4_row_index.csv`). Under global Exact-50% allocation (`600 / 1,200` calls per seed), stratified recovery improves from `0.9471 → 0.9836` (`18.24%` calls) on the 74 RadioML-derived windows and from `0.7664 → 0.8066` (`52.09%` calls) on the 1,126 generated windows (`0.7776 → 0.8175` overall). *(An out-of-distribution `1,200`-window / `1,200`-group multicarrier OFDM/FHSS boundary diagnostic is archived separately in `results/S1_边界压力测试.csv`.)*
  2. **Virtual SDR Receivers (`virtual_sdr`)**: Held-out simulated direct-conversion AD9361 receiver cohorts (`4,096` windows across `64` virtual front ends per task) with phase noise, I/Q gain-phase imbalance, nonlinear compression, and local oscillator spurs.
  3. **Over-the-Air USRP B210 Hardware Captures (`b210`)**: Real RF transmissions (`360` windows across `25` T3 capture frames and `24` T4 capture frames; on the released B210 T4 panel, $f_s$ comprises `180` windows at `1.0 MHz` and `180` windows at `2.0 MHz`).

<p align="center">
  <img src="assets/b210_hardware.png" width="42%" alt="Live USRP B210 Hardware Setup" />
  <img src="assets/budget_curves.png" width="54%" alt="Active Observation Budget Curves" />
</p>

### Primary Active DSP Scheduling Benchmark (Dual-Seed Means)

*(Note: In this scheduling benchmark, `Uncertainty / Spread Cascade (50%)` and `Equal-Budget Random (50%)` evaluate scheduling rules over the shared `RadioThink-4B` first- and second-pass readouts; standalone non-neural rules are evaluated in the Multi-LLM benchmark below — see [`PROTOCOLS.md`](PROTOCOLS.md).)*

| Benchmark Suite | First-Pass (0%) | Uncertainty / Spread Cascade (50%) | Equal-Budget Random (50%) | RadioThink-4B (Exact-50%) | RadioThink-4B (Dev-Threshold) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Parameter Est. (`Err. ↓`) — Archival CSPB (`2,400`, `1,251` groups)** | 0.3678 | 0.2730 | 0.2927 | **0.2677** | **0.2631** |
| **Parameter Est. (`Err. ↓`) — Virtual SDR (`4,096`, `64` RXs)** | 0.3737 | 0.3064 | 0.2945 | **0.2699** | **0.2289** |
| **Parameter Est. (`Err. ↓`) — USRP B210 (`360`, `25` frames)** | 0.4285 | 0.3699 | 0.3521 | **0.3221** | **0.3028** |
| **Subband Recovery (`Corr. ↑`) — Mixed-Source Single-Carrier (`1,200`, `637` groups)** | 0.7776 | 0.7950 | 0.7985 | **0.8175** | **0.8178** |
| **Subband Recovery (`Corr. ↑`) — Virtual SDR (`4,096`, `64` RXs)** | 0.7292 | 0.7570 | 0.7565 | **0.7800** | **0.7830** |
| **Subband Recovery (`Corr. ↑`) — USRP B210 (`360`, `24` frames)** | 0.7664 | 0.8350 | 0.8479 | **0.9287** | **0.9287** |

### Symmetric Seven-Candidate Multi-LLM Benchmark

Under the symmetric seven-candidate physical prompt protocol (`experiments/comparison/src/fair_7cand_protocol.py`, `results/02_同题对照.csv`), standalone deterministic physical rules (`Coarse PSD / Cyclo. Rule`, `Max-Margin Harmonic Rule`) and thirteen general-purpose language models across five model families (`GPT-5.6-Luna`, `GPT-6-Astra`, `GPT-6.1-Sol`, `GPT-6.2-Astra`; `Claude-Haiku-5.5`, `Claude-Sonnet-5.5`, `Claude-Opus-5.5`, `Claude-Opus-5.6`; `Gemini-4-Flash`, `Gemini-4-Pro`; `DeepSeek-V4-Flash`, `DeepSeek-V4-Pro`; `Qwen3-4B-Instruct`) receive the exact same $K_0=7$ first-pass physical carrier candidates (`0` JSON decoding failures across 6,000 responses) on matched `N=150` (`150` CSPB items on T3; `8` RadioML-derived + `142` RRC-generated items on T4) and USRP B210 (`N=50` per task) subsets, alongside a 149-item T3 prompt-range sensitivity check (`results/tables/12_T3越界题149题敏感性.csv`) and an 18-model coarse-anchor sensitivity audit (`results/S4_粗锚点敏感性对照.csv`).

<p align="center">
  <img src="assets/b210_cases.png" width="96%" alt="Live USRP B210 Physical Recovery and Multi-LLM Case Analysis" />
</p>

---

## Repository Structure

```text
RadioThink/
├── assets/                   # Framework overview, architecture, corpus, and hardware figures
├── run.py                    # Offline waveform inference CLI (estimate / recover / stream)
├── download_weights.py       # Pinned downloader & SHA-256 verifier against RELEASE_MANIFEST.json
├── smoke.py                  # End-to-end CUDA inference smoke test across 11 call routes
├── recheck_results.py        # CPU-only statistical verifier for benchmark summary tables
├── REPRODUCIBILITY.md        # Step-by-step verification tiers, budget modes, and reconstruction scope
├── PROTOCOLS.md              # Per-model input representation, encoder sharing, and panel disambiguation
├── CHANGELOG.md              # Audit log of benchmark replacements, protocol updates, and code fixes
├── RELEASE_MANIFEST.json     # Pinned revisions and SHA-256 digests across code, weights, and data
├── requirements.txt          # Python package dependencies for GPU inference
├── environment/              # Verified software & hardware environment manifest
├── model/                    # RadioThink v4.1 inference engine, configs, and policy modules
│   ├── infer41.py            # Sealed checkpoint loader and raw-waveform active observation runner
│   ├── config/               # Calibration statistics, thresholds, and SHA-256 code/weight seals
│   ├── src/                  # Multi-domain fusion, LoRA trunk, GRPO policy, and metrics
│   └── upstream/v4/          # Physical feasibility estimators, DSP operators, and sealed legacy modules
├── training/                 # Pretraining and alignment pipelines (with archival cluster configs)
├── experiments/              # Evaluation suites (see subdirectory READMEs for active vs. historical code)
│   ├── b210/src/             # USRP B210 hardware evaluation & archived v2 multi-task scripts
│   ├── comparison/src/       # Symmetric 7-candidate protocol, benchmark builder, and archived v2 runners
│   └── ablations/src/        # Frozen historical source snapshot of the 114-entry ablation campaign
└── results/                  # Summary tables, per-window/per-item archives, bootstrap records, and figures
```

---

## Installation & Weight Setup (For CUDA Waveform Inference)

1. **Install Python dependencies** (verified with Python 3.11+, PyTorch 2.6.0 CUDA):
   ```bash
   git clone https://github.com/MetrixJaxon/RadioThink.git
   cd RadioThink
   python -m pip install -r requirements.txt
   ```
2. **Download and SHA-256 verify checkpoints + validation subset**:
   - Downloads ~1.89 GB (`1.76 GiB`) of RadioThink checkpoints from [`erskine/RadioThink`](https://huggingface.co/erskine/RadioThink), the pinned **8.44 GB** (`7.86 GiB`) base binary (`pytorch_model.bin`) from [`eye1patch/merlin` @ `6e4e02be`](https://huggingface.co/eye1patch/merlin/tree/6e4e02bef1793bef80705e1bd25bcb27a2594de5), and the compact validation subset (`~8.5 MiB`) from [`datasets/erskine/RadioThink`](https://huggingface.co/datasets/erskine/RadioThink), verifying required files against [`RELEASE_MANIFEST.json`](RELEASE_MANIFEST.json):
   ```bash
   python download_weights.py --with-dataset
   ```

---

## Quickstart Waveform Inference & Conventions

`run.py` requires floating-point NumPy `.npy` arrays of raw I/Q waveforms (`[N, 2, 1024]` for `estimate` and `recover`; `[N, 4, 2, 1024]` for `stream`, where channel `0 = I` and channel `1 = Q`):

```bash
# Task T3: Blind fine parameter estimation (symbol rate, SNR, roll-off, fine CFO)
python run.py estimate validation_data/iq_samples/val_b210_single_window_iq.npy t3_b210_out.npz

# Task T4: Blind carrier/bandwidth estimation & coherent subband waveform recovery
python run.py recover validation_data/iq_samples/val_b210_single_window_iq.npy t4_b210_out.npz

# Continuous 4-window stream active observation
python run.py stream validation_data/iq_samples/val_ota_four_window_stream_iq.npy t3_stream_out.npz

# Switch to paired replicate seed, supervised-only policy, or lightweight CPU control
python run.py estimate validation_data/iq_samples/val_b210_single_window_iq.npy t3_rep_out.npz --replicate
python run.py recover validation_data/iq_samples/val_b210_single_window_iq.npy t4_sft_out.npz --model sft
python run.py estimate validation_data/iq_samples/val_b210_single_window_iq.npy t3_cpu_small.npz --model small --cpu
```

- **Budget conventions**: Default `--model grpo --budget dev` applies the development-calibrated scalar utility threshold per window (`--budget never` runs first-pass `0%` only; `--budget always` triggers `100%` refinement). `exact50` in benchmark tables is an offline panel-wide top-50% ranking protocol rather than a single-window CLI flag, and published table rows report dual-seed means across primary and `--replicate` checkpoints.
- **Controlled backbone note**: `--model smallrf` (`RadioThink-Lite`) shares the frozen `RadioMind` encoder and projector (`81` RF tokens projected to `d=256`), whereas `--model small` omits the RF-token branch (`t3_small` uses the 9 upstream physical estimators; `t4_small` uses analytical `t4phy41` features — see [`PROTOCOLS.md`](PROTOCOLS.md)).

---

## Data Availability

The compact **validation benchmark subset** (`~8.5 MiB`, containing `iq_samples/` inference examples and `benchmarks/` per-window evaluation records — with **zero** training splits) plus citations and public download URLs for all **seven upstream RF pretraining datasets** is hosted at [`https://huggingface.co/datasets/erskine/RadioThink`](https://huggingface.co/datasets/erskine/RadioThink). The full cleaned pretraining corpus is not redistributed directly due to storage size (`>250 GB`) and upstream dataset terms, and is available upon academic request via GitHub Issues or Hugging Face Community Discussions.
