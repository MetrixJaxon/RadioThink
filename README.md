# RadioThink: Instruction-Guided Radio Signal Recovery with Budgeted Subband Probing

<p align="center">
  <img src="assets/overview.png" width="95%" alt="RadioThink Overview" />
</p>

<p align="center">
  <a href="https://huggingface.co/erskine/RadioThink"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Models-erskine%2FRadioThink-FFD21E" alt="HF Models" /></a>
  <a href="https://huggingface.co/datasets/erskine/RadioThink"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-erskine%2FRadioThink-00B4AB" alt="HF Datasets" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License" /></a>
</p>

**RadioThink** is a unified multimodal framework for post-screening spectrum diagnosis and instruction-guided physical signal recovery in crowded multi-subband recordings without sampling-rate or receive-power metadata. Given a blind 1,024-sample complex baseband I/Q window containing a weak target single-carrier emission, a competing single-carrier link, a stronger co-band multi-carrier or spread-spectrum jammer, and a receiver image or harmonic comb spur, RadioThink combines energy-normalized three-domain RF representations with explicit intermediate reasoning, widely-linear image-cancelling channelization, discrete spectral-line carrier synchronization, and a prefix-cached Group-Relative Policy Optimization (GRPO) subband probing controller.

---

## Architecture Overview

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="RadioThink Architecture" />
</p>

1. **Blind Three-Domain Signal Encoding**: Unit-RMS complex baseband windows (`(N, 2, 1024)`) are encoded by a frozen 12-layer masked RF encoder (`38.23M` parameters pretrained on `32.50M` unlabeled windows across seven public RF archives) and projected alongside stationary Welch log-PSD profiles and cyclostationary squared-envelope / fourth-order cumulant spectra into `81` soft tokens (`65` temporal + `8` spectral + `8` cyclostationary).
2. **Instruction Reasoning & Subband Carrier Synchronization**: A single unified generative checkpoint (`Qwen3-4B` with Rank-24 LoRA, evaluated without task-specific adapter switching) reasons over jammer sideband placement and target physical class before inspecting candidate subbands. Probed subbands undergo `257-tap` Kaiser channelization, conditional three-tap widely-linear conjugate-image cancellation, `16-candidate` spectral-line and Gardner cyclic carrier selection with sub-bin fine-CFO refinement, and `193-tap` zero-phase waveform recovery.
3. **Closed-Loop Budgeted Subband Probing (GRPO)**: Over cached key-value prefixes of the frozen multi-task trunk, a lightweight sequential controller inspects candidate channels, evaluates post-probe physical verification scores, and pivots away from initial mislocks under a probe cost penalty ($K_{\max} = 3$).

---

## Datasets & Over-the-Air (OTA) USRP B210 Hardware Benchmarks

<p align="center">
  <img src="assets/curation.png" width="55%" alt="Seven-Source RF Corpus Curation and Four-Subband Benchmark Pipeline" />
  &nbsp;
  <img src="assets/taxonomy.png" width="41%" alt="RF Capability Taxonomy" />
</p>

### 1. Downstream Evaluation & Over-the-Air Hardware Suites

Validation and **Over-the-Air (OTA) 2.42 GHz USRP B210** evaluation splits (`69.60 MiB`, zero training splits) are hosted at [`huggingface.co/datasets/erskine/RadioThink`](https://huggingface.co/datasets/erskine/RadioThink):

| Suite | Origin | Scenes (Grouping) | Physical Protocol & Ground Truth |
| :--- | :---: | ---: | :--- |
| **Validation (`dev_scenes_1000`)** | **7-Source Public RF** | `1,000` (Burst-Disjoint) | `500` direct + `500` dev-only indirect prompts (`8` dev templates; zero overlap with train/test), used solely for checkpoint selection and budget-matching threshold calibration. |
| **Public Multi-Source RF** | **7-Source Public RF** | `1,200` (Burst-Disjoint) | Multi-archive 4-subband mixtures (`600` direct + `600` held-out indirect prompts from `12` test-only operational templates; `150` unseen high-order modulation scenes). |
| **Crowded SIR Stress** | **Controlled Stress** | `1,200` (`4` SIR Tiers) | Controlled interference sweep across $\mathrm{SIR} \in \{0, -5, -10, -15\}\text{ dB}$ with co-band OFDM/CSS/FHSS jammers and conjugate image/comb spurs (reproducible standalone via `scripts/generate_scenes.py`). |
| **USRP B210 OTA Mixtures (`test_b210_ota_1000`)** | **Real OTA** (`USRP B210`, `2.42 GHz`) | `1,000` (`49` frames / `40` SOI frames) | Indoor laboratory and outdoor multipath over-the-air USRP B210 transmissions at withheld `1.0 / 2.0 MS/s` rates (`16.0 MHz` master clock), Zadoff-Chu preamble timing/CFO aligned against adjacent `56 dB`-TX reference bursts (`ref_iq`) and mixed with measured AD9361 thermal noise. |
| **USRP B210 Simultaneous Reception (`test_b210_simultaneous_300`)** | **Live Dual-TX Simultaneous OTA** (`USRP B210`, `2.42 GHz`) | `300` (`60` factorial cells x `5` bursts) | **Simultaneous dual-transmitter multi-antenna OTA reception**: `TX0` (RF-A whip) radiates SOI + competing link while `TX1` (RF-B remote coaxial antenna) simultaneously radiates co-band jamming + spur into an active `42 dB`-gain AD9361 receive chain across 2 RX paths x 2 rates x 3 analog SIR tiers (`-2.21 / -7.47 / -12.48 dB`) x 5 modulations under uncalibrated baseband CFO, paired with transmitted symbols (`tx_syms`) for EVM and SER scoring. |

<p align="center">
  <img src="assets/b210_hardware.png" width="35%" alt="Over-the-Air USRP B210 Transceiver" />
  &nbsp;&nbsp;
  <img src="assets/simultaneous_ota.png" width="60%" alt="Live Simultaneous Dual-Transmitter USRP B210 OTA Reception" />
</p>

### 2. Seven-Source Pretraining RF Corpora (`32.50M` Unlabeled Windows)

The frozen 12-layer RF encoder is pretrained on `32,498,390` non-overlapping 1,024-sample windows (`758,187` cleaned segments) curated from seven public RF repositories under tempered square-root sampling ($p_m \propto N_m^{0.5}$):

| # | Corpus Source | Wireless Regime | Origin | Cleaned Segments | 1024-pt Windows | Share ($\alpha=0.5$) | Official Portal |
| :-: | :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| 1 | **DroneRFa** | UAV control & video links | **Real OTA** | 138,844 | 3,999,311 | 16.26% | [SciDB](https://www.scidb.cn/detail?dataSetId=34f0a91e8a544904998b8fdc44477380) |
| 2 | **DroneRFb (`DroneRFb-DIR`)** | Multi-platform UAV RF links | **Real OTA** | 52,211 | 1,939,606 | 11.32% | [SciDB](https://www.scidb.cn/detail?dataSetId=84cf9101e739402784b1396783881202) |
| 3 | **NIST Wireless** | Industrial 2.4/5 GHz bands | **Public SDR** | 84,532 | 4,664,096 | 17.56% | [NIST mds2-2731](https://doi.org/10.18434/mds2-2731) |
| 4 | **OSU LoRa Indoor/Outdoor (v2)** | Chirp spread-spectrum IoT | **Real OTA** | 47,026 | 18,339,136 | 34.82% | [OSU LoRa Portal](https://research.engr.oregonstate.edu/hamdaoui/lora-rf-fingerprinting-datasets) |
| 5 | **CSPB.ML.2018R2** | Cyclostationary single-carrier | **Simulation** | 100,408 | 3,213,056 | 14.58% | [CSP Blog](https://cyclostationary.blog/2023/09/25/cspb-ml-2018r2-correcting-an-rng-flaw-in-cspb-ml-2018/) |
| 6 | **RadioML 2018.01A** | 24 modulation classes | **Benchmark** | 334,560 | 334,560 | 4.70% | [DeepSig](https://www.deepsig.ai/datasets/) |
| 7 | **POWDER Campus Wireless** | Co-channel field testbed | **Field OTA** | 606 | 8,625 | 0.76% | [POWDER](https://www.powderwireless.net/) |

> Full dataset citations are listed on the [Hugging Face Dataset Card](https://huggingface.co/datasets/erskine/RadioThink). Researchers requiring the full cleaned pretraining corpus (`>250 GB`) or the `16,000`-scene training mixtures for academic research may open an issue or discussion.

---

## Benchmark Results

<p align="center">
  <img src="assets/budget_curves.png" width="94%" alt="Accuracy-Budget Probing Curves" />
</p>

### 1. Crowded Multi-Subband Extraction & Closed-Loop Probing

| Method | Public Probes | Public Lock % | Public $\rho_{64}$ | Stress Probes | Stress Lock % | Stress $\rho_{64}$ | B210 OTA Probes | B210 OTA Lock % | B210 OTA $\rho_{64}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conditioned FiLM-MCLDNN | 0.00 | 63.00 | 0.5500 | 0.00 | 36.08 | 0.4291 | 0.00 | 44.50 | 0.4272 |
| Conditioned Signal Transformer | 0.00 | 55.33 | 0.5354 | 0.00 | 32.50 | 0.4213 | 0.00 | 39.90 | 0.4247 |
| RadioThink-4B (Open-Loop) | 0.00 | 72.92 | 0.5754 | 0.00 | 42.17 | 0.4325 | 0.00 | 55.90 | 0.4480 |
| Top-$k$ Sequential (Matched) | 1.22 | 77.17 | 0.7372 | 1.38 | 44.75 | 0.5036 | 1.27 | 59.10 | 0.5809 |
| Verification-Threshold Cascade | 1.16 | 78.17 | 0.6946 | 1.42 | 47.83 | 0.4984 | 1.28 | 61.50 | 0.5394 |
| 3-Step SFT Behavioral Cloning | 1.20 | 78.75 | 0.7435 | 1.52 | 49.25 | 0.5165 | 1.40 | 62.70 | 0.5886 |
| **RadioThink-4B (GRPO)** | **1.20** | **83.42** | **0.7634** | **1.52** | **56.92** | **0.5506** | **1.40** | **70.10** | **0.6231** |
| Exhaustive 4-Subband (`4.0` Probes) | 4.00 | 83.92 | 0.7656 | 4.00 | 46.83 | 0.5172 | 4.00 | 68.50 | 0.6093 |

### 2. Unified Backbone Scaling & Opposite-Instruction Flips

| Architecture (Shared Training Schedule) | Unified? | Public Lock % | Public Unseen-NL % | Public Flip % | Public $\rho_{64}$ | B210 OTA Lock % | B210 Flip % | B210 $\rho_{64}$ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conditioned FiLM-MCLDNN | No | 63.00 | 55.50 | 22.00 | 0.5500 | 44.50 | 10.20 | 0.4272 |
| Conditioned Signal Transformer | No | 55.33 | 52.50 | 21.83 | 0.5354 | 39.90 | 11.40 | 0.4247 |
| Compact-MT (`4L`, `d=256`) | Yes | 68.92 | 61.67 | 30.83 | 0.6971 | 53.80 | 15.00 | 0.5481 |
| RadioThink-0.6B (`Qwen3-0.6B`) | Yes | 70.08 | 58.33 | 28.67 | 0.7002 | 55.70 | 19.60 | 0.5486 |
| RadioThink-1.7B (`Qwen3-1.7B`) | Yes | 77.25 | 70.17 | 40.00 | 0.7324 | 59.00 | 19.60 | 0.5635 |
| **RadioThink-4B (`Qwen3-4B`)** | **Yes** | **83.42** | **82.17** | **60.00** | **0.7634** | **70.10** | **39.00** | **0.6231** |

### 3. Simultaneous Dual-Transmitter USRP B210 Over-the-Air Reception (`N = 300`, Frozen Weights)

| Method | Mean Probes | Lock % | $\rho_{64}$ | $\rho_{1024}$ | Locked Linear EVM % | Locked SER % | All-Scene SER % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Conditioned FiLM-MCLDNN | 0.00 | 36.67 | 0.4378 | 0.0932 | 55.08 | 30.08 | 53.24 |
| RadioThink-4B (Open-Loop) | 0.00 | 37.00 | 0.4341 | 0.0935 | 41.76 | 24.36 | 50.11 |
| 3-Step SFT Behavioral Cloning | 1.98 | 50.67 | 0.6107 | 0.2492 | 29.58 | 18.49 | 41.94 |
| **RadioThink-4B (GRPO)** | **1.99** | **55.67** | **0.6374** | **0.2768** | **30.00** | **17.89** | **39.90** |
| Exhaustive 4-Subband | 4.00 | 58.67 | 0.6413 | 0.2663 | 34.80 | 22.19 | 39.42 |

> Across correctly locked simultaneous OTA bursts, `RadioThink-4B (GRPO)` achieves **2.61% post-lock SER** on wide-margin modulations (`BPSK`, `QPSK`, `2-FSK`) versus **40.70% post-lock SER** on uncoded high-density `16-QAM / 64-QAM` under uncalibrated front-end phase noise and residual carrier offset.

---

## Repository Structure

```text
RadioThink/
├── radiothink/
│   ├── dsp.py                  # Unit-RMS normalization, 257-tap DDC, image cancellation, 16-cand carrier bank
│   ├── encoder.py              # 12-layer masked RF encoder (38.23M) and three-domain 81-token projector
│   ├── model.py                # Unified RadioThink (Compact-MT / 0.6B / 1.7B / 4B) and FiLM/Transformer baselines
│   ├── demod.py                # RRC matched-filter EVM/SER and 2-FSK frequency-discriminator evaluation
│   ├── queue_sim.py            # Dynamic-batching single-GPU Poisson arrival queue simulator
│   ├── data.py                 # PyTorch Dataset and batch collation for four-subband I/Q scenes
│   ├── config/                 # Training normalization stats, compact model config, and specialist vocabulary
│   └── tokenizer/              # 151,672-token Qwen3 + RF delimiter (<EM>, <IQ_START>, <IQ_END>) tokenizer
├── scripts/
│   ├── generate_scenes.py      # Four-subband scene & prompt builder with fixed seeds and 3-way prompt split
│   ├── eval_demod.py           # Offline RRC matched-filter EVM/SER demodulation on simultaneous B210 captures
│   ├── eval_llm_panel.py       # Four-subband physical candidate prompt formatter and JSON transcript scorer
│   ├── replay_queue.py         # Standalone dynamic-batching GPU Poisson queue simulation
│   └── capture_b210_ota.py     # Ettus UHD dual-TX simultaneous 2.42 GHz OTA capture & Zadoff-Chu alignment
├── configs/
│   ├── default.json            # Filter specifications and development-calibrated probing controller thresholds
│   ├── queue_v100.json         # Single-V100 batched runtime measurements for Poisson queue replay
│   └── checksums.json          # File sizes and SHA-256 digests for Hugging Face checkpoints and datasets
├── results/                    # Summary CSV/JSON tables exported by evaluate.py
├── assets/                     # Architecture, dataset pipeline, hardware setup, and diagnostic figures
├── download.py                 # Download checkpoints and evaluation datasets from Hugging Face Hub
├── infer.py                    # End-to-end inference on raw (N, 2, 1024) complex I/Q .npz or .npy waveforms
├── evaluate.py                 # Compute all benchmark tables, bootstrap confidence intervals, and queue metrics
└── train.py                    # Two-stage multi-task SFT and prefix-cached trajectory GRPO training
```

---

## Getting Started

### 1. Installation & Checkpoint / Dataset Download

```bash
git clone https://github.com/MetrixJaxon/RadioThink.git
cd RadioThink
pip install -r requirements.txt

# Download trained checkpoints (erskine/RadioThink) and evaluation datasets (datasets/erskine/RadioThink)
python download.py
```

### 2. Reproduce Benchmark Tables

```bash
# Compute main and supplementary tables and write CSV summaries to results/
python evaluate.py --output-dir results
```

### 3. Run Inference on Raw `(N, 2, 1024)` Complex Baseband I/Q Waveforms

```bash
# Primary unified RadioThink-4B with closed-loop GRPO probing on simultaneous USRP B210 OTA captures
# (fetches official Qwen/Qwen3-4B base weights automatically, or pass --base-model-dir)
python infer.py \
  --model 4b \
  --policy grpo \
  --input data/evaluation/test_b210_simultaneous_300.npz \
  --num-scenes 8 \
  --output outputs/b210_sim_4b.npz

# Self-contained 4-layer Compact-MT checkpoint (requires no external Qwen3 base download)
python infer.py \
  --model compact_mt \
  --policy grpo \
  --input data/evaluation/test_b210_simultaneous_300.npz \
  --num-scenes 8

# Run directly on a custom .npy complex I/Q array of shape (N, 2, 1024)
python infer.py \
  --model 4b \
  --policy grpo \
  --input my_capture.npy \
  --prompt "Suppress the dominant high-power blocker and harmonic spurs; extract the constant-envelope carrier."
```

### 4. Demodulation Scoring, Queue Replay & Scene Generation

```bash
# Evaluate RRC matched-filter EVM and hard-decision SER on simultaneous USRP B210 OTA captures
python scripts/eval_demod.py --predictions-npz outputs/b210_sim_4b.npz

# Run 10,000-arrival single-V100 dynamic-batching Poisson queue replay
python scripts/replay_queue.py

# Score a text-LLM transcript on the 200-scene physical candidate panel
python scripts/eval_llm_panel.py \
  --suite b210 \
  --transcript data/llm_200_panel/transcripts/raw_b210_gpt_63_astra.jsonl

# Generate deterministic four-subband SIR stress scenes from fixed random seed
python scripts/generate_scenes.py --split test --num-scenes 64 --output data/stress_sample.npz
```

### 5. Training

```bash
# Stage 1/2 multi-task supervised fine-tuning
python train.py \
  --stage sft \
  --model 4b \
  --train-npz path/to/train_scenes.npz \
  --save-ckpt weights/checkpoints/custom_4b_sft.pt

# Prefix-cached online trajectory GRPO controller optimization
python train.py \
  --stage grpo \
  --model 4b \
  --train-npz path/to/train_scenes.npz \
  --init-ckpt weights/checkpoints/custom_4b_sft.pt \
  --save-ckpt weights/checkpoints/custom_4b_grpo.pt
```

---

## License

Released under the [Apache-2.0 License](LICENSE).
