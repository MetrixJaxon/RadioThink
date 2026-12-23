# Comparison Experiment Scripts — Active vs. Historical Protocol Map

To prevent confusion between the current **Symmetric Seven-Candidate LLM Benchmark** (`results/02_同题对照.csv`) and earlier exploratory protocols, files in this directory are grouped below by role:

## 1. Current Primary Evaluation Scripts (Active Protocol)

| Script | Role | Notes |
| :--- | :--- | :--- |
| `fair_7cand_protocol.py` | **Primary Symmetric 7-Candidate Prompt Builder & Safe Query Exporter** (`results/02_同题对照.csv`) | Extracts unanchored multi-cue signal descriptors (T3A) and the exact `K0=7` `t4phy41.initial(iq)` physical carrier candidates (T3B) from unit-RMS `[2, 1024]` I/Q windows. Use `--panel-jsonl ... --domain ... --out-jsonl ...` to export truth-stripped inference queries keyed by `domain:task:qid`. |
| `build_benchmarks.py` | **Calibrated Benchmark Builder (v2 Synchronized)** | Deterministically constructs `archival_sc_t4` (`1,200` windows, `637` groups, seed `2026122355`), `virtual_sdr_t3` (`4,096` windows, `64` RXs, seed `2026122388`), and `virtual_sdr_t4` (`4,096` windows, `64` RXs, seed `2026122399`), plus `panel_provenance.json`. Requires upstream validation pool `task1_hierarchy_panel.npz` in `--val-panels-dir`. |
| `eval_4gpu.py` | **4-GPU Sealed Checkpoint Evaluator** | Evaluates frozen sealed RadioThink v4.1 weights from raw `[N, 2, 1024]` float I/Q waveforms and computes continuous budget curves (`0%..100%`) and 10,000-draw cluster bootstrap CIs. Enforces `.provenance.json` SHA-256 verification before any `--resume` reuse. |

## 2. Historical & Sensitivity Protocol Archives (Retained for Traceability — Do Not Use as Table 4 Entrypoint)

| Script | Historical Protocol | Notes |
| :--- | :--- | :--- |
| `export_agi_api_panel.py` | Legacy 900-item Coarse-Anchor prompt exporter (`results/S4_粗锚点敏感性对照.csv`) | Exports the earlier prompt format containing `Coarse Anchor: fc0, B0` used for the supplementary prompt-anchoring sensitivity audit (`results/comparison/`). |
| `run_agi_api_eval.py` | Legacy 900-item API runner (`results/S4_粗锚点敏感性对照.csv`) | Historical external API query runner for the 900-item coarse-anchor panel (calls external APIs if invoked without `--score-only`). |
| `export_v2_and_eval_pure_qwen3.py` | Historical v2 open-weight Qwen3 text evaluation | Earlier v2 prompt comparison script retained for provenance. |
| `train_eval_rf_dnn_sota.py` | Historical v2/v3 multi-task DNN comparator script | Retained from earlier multi-task exploration; reads legacy metadata conditioning fields on historical tasks and is **not** part of the blind v4.1 T3/T4 primary tables. |
