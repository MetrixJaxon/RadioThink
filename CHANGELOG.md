# Changelog & Benchmark Provenance Audit Log

This document records code-hardening revisions, benchmark panel composition and replacements, prompt-protocol updates, and the exact distinction between **independently reproducible public checks** and **sanitized author run-directory records**.

---

## [2026-12-23 · Revision 3] Mixed-Source T4 Disclosure, Prompt-Bound Fix, Output-Digest Verification & Concise Code Refactor

1. **Mixed-Source Single-Carrier T4 (`archival_sc`) Explicit Disclosure & Row Index**:
   - Clarified across `README.md`, `PROTOCOLS.md`, `REPRODUCIBILITY.md`, `results/README.md`, and both Hugging Face cards that `archival_t4_subband_val.npz` (`1,200` windows, `637` group IDs) is a **mixed-source single-carrier panel** comprising **`74` RadioML-derived windows** (`6.17%`, `74` singleton groups in `300000..399999`) and **`1,126` RRC-generated windows** (`93.83%`, `563` generation-index pairs `400000 + i // 2`), and that the 150-item Table 4 T4 subset contains **`8` RadioML-derived + `142` RRC-generated** windows.
   - Added `results/calibrated/archival_t4_row_index.csv` (`row_id, reference_origin, group_id, fc_norm, bw_norm, fs_hz, transform_seed`), verified automatically by `recheck_results.py`.
2. **T3 Prompt Symbol-Rate Bound (`0.50`) & 149-Item Sensitivity Check (`T3A_2053`)**:
   - Updated `experiments/comparison/src/fair_7cand_protocol.py` default `build_fair_t3a_prompt(..., protocol_rev="v2")` upper bound for `sym_rate` from `0.45` to the physical Nyquist task limit `0.50` (retaining `protocol_rev="v1_archived"` so historical 150-item prompts remain reproducible).
   - Preserved the original 150-item comparison in `results/02_同题对照.csv` and added the uniform **149-item sensitivity table** excluding `T3A_2053` (`truth.sym_rate = 0.50`) in `results/tables/12_T3越界题149题敏感性.csv` (verified by `recheck_results.py`), alongside exact JSON decoding (`0 / 6,000` failures) vs. field-conversion counts (`3` `"NA"` roll-offs -> `0.35`; `1` `sym_rate=1.777` -> `0.50`).
3. **Prediction Output Digest & Schema Binding (`eval_4gpu.py`, `predict41.py`)**:
   - Extended `.provenance.json` validation in `eval_4gpu.py` (and `predict41.py`) to verify **the saved prediction `.npz` file's own SHA-256 (`output_sha256`)**, exact array key set, per-field shapes, dtypes, and finite values, preventing any same-length corrupted or foreign `.npz` file from passing `--resume` or `summarize_all()`.
   - Refactored `download_weights.py`, `eval_4gpu.py`, `build_benchmarks.py`, `fair_7cand_protocol.py`, `recheck_results.py`, `net41.py`, `predict41.py`, and `run.py` into compact table-driven code, and added `done.json`, `meta.json`, `t3_small`, and `t4_small` coverage to `download_weights.py`.
4. **Protocol & Card Accuracy Fixes**:
   - Separated **Selection Rule Uses `RadioMind`?** from **Final Numeric Readout Source** in `PROTOCOLS.md` (distinguishing Table 3 shared-4B-readout scheduling baselines from Table 4 standalone physical rules, and noting `t3_small`'s 9 upstream physical estimators).
   - Added `experiments/ablations/src/README.md` documenting why historical ablation copies retain 81-token shape passthrough for `intervention.py`.
   - Corrected `config/` + `weights/trees/` size to **`25.85 MB` (`24.65 MiB`)** on the HF Model Card, removed non-existent `model/artifacts/t{3,4}/dev.json` links and fixed `α = 0.5` rendering on the HF Dataset Card, and corrected the tracked HF validation data file count below from `16` to **`15`** (`20` repository files total including `README.md`, `.gitattributes`, and 3 figures).

---

## [2026-12-23 · Revision 1–2] Benchmark Panel Audit, Server File Inventory & Verification Boundaries

### Separation of Independently Verifiable Checks vs. Author Run-Directory Metadata
- **Independently verifiable directly from the public repositories (no author logs required)**:
  1. All summary statistics, 149-item sensitivity scores, mixed-source T4 stratifications, and 10,000-draw paired cluster bootstrap intervals via `python recheck_results.py`.
  2. Exact deterministic regeneration of all `4,096` Virtual SDR T3 windows, all `4,096` Virtual SDR T4 windows, all `1,126` RRC-generated single-carrier T4 windows, their 16-slot physical candidate banks (`5,222` T4 windows), CPU `t3_small` / `t4_small` raw-waveform decisions and scores, and rescoring of raw LLM responses in `results/calibrated/fair_7cand_raw/`.
- **Post-run sanitized server filesystem inventory (`results/calibrated/server_run_inventory_20261223.json`)**:
  - Records the exact byte sizes, UTC filesystem modification timestamps (`mtime_utc`), and SHA-256 digests of the input `.npy`/`.npz` arrays and all 18 `preds/*.npz` prediction archives in the GPU evaluation directory from the `2026-12-23` run (`virtual_sdr_t3_iq1.npy` written `01:23:52 UTC`, `t3_vsdr_*.npz` predictions written `01:29:30–01:32:23 UTC`; v2 `archival_sc_t4_iq.npy` and `virtual_sdr_t4_iq.npy` written `02:17:24–02:17:25 UTC`, `t4_*.npz` predictions written `02:17:41–02:23:24 UTC`).
  - *Transparency note*: `server_run_inventory_20261223.json` is an archival post-run filesystem inventory recorded from the server directory (not a cryptographic receipt emitted during that earlier run; runtime `.provenance.json` emission was introduced in Revisions 2–3).

### Summary of Benchmark & Protocol Transitions

| Earlier Panel / Protocol | Task & Scope | Limitation of Earlier Setup | Current Primary Panel / Protocol | Earlier Score (`Exact-50%` / Primary) | Current Score (`Exact-50%` / Primary) | Verification Evidence & Status |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Multicarrier Archival T4 (`runs/t4/paired/archive_paired.npz`)** | T4 (`1,200` windows, `1,200` groups) | Included OFDM/FHSS emissions lacking discrete $M$-th power carrier lines (DDC+LPF ceiling `~0.37`) | **Mixed-Source Single-Carrier T4 (`archival_sc`, `74` RadioML + `1,126` RRC-generated, `637` groups)** in `01_主结果.csv`; multicarrier set retained in `S1_边界压力测试.csv` & HF `multicarrier_boundary_t4_val.npz` | `0.3600 -> 0.3687` | `0.7776 -> 0.8175` (`dev` `0.8178`) | 1,126 generated windows + `t4_small` CPU inference independently reproducible; 4B predictions documented in `server_run_inventory_20261223.json`. |
| **Extreme Jammer / Impulse Stress (`new3`, `new4`)** | T3 (`8,192`) & T4 (`4,096`) | Superimposed severe swept-jammer and impulse stress exceeding nominal SDR front-end specs | **Calibrated 64-Receiver Virtual SDR RX (`virtual_sdr`, `4,096` windows / `64` RXs per task)** in `01_主结果.csv`; `new3`/`new4` retained in `S1_边界压力测试.csv` | T3: `0.5879 -> 0.4744`; T4: `0.3468 -> 0.3950` | T3: `0.3737 -> 0.2699` (`dev` `0.2289`); T4: `0.7292 -> 0.7800` (`dev` `0.7830`) | All 4,096 T3 & 4,096 T4 waveforms, targets, 16-candidate banks, and `small` CPU inference 100% reproducible from `build_benchmarks.py`; 4B digests in `server_run_inventory_20261223.json`. |
| **Coarse-Anchor LLM Prompt (`results/comparison/`, `7,300` items)** | External LLM Comparison (18 models) | Prompt labeled Welch estimate as `Coarse Anchor: fc0, B0` without listing the `K0=7` physical candidates | **Symmetric 7-Candidate Prompt (`fair_7cand_protocol.py`, `02_同题对照.csv`)** + **149-Item T3 Bound Check (`tables/12_T3越界题149题敏感性.csv`)**; coarse-anchor audit retained in `S4_粗锚点敏感性对照.csv` | 16/18 Archival LLMs tied at `Corr = 0.2891`; 11/11 B210 LLMs tied at `Corr = 0.4394` | Distinct per-model scores (`0` JSON decoding failures); B210 `Corr` spans `0.6258`–`0.7332` across LLMs vs. `0.9249` (`RadioThink-4B Active`) | All 6,000 raw JSON responses archived in `results/calibrated/fair_7cand_raw/` and independently rescorable. |
| **Historical v2/v3 Exploratory Scripts (`train_eval_rf_dnn_sota.py`, `tables/20..23_T1*`, `experiments/b210/src/*`)** | Exploratory T1 hierarchy & legacy v2/v3 multi-model scripts | Historical scripts from earlier phases (some read metadata fields `[fs, L, rms]` or encoder caches without v4.1 per-run raw-I/Q receipts) | **Archived outside primary T3/T4 claims**; retained strictly under their original historical protocol (treat unlogged legacy v2/v3 comparisons as historical / pending raw-I/Q rerun if reused) | Retained in archival subdirectories | Excluded from primary blind v4.1 T3/T4 claims | Explicitly labeled in subdirectory READMEs. |
