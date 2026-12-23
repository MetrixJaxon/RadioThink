# USRP B210 Hardware Evaluation Scripts — Directory Guide

- **Primary v4.1 Sealed Hardware Evaluation**:
  - Primary over-the-air USRP B210 blind parameter estimation (`T3`, `360` windows across `25` capture frames) and coherent subband recovery (`T4`, `360` windows across `24` capture frames, `180` at `1.0 MHz` and `180` at `2.0 MHz`) are executed via the sealed v4.1 inference engine (`model/infer41.py`, `model/src/live41.py`, `model/src/predict41.py`) and verified offline from `results/evidence/T{3,4}_scores.npz` and `results/05_B210配对检验.csv` via `python recheck_results.py`.
  - Live B210 LLM comparison under the primary Symmetric 7-Candidate protocol (`50` T3A + `50` T3B windows) is implemented in `experiments/comparison/src/fair_7cand_protocol.py` and verified from `results/calibrated/fair_7cand_per_item.npz` (`results/calibrated/fair_7cand_raw/b210_fair_panel.jsonl`).
- **Historical v2 Multi-Task Scripts (Archived in This Folder)**:
  - `export_and_score_b210_frontier_llms.py`, `summarize_all_b210_models.py`, and companion `b210_*` scripts in this folder correspond to the earlier v2 360-item multi-task (`H1`–`H4`) hardware exploration phase (`results/S4_粗锚点敏感性对照.csv` / historical summaries). They are retained for experimental traceability and are **not** the entrypoint for the primary Symmetric 7-Candidate LLM table (`results/02_同题对照.csv`).
