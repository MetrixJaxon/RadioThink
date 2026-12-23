# Detailed Result & Diagnostic Tables (`results/tables/`)

Canonical top-level benchmark summaries live in `results/` (`01_主结果.csv`, `02_同题对照.csv`, `03_支路消融.csv`, `04_复看与奖励消融.csv`, `05_B210配对检验.csv`, `06_主模型权重.csv`, `S1_边界压力测试.csv`, `S4_粗锚点敏感性对照.csv`).

The breakdown tables in `results/tables/` fall into four categories:

1. **Sealed v4.1 Core Ablations, Calibration & Statistical Diagnostics (`01`–`08`, `10`–`11`, `13`–`19`, `24`–`26`)**:
   - `01_核心消融.csv` (`486` rows across dual seeds, verified by `recheck_results.py`), `13`–`19`, and `24`–`26` record checkpoint selection, seed consistency, batch sensitivity, action/readout swap tests, leave-one-frame-out B210 checks, and mask-vs-retrain comparisons.
2. **Archival T3 149-Item Prompt-Range Sensitivity (`12_T3越界题149题敏感性.csv`)**:
   - Compares all 17 methods on the full 150-item archival T3 subset vs. the 149-item in-range subset excluding `T3A_2053` (`truth.sym_rate = 0.50` vs. original v1 prompt upper bound `0.45`), including 10,000-draw paired cluster bootstrap intervals (verified by `recheck_results.py`).
3. **Offline Ground-Truth Oracle Upper-Bound Diagnostic (`09_离线真值上界_仅诊断.csv`)**:
   - Diagnostic physical ceiling using oracle ground-truth selection; not comparable to blind online (`operating`) or `exact50` results.
4. **Exploratory Representation & Modulation Hierarchy Tables (`20_T1分来源与分调制族.csv` – `23_T1相位与包络_探索性交互.csv`)**:
   - Exploratory open-set / modulation-hierarchy (`T1`) and phase/envelope masking breakdowns; separate from the closed-loop active DSP scheduling benchmark (`T3` / `T4`).
