# Ablation Experiment Source Archive (`experiments/ablations/src/`)

This directory preserves the **historical source snapshot** executed during the 114-checkpoint structural, multi-domain branch-masking, and reward ablation campaign (`results/03_支路消融.csv`, `results/04_复看与奖励消融.csv`, `results/tables/01_核心消融.csv`).

## Important Scope & Code-Difference Note

- **Intentional Retention of Token-Intervention & Legacy Resume Copies**:
  - Several files in this folder (`net41.py`, `q4.py`, `roll_core.py`, `predict41.py`, `controls41.py`, `rollout.py`) are frozen historical counterparts of `model/src/` coupled with `intervention.py` (which masks or replaces individual slices of the 81-token multi-domain representation: `0:65` temporal, `65:73` Welch PSD, `73:81` cyclostationary).
  - Because `predict_ab.py`, `predict_matched.py`, `predict_plus.py`, and `predict_same.py` directly manipulate pre-extracted 81-token RF tensors during intervention replay, `experiments/ablations/src/net41.py` retains the historical shape-passthrough check (`if iq.ndim==3 and iq.shape[1]==81: return iq`), and `experiments/ablations/src/predict41.py` / `controls41.py` / `rollout.py` retain their original filename-based cluster resume checks.
- **Production & Blind Evaluation Entrypoints**:
  - For all blind raw-waveform inference and new benchmark evaluations, always use the hardened production modules in **`model/infer41.py`** and **`model/src/`** (via root `run.py` or `experiments/comparison/src/eval_4gpu.py`), which reject pre-encoded `[N, 81, 2560]` tensors by default (`allow_preencoded=False`) and enforce `.provenance.json` SHA-256 verification on inputs, checkpoints, and outputs.
