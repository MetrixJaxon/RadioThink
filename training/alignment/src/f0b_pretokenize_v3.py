"""F0b v3: CPU multi-process pre-tokenization of the v3 SFT trajectories (avoids NCCL barrier timeouts in F1)."""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from fovea_v2_config import ALL_FOVEA_SPECIAL_TOKENS, BASE_QWEN_VOCAB_SIZE, EXTENDED_FOVEA_VOCAB_SIZE, NUM_RF_SOFT_TOKENS
from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM, get_local_qwen_weights_dir

_SHIM = None


def _init():
    global _SHIM
    w_dir = get_local_qwen_weights_dir()
    tok = AutoTokenizer.from_pretrained(w_dir / "merlin", use_fast=False, local_files_only=True, trust_remote_code=False)
    assert len(tok) == BASE_QWEN_VOCAB_SIZE
    tok.add_special_tokens({"additional_special_tokens": list(ALL_FOVEA_SPECIAL_TOKENS)})
    assert len(tok) == EXTENDED_FOVEA_VOCAB_SIZE
    s = RadioThinkFoveaV2LLM.__new__(RadioThinkFoveaV2LLM)
    object.__setattr__(s, "tokenizer", tok)
    object.__setattr__(s, "im_end_id", int(tok.convert_tokens_to_ids("<|im_end|>")))
    em_id = int(tok.convert_tokens_to_ids("<EM>"))
    object.__setattr__(s, "em_id", em_id)
    iq_start = int(tok.convert_tokens_to_ids("<IQ_START>"))
    iq_end = int(tok.convert_tokens_to_ids("<IQ_END>"))
    sys_hdr = "<|im_start|>system\nYou are RadioThink, a physics-grounded RF signal foundation model.<|im_end|>\n<|im_start|>user\n"
    object.__setattr__(s, "hdr_before_iq", tok.encode(sys_hdr, add_special_tokens=False) + [iq_start])
    object.__setattr__(s, "iq_block_ids", [em_id] * NUM_RF_SOFT_TOKENS + [iq_end])
    object.__setattr__(s, "assistant_turn_ids", tok.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False))
    object.__setattr__(s, "user_obs_prefix_ids", tok.encode("\n<|im_start|>user\n", add_special_tokens=False))
    _SHIM = s


def _work(lines):
    out = []
    for line in lines:
        rec = json.loads(line)
        f_ids, s_msk, e1, e2 = RadioThinkFoveaV2LLM.encode_trajectory_record(_SHIM, rec)
        out.append((int(rec["iq_idx_1"]), int(rec.get("iq_idx_2", -1)), int(e1), int(e2), f_ids, s_msk, rec["task"],
                    [float(v) for v in rec["cond1"]], int(rec.get("aug", 0))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--procs", type=int, default=24)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    jsonl_p = run_dir / "cache/fovea_sft_trajectories.jsonl"
    tok_p = run_dir / "cache/fovea_v3_sft_tokenized_81tok.pt"
    if tok_p.is_file():
        print("[SKIP] tokenized cache exists", flush=True)
        return
    t0 = time.time()
    lines = [ln for ln in open(jsonl_p, encoding="utf-8") if ln.strip()]
    chunks = [lines[i:i + 4000] for i in range(0, len(lines), 4000)]
    with mp.get_context("fork").Pool(a.procs, initializer=_init) as pool:
        parts = pool.map(_work, chunks, chunksize=1)
    rows = [r for p in parts for r in p]
    assert len(rows) == len(lines)
    d = {
        "iq_idx_1": np.array([r[0] for r in rows], dtype=np.int32),
        "iq_idx_2": np.array([r[1] for r in rows], dtype=np.int32),
        "em1_rel": np.array([r[2] for r in rows], dtype=np.int32),
        "em2_rel": np.array([r[3] for r in rows], dtype=np.int32),
        "seqs": [r[4] for r in rows],
        "sup_masks": [r[5] for r in rows],
        "tasks": [r[6] for r in rows],
        "cond1": np.array([r[7] for r in rows], dtype=np.float32),
        "aug": np.array([r[8] for r in rows], dtype=np.int8),
    }
    tmp = tok_p.with_name(tok_p.name + ".tmp")
    torch.save(d, tmp)
    os.replace(tmp, tok_p)
    lens = np.array([len(s) for s in d["seqs"]])
    print(f"[F0b v3] tokenized {len(rows):,} in {time.time()-t0:.0f}s; seq len mean={lens.mean():.0f} max={lens.max()}", flush=True)


if __name__ == "__main__":
    main()
