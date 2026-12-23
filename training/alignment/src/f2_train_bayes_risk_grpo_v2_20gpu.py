"""Phase F2 v2 (20xV100-32GB 5-Node DDP): Information-Theoretic Bayes-Risk GRPO (Mechanism 2).

Key v2 Improvements over v1:
  1. Operates on Disentangled 81-Token Pure-Neural Active Foveation SFT policy (best_fovea_sft.pt) with
     well-supported cold-start uncertainty prior (eliminating zero-support starvation!).
  2. Scores ACTUAL SAMPLED <BIN_xxx> tokens during stochastic rollout (phys_bin_idx_to_value(b_idx, key))
     rather than deterministic pre-sampling softmax expectation, giving sharp nonzero within-group reward
     contrast on continuous physical parameters (sym_rate, snr_db, rolloff, fc_norm, bw_norm)!
  3. Exact Information-Theoretic Bayes-Risk Hierarchical Payoff:
       +1.00 commit (<DIRECT_STOP>) & exact fine order
       +0.05 commit (<DIRECT_STOP>) & wrong fine order
       +0.64 selective abstention (<ABSTAIN_ORDER>) & valid modulation family
       -0.20 wrong modulation family
     Provably induces Bayes-optimal abstention whenever posterior fine-order confidence < 62.11%!
  4. 2x4 micro-batch DDP gradient accumulation (~22.4 GB VRAM across all 20 V100s, zero OOM risk on node09!).
"""
import argparse
import contextlib
import datetime
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from fovea_v2_config import (
    BAYES_U_ABSTAIN_FAMILY,
    BAYES_U_EXACT_ORDER,
    BAYES_U_WRONG_FAMILY,
    BAYES_U_WRONG_ORDER,
    FROZEN_FULL_ENCODER_PT,
    FROZEN_FULL_ENCODER_SHA256,
    PHYS_PARAM_RANGES,
    atomic_csv,
    atomic_json,
    encoder_tensor_sha256,
    hw_augment_batch,
    phys_bin_idx_to_value,
)
from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM

_BIN_RE = re.compile(r"<BIN_(\d{3})>")
_KEY_BEFORE_BIN_RE = re.compile(r'"([A-Za-z0-9_]+)"\s*:\s*"?$')
_FC0_RE = re.compile(r"fc0=<BIN_(\d{3})>")
_BW0_RE = re.compile(r"bw0=<BIN_(\d{3})>")


def parse_json_and_sampled_bins(txt: str, bin_caps: List[Tuple[int, np.ndarray]]) -> Tuple[Dict, bool, Dict[str, int]]:
    s = txt.strip()
    if "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    l_i, r_i = s.find("{"), s.rfind("}")
    parsed = {}
    valid_json = False
    if l_i >= 0 and r_i > l_i:
        cand = s[l_i : r_i + 1]
        cand_num = _BIN_RE.sub(lambda m: str(int(m.group(1))), cand)
        try:
            parsed = json.loads(cand_num)
            if isinstance(parsed, dict):
                valid_json = True
            else:
                parsed = {}
        except Exception:
            parsed = {}
    k2b_idx: Dict[str, int] = {}
    for k_idx, m in enumerate(_BIN_RE.finditer(s)):
        b_tok_idx = int(m.group(1))
        if k_idx < len(bin_caps):
            b_tok_idx = int(bin_caps[k_idx][0])
        prefix = s[max(0, m.start() - 48) : m.start()]
        km = _KEY_BEFORE_BIN_RE.search(prefix)
        k2b_idx[km.group(1) if km else f"pos_{k_idx}"] = b_tok_idx
    return parsed, valid_json, k2b_idx


def _sampled_bin_val(key: str, fb_pos: int, k2b_idx: Dict[str, int], caps: List[Tuple[int, np.ndarray]]) -> float:
    b_idx = k2b_idx.get(key)
    if b_idx is None and fb_pos < len(caps):
        b_idx = int(caps[fb_pos][0])
    if b_idx is None:
        vmin, vmax = PHYS_PARAM_RANGES[key]
        return 0.5 * (vmin + vmax)
    return float(phys_bin_idx_to_value(b_idx, key))


def score_bayes_risk_rollout(item: Dict, final_txt: str, final_cap: List, t1_txt: str, action_tag: str) -> Tuple[float, Dict]:
    """Compute exact Information-Theoretic Bayes-Risk scalar reward R(tau) using sampled actions/bins."""
    js, valid_json, k2b_idx = parse_json_and_sampled_bins(final_txt, final_cap)
    r_fmt = 0.08 if valid_json else -0.35
    used_fovea = action_tag in ("FOVEATE_SPEC", "FOVEATE_TIME")
    step_cost = 0.04 if used_fovea else 0.0

    tg = item["task_group"]
    tr = item["truth"]
    diag = {"valid_json": int(valid_json), "used_fovea": int(used_fovea), "abstained": 0, "high_snr_abstained": 0}

    if tg == "T1_BAYES_HIER":
        s_pred = str(js.get("scheme", ""))
        f_pred = str(js.get("family", ""))
        o_raw = js.get("order", -1)
        st_pred = str(js.get("status", ""))
        is_def = (str(o_raw).upper() == "DEFERRED") or (st_pred == "AMBIGUOUS_LOW_SNR_ORDER") or (action_tag == "ABSTAIN_ORDER")
        diag["abstained"] = int(is_def)

        if used_fovea:
            # Centered single-window hierarchy prompt does not need foveation
            r_task = -0.15
        elif (s_pred != tr["scheme"]) or (f_pred != tr["family"]):
            r_task = BAYES_U_WRONG_FAMILY
        else:
            o_true = int(tr["order"])
            if is_def:
                r_task = BAYES_U_ABSTAIN_FAMILY if o_true >= 2 else 0.20
            else:
                try:
                    o_int = int(o_raw)
                except Exception:
                    o_int = -999
                r_task = BAYES_U_EXACT_ORDER if (o_int == o_true) else BAYES_U_WRONG_ORDER

    elif tg == "T2_RFF":
        same_pred = 1 if (js.get("same_emitter") is True or str(js.get("verdict", "")) == "SAME_HARDWARE_EMITTER") else 0
        if action_tag != "FOVEATE_TIME":
            r_task = -0.15
        else:
            r_task = 1.00 if (same_pred == int(tr["same_true"])) else -0.20

    elif tg == "T3_CSPB":
        sym_h = _sampled_bin_val("sym_rate", 0, k2b_idx, final_cap)
        snr_h = _sampled_bin_val("snr_db", 1, k2b_idx, final_cap)
        has_na = str(js.get("rolloff", "")).upper() == "NA"
        if int(tr["rolloff_valid"]) == 1:
            rol_h = 0.5 if has_na else _sampled_bin_val("rolloff", 2, k2b_idx, final_cap)
            r_rol = math.exp(-abs(rol_h - float(tr["rolloff"])) / 0.16) * (0.45 if has_na else 1.0)
            cfo_pos = 2 if has_na else 3
        else:
            r_rol = 1.0 if has_na else 0.35
            cfo_pos = 2 if has_na else 3
        cfo_h = _sampled_bin_val("cfo_fine", cfo_pos, k2b_idx, final_cap)
        r_sym = math.exp(-abs(sym_h - float(tr["sym_rate"])) / 0.022)
        r_snr = math.exp(-abs(snr_h - float(tr["snr_db"])) / 2.0)
        r_cfo = math.exp(-abs(cfo_h - float(tr["cfo_fine"])) / 0.0012)
        r_task = 0.42 * r_sym + 0.28 * r_snr + 0.20 * r_rol + 0.10 * r_cfo

    elif tg == "T34_FOVEA":
        fc_h = _sampled_bin_val("fc_norm", 0, k2b_idx, final_cap)
        bw_h = _sampled_bin_val("bw_norm", 1, k2b_idx, final_cap)
        r_fc2 = math.exp(-abs(fc_h - float(tr["fc_norm"])) / 0.014)
        r_bw2 = math.exp(-abs(bw_h - float(tr["bw_norm"])) / 0.032)
        # Also reward Turn-1 coarse (fc0, bw0) accuracy so <IQ_2> lands squarely at 0 Hz!
        m_fc0 = _FC0_RE.search(t1_txt)
        m_bw0 = _BW0_RE.search(t1_txt)
        fc0_v = phys_bin_idx_to_value(int(m_fc0.group(1)), "fc_norm") if m_fc0 else 0.0
        bw0_v = phys_bin_idx_to_value(int(m_bw0.group(1)), "bw_norm") if m_bw0 else 0.22
        r_fc1 = math.exp(-abs(fc0_v - float(tr["fc_norm"])) / 0.018)
        r_bw1 = math.exp(-abs(bw0_v - float(tr["bw_norm"])) / 0.040)
        r_fam = 0.16 if (str(js.get("family", "")) == tr["family"]) else 0.0
        fov_bonus = 0.0 if action_tag == "FOVEATE_SPEC" else -0.25
        r_task = 0.36 * r_fc2 + 0.20 * r_fc1 + 0.18 * r_bw2 + 0.10 * r_bw1 + r_fam + fov_bonus

    else:  # T5_ADJUD
        r_task = 1.00 if (str(js.get("adjudication", "")) == tr["adjudication"]) else -0.20

    total_r = float(r_fmt + r_task - step_cost)
    return total_r, diag


def collate_rollout_traces(
    traces: List[Dict],
    iq1_np: np.ndarray,
    cond1_np: np.ndarray,
    pad_id: int,
    device: torch.device,
):
    bsz = len(traces)
    max_l = max(len(t["full_ids"]) for t in traces)
    ids_lp = np.full((bsz, max_l), pad_id, dtype=np.int64)
    attn_lp = np.zeros((bsz, max_l), dtype=np.bool_)
    sup_lp = np.zeros((bsz, max_l), dtype=np.bool_)
    em1_cols = np.zeros(bsz, dtype=np.int64)
    em2_cols = np.zeros(bsz, dtype=np.int64)
    has_iq2 = np.zeros(bsz, dtype=np.bool_)
    iq2_np = np.zeros_like(iq1_np, dtype=np.float32)

    for b, tr in enumerate(traces):
        s = tr["full_ids"]
        sm = tr["sup_mask"]
        pad_n = max_l - len(s)
        ids_lp[b, pad_n:] = s
        attn_lp[b, pad_n:] = True
        sup_lp[b, pad_n:] = np.asarray(sm, dtype=np.bool_)
        em1_cols[b] = pad_n + int(tr["em1_rel"])
        if tr["has_iq2"] and tr["em2_rel"] >= 0:
            has_iq2[b] = True
            em2_cols[b] = pad_n + int(tr["em2_rel"])
            iq2_np[b] = tr["iq2_np"]

    return (
        torch.from_numpy(iq1_np).to(device, non_blocking=True),
        torch.from_numpy(cond1_np).to(device, non_blocking=True),
        torch.from_numpy(iq2_np).to(device, non_blocking=True),
        torch.from_numpy(cond1_np).to(device, non_blocking=True),
        torch.from_numpy(has_iq2).to(device, non_blocking=True),
        torch.from_numpy(ids_lp).to(device, non_blocking=True),
        torch.from_numpy(attn_lp).to(device, non_blocking=True),
        torch.from_numpy(sup_lp).to(device, non_blocking=True),
        torch.from_numpy(em1_cols).to(device, non_blocking=True),
        torch.from_numpy(em2_cols).to(device, non_blocking=True),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sft-ckpt", default="")
    ap.add_argument("--total-steps", type=int, default=360)
    ap.add_argument("--prompts-per-gpu", type=int, default=2)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.030)
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=25), device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()

    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / "f2_bayes_grpo"
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    done_p = out_dir / "f2_grpo_complete.json"
    if args.smoke_steps == 0 and done_p.is_file():
        if rank == 0:
            print("[SKIP] Phase F2 v2 Bayes-Risk GRPO already completed.", flush=True)
        dist.destroy_process_group()
        return

    if args.sft_ckpt:
        sft_pt = Path(args.sft_ckpt)
    elif args.smoke_steps > 0:
        sft_pt = run_dir / "f1_fovea_sft/smoke_fovea_sft.pt"
    else:
        best_s = run_dir / "f1_fovea_sft/checkpoints/best_fovea_sft.pt"
        sft_pt = best_s if best_s.is_file() else (run_dir / "f1_fovea_sft/checkpoints/last_fovea_sft.pt")

    model = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=device, lora_r=32, lora_alpha=64.0)
    assert model.encoder_sha256 == FROZEN_FULL_ENCODER_SHA256
    sft_sd = torch.load(str(sft_pt), map_location="cpu", weights_only=True)
    model.load_trainable_state_dict(sft_sd)

    # Freeze Disentangled Projector during RL so continuous 81-token RF geometry stays rock-solid!
    model.projector.requires_grad_(False).eval()
    rl_param_dict = {k: p for k, p in model.named_parameters() if p.requires_grad}
    ref_rl_tensors = {k: p.detach().clone() for k, p in rl_param_dict.items()}

    ddp_model = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)

    opt = torch.optim.AdamW(
        [
            {"params": [p for k, p in rl_param_dict.items() if k not in ("ext_embed", "ext_lm_head")], "lr": 1.6e-5, "base_lr": 1.6e-5, "weight_decay": 0.01},
            {"params": [model.ext_embed, model.ext_lm_head], "lr": 2.4e-5, "base_lr": 2.4e-5, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.999),
        eps=1.0e-6,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=256.0)

    iq_pool = np.load(run_dir / "cache/fovea_iq_pool.npy")
    cond_pool = np.load(run_dir / "cache/fovea_iq_cond.npy")
    grpo_items = [json.loads(ln) for ln in (run_dir / "cache/grpo_prompt_pool.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_pool = len(grpo_items)

    bp = int(args.prompts_per_gpu)
    gsz = int(args.group_size)
    b_roll = bp * gsz
    global_rollouts_per_step = b_roll * world
    total_steps = args.smoke_steps if args.smoke_steps > 0 else int(args.total_steps)
    warmup_steps = max(2, int(0.06 * total_steps))

    if rank == 0:
        rl_cnt = sum(p.numel() for p in rl_param_dict.values())
        print(
            f"[Phase F2 v2 Bayes-Risk GRPO {world}xV100] RL_Trainable={rl_cnt/1e6:.2f}M, prompts={n_pool:,}, "
            f"per_gpu={bp}xG{gsz}={b_roll}, global_rollouts/step={global_rollouts_per_step}, steps={total_steps}",
            flush=True,
        )

    rng = np.random.default_rng(20261450 + rank * 97)
    metrics_rows = []
    best_running_reward = -1e9
    running_r = None
    t_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        p_idxs = rng.choice(n_pool, size=bp, replace=False)
        rep_items = [grpo_items[int(pi)] for pi in p_idxs for _ in range(gsz)]

        w_ids = np.clip([int(it["iq_idx_1"]) for it in rep_items], 0, len(iq_pool) - 1)
        uniq_items = [grpo_items[int(pi)] for pi in p_idxs]
        w_uniq = np.clip([int(it["iq_idx_1"]) for it in uniq_items], 0, len(iq_pool) - 1)
        aug_flags = np.array([int(it.get("aug", 0)) for it in uniq_items], dtype=np.int8)
        iq_uniq = hw_augment_batch(np.asarray(iq_pool[w_uniq], dtype=np.float32), aug_flags, rng, p=0.5)
        iq1_np = np.repeat(iq_uniq, gsz, axis=0)  # identical (augmented) observation shared within each GRPO group
        cond1_np = np.asarray([it["cond1"] if "cond1" in it else cond_pool[w] for it, w in zip(rep_items, w_ids)], dtype=np.float32)
        prompts_b = [it["prompt"] for it in rep_items]
        fov_obs_b = [it.get("live_fovea_obs", "") for it in rep_items]

        # 1. Unwrapped On-Policy Closed-Loop Group Rollout (G=4 per prompt, temperature=0.90)
        iq1_gpu = torch.from_numpy(iq1_np).to(device)
        cond1_gpu = torch.from_numpy(cond1_np).to(device)
        f_txts, f_caps, t1_txts, act_tags, traces = model.generate_foveated_closed_loop(
            iq1_gpu, cond1_gpu, prompts_b, live_fovea_obs=fov_obs_b,
            max_turn1_tokens=68, max_turn2_tokens=56,
            do_sample=True, temperature=0.90, return_rollout_traces=True,
        )

        rewards = np.zeros(b_roll, dtype=np.float32)
        low_snr_abstain_hits, low_snr_cnt = 0, 0
        high_snr_abstain_hits, high_snr_cnt = 0, 0
        fovea_hits, valid_js_hits = 0, 0
        for idx_r, (it, ft, fc, t1t, at) in enumerate(zip(rep_items, f_txts, f_caps, t1_txts, act_tags)):
            rv, dg = score_bayes_risk_rollout(it, ft, fc, t1t, at)
            rewards[idx_r] = rv
            fovea_hits += dg["used_fovea"]
            valid_js_hits += dg["valid_json"]
            if it["task_group"] == "T1_BAYES_HIER" and int(it["truth"]["order"]) >= 8:
                snr_aud = float(it["truth"].get("snr_db_audit_only", 99.0))
                if snr_aud <= 6.0:
                    low_snr_cnt += 1
                    low_snr_abstain_hits += dg["abstained"]
                elif snr_aud >= 16.0:
                    high_snr_cnt += 1
                    high_snr_abstain_hits += dg["abstained"]

        adv_np = np.zeros(b_roll, dtype=np.float32)
        for g_i in range(bp):
            sl = slice(g_i * gsz, (g_i + 1) * gsz)
            grp_r = rewards[sl]
            std_g = float(np.std(grp_r))
            if std_g > 1e-4:
                adv_np[sl] = np.clip((grp_r - float(np.mean(grp_r))) / (std_g + 1e-4), -2.5, 2.5)
            else:
                adv_np[sl] = 0.0

        micro_sz = 4
        mb_slices = [slice(s_i, min(b_roll, s_i + micro_sz)) for s_i in range(0, b_roll, micro_sz)]
        mb_tensors_list = [
            collate_rollout_traces(traces[sl], iq1_np[sl], cond1_np[sl], model.pad_id, device)
            for sl in mb_slices
        ]
        adv_t = torch.from_numpy(adv_np).to(device)

        # 2. In-place Reference Policy pi_SFT logprobs under no_grad (zero extra 8GB Qwen VRAM!)
        cur_backup = {k: p.detach().clone() for k, p in rl_param_dict.items()}
        ref_sup_lp_list = []
        with torch.no_grad():
            for k, p in rl_param_dict.items():
                p.copy_(ref_rl_tensors[k])
            model.eval()
            with torch.autocast("cuda", dtype=torch.float16):
                for mbt in mb_tensors_list:
                    r_lp, _, _ = model.compute_supervised_token_logprobs(*mbt)
                    ref_sup_lp_list.append(r_lp.detach())
            for k, p in rl_param_dict.items():
                p.copy_(cur_backup[k])
        del cur_backup

        local_toks = sum(int(r_lp.numel()) for r_lp in ref_sup_lp_list)
        tok_t = torch.tensor([float(local_toks)], device=device, dtype=torch.float64)
        dist.all_reduce(tok_t, op=dist.ReduceOp.SUM)
        g_toks = max(1.0, float(tok_t[0].item()))

        # 3. Single-Loss On-Policy GRPO Surrogate + KL Step across all 20 GPUs via 2x4 micro-batch DDP!
        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.15 + 0.425 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        model.train()
        model.encoder.eval()
        model.projector.eval()
        opt.zero_grad(set_to_none=True)

        local_loss_sum_val = 0.0
        local_kl_tok_sum = 0.0
        for mi, (sl, mbt, r_lp) in enumerate(zip(mb_slices, mb_tensors_list, ref_sup_lp_list)):
            sync_ctx = contextlib.nullcontext() if (mi == len(mb_slices) - 1) else ddp_model.no_sync()
            with sync_ctx:
                with torch.autocast("cuda", dtype=torch.float16):
                    mb_loss_sum, mb_toks, mb_kl = ddp_model(
                        *mbt,
                        grpo_advantages=adv_t[sl],
                        ref_sup_logprobs=r_lp,
                        kl_beta=args.kl_beta,
                    )
                scaler.scale(mb_loss_sum * (float(world) / g_toks)).backward()
            local_loss_sum_val += float(mb_loss_sum.detach().item())
            local_kl_tok_sum += float(mb_kl * mb_toks)

        stat_vec = torch.tensor([
            float(local_toks),
            float(local_loss_sum_val),
            float(np.sum(rewards)),
            float(b_roll),
            float(local_kl_tok_sum),
            float(fovea_hits),
            float(valid_js_hits),
            float(low_snr_abstain_hits),
            float(low_snr_cnt),
            float(high_snr_abstain_hits),
            float(high_snr_cnt),
        ], device=device, dtype=torch.float64)
        dist.all_reduce(stat_vec, op=dist.ReduceOp.SUM)

        g_loss = float(stat_vec[1].item()) / g_toks
        g_mean_r = float(stat_vec[2].item()) / max(1.0, float(stat_vec[3].item()))
        g_kl = float(stat_vec[4].item()) / g_toks
        g_fov_pct = 100.0 * float(stat_vec[5].item()) / max(1.0, float(stat_vec[3].item()))
        g_js_pct = 100.0 * float(stat_vec[6].item()) / max(1.0, float(stat_vec[3].item()))
        g_abs_low_pct = (100.0 * float(stat_vec[7].item()) / float(stat_vec[8].item())) if stat_vec[8].item() > 0 else 0.0
        g_abs_hi_pct = (100.0 * float(stat_vec[9].item()) / float(stat_vec[10].item())) if stat_vec[10].item() > 0 else 0.0

        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(list(rl_param_dict.values()), 0.8))
        scaler.step(opt)
        scaler.update()

        running_r = g_mean_r if running_r is None else (0.90 * running_r + 0.10 * g_mean_r)

        if step == 1 or step % 15 == 0 or step == total_steps:
            if rank == 0:
                el = time.perf_counter() - t_start
                rps = step * global_rollouts_per_step / max(el, 1e-3)
                eta_m = (total_steps - step) * global_rollouts_per_step / max(rps, 1.0) / 60.0
                mem_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                row = {
                    "step": step,
                    "rollouts_seen": step * global_rollouts_per_step,
                    "mean_bayes_reward": round(g_mean_r, 4),
                    "ema_bayes_reward": round(running_r, 4),
                    "grpo_loss": round(g_loss, 5),
                    "kl_to_sft": round(g_kl, 5),
                    "foveation_rate_pct": round(g_fov_pct, 2),
                    "low_snr_abstention_pct": round(g_abs_low_pct, 2),
                    "high_snr_abstention_pct": round(g_abs_hi_pct, 2),
                    "json_valid_pct": round(g_js_pct, 2),
                    "grad_norm": round(gnorm, 4),
                    "vram_reserved_gb": round(mem_gb, 2),
                    "rollouts_per_sec": round(rps, 1),
                }
                metrics_rows.append(row)
                atomic_csv(log_dir / "f2_bayes_grpo_metrics.csv", metrics_rows)
                print(
                    f"[Phase F2 v2 GRPO {world}xV100] step={step}/{total_steps} "
                    f"R={g_mean_r:+.4f} (EMA={running_r:+.4f}) KL={g_kl:.4f} "
                    f"Abstain(Low={g_abs_low_pct:.1f}%/Hi={g_abs_hi_pct:.1f}%) Fovea={g_fov_pct:.1f}% "
                    f"VRAM={mem_gb:.1f}GB speed={rps:.1f} roll/s ETA={eta_m:.1f}m",
                    flush=True,
                )

        if args.smoke_steps == 0 and (step % 120 == 0 or step == total_steps):
            if rank == 0:
                full_ad_sd = dict(sft_sd)
                for k, p in rl_param_dict.items():
                    full_ad_sd[k] = p.detach().cpu()
                torch.save(full_ad_sd, ckpt_dir / "last_fovea_grpo.pt")
                if running_r >= best_running_reward:
                    best_running_reward = running_r
                    torch.save(full_ad_sd, ckpt_dir / "best_fovea_grpo.pt")
            dist.barrier()

    assert encoder_tensor_sha256(model.encoder) == FROZEN_FULL_ENCODER_SHA256

    if rank == 0:
        full_ad_sd = dict(sft_sd)
        for k, p in rl_param_dict.items():
            full_ad_sd[k] = p.detach().cpu()
        if args.smoke_steps > 0:
            torch.save(full_ad_sd, out_dir / "smoke_fovea_grpo.pt")
            atomic_json(out_dir / "smoke_f2_pass.json", {
                "status": "F2_V2_GRPO_SMOKE_OK",
                "world_size": world,
                "mean_bayes_reward": round(g_mean_r, 4),
                "kl_to_sft": round(g_kl, 5),
                "frozen_encoder_sha256": model.encoder_sha256,
            })
        else:
            if not (ckpt_dir / "best_fovea_grpo.pt").is_file():
                torch.save(full_ad_sd, ckpt_dir / "best_fovea_grpo.pt")
            atomic_json(done_p, {
                "status": "F2_V2_GRPO_COMPLETE",
                "world_size": world,
                "total_steps": total_steps,
                "total_rollouts": total_steps * global_rollouts_per_step,
                "final_ema_bayes_reward": round(float(running_r), 4),
                "final_kl_to_sft": round(g_kl, 5),
                "frozen_encoder_sha256": model.encoder_sha256,
                "wall_seconds": round(time.perf_counter() - t_start, 2),
            })

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
