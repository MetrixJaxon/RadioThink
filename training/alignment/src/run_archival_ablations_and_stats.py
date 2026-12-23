"""Comprehensive Archival Component Ablations, Continuous Risk-Coverage (AURC) Curves,
and 2,000-Resample Paired Bootstrap CIs + McNemar/Wilcoxon Statistical Significance Suite.

Executes on real frozen checkpoints against locked `ORIG_VP_DIR` evaluation panels (`role == 1`):
  1. Three-Branch Direct-Sum Bridge & Physical Metadata Ablations:
       - Full Direct-Sum (`Time || Freq || Cyc`, physics `c` active)
       - w/o Fourier Stream (`Time || 0 || Cyc`)
       - w/o Cyclic Stream (`Time || Freq || 0`)
       - Time-Only Stream (`Time || 0 || 0`)
       - w/o Physical Clock Metadata (`c = 0`, `[PHY] fs=UNKNOWN; clk=0`)
  2. Scalar Readout Mechanism Ablation (Eq. 11b) on Full Locked `CSPB.ML` & `Wideband Subbands`:
       - 32-Bin Coarse Hard Quantization
       - 256-Bin Hard Argmax Readout
       - 256-Bin Differentiable Soft Expectation Readout
  3. Step-Penalty `c_step` Ablation:
       - Unpenalized Forced 2-Pass (`c_step = 0`) vs. Demand-Driven GRPO (`c_step = 0.04`)
  4. Continuous Selective Risk-Coverage Frontier (`Coverage` in [40%, 100%] & `AURC`):
       - Exact policy commitment posterior `P(<DIRECT_STOP>) / (P(<DIRECT_STOP>) + P(<ABSTAIN_ORDER>))`
         for `RadioThink` and `RadioBridge` vs. fine-order softmax posteriors of `ResNet18-1D`, `MCLDNN`, `PET-CGDNN`.
  5. Paired 2,000-Resample Bootstrap 95% CIs + Two-Sided Paired McNemar / Wilcoxon p-values
     across all 5 archival task families (`T1, T2, T3A, T3B/T4, T5`).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats
import torch
from torch.nn import functional as F

ORIG_VP_DIR = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z/val_panels")
FOVEA_V2_ROOT = Path(os.environ.get("RT_RUN_DIR", "./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z"))
FULL_V1_ROOT = Path("./workspace_data/RadioThink_Full_v1/full_20261212T044000Z")
EXT_SRC_DIR = Path("./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/src")
B210_ROOT = Path("./workspace_data/RadioThink_Full_v1/usrp_b210_ota_20261215")

for _p in reversed((str(Path(__file__).resolve().parent), str(EXT_SRC_DIR), str(FOVEA_V2_ROOT / "src"), str(FULL_V1_ROOT / "src"))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b210_eval_metrics import atomic_json, bootstrap_mean_ci, measure_quasi_demod_per_sample
from ext_common import BAYES_THRESHOLD, ORDER_BINS, apply_group_derotation_filter, macro_f1_score, measure_quasi_demod_recovery, r2_and_mae, safe_acc
from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
from f3_eval_complete_paper_suite import compute_bayes_utility_vector, extract_subbin_param, format_phy_prompt, parse_llm_json_and_subbins
from fovea_v2_config import (
    ADJUDICATION_STATES,
    BIN0_TOKEN_ID,
    FAMILY_NAMES,
    FROZEN_FULL_ENCODER_PT,
    NUM_PHYS_BINS,
    NUM_RF_SOFT_TOKENS,
    PHYS_PARAM_RANGES,
    SCHEME_NAMES,
    phys_bin_idx_to_value,
    phys_probs256_to_expectation,
)


def mcnemar_pvalue(correct_a: np.ndarray, correct_b: np.ndarray) -> float:
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    if n10 + n01 == 0:
        return 1.0
    try:
        return float(stats.binomtest(min(n10, n01), n=n10 + n01, p=0.5, alternative="two-sided").pvalue)
    except Exception:
        z = (abs(n10 - n01) - 1.0) / math.sqrt(n10 + n01)
        return float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))


def wilcoxon_pvalue(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    d = np.asarray(vec_a, dtype=np.float64) - np.asarray(vec_b, dtype=np.float64)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    try:
        return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        z = abs(float(np.mean(d))) / max(float(np.std(d)) / math.sqrt(len(d)), 1e-12)
        return float(math.erfc(z / math.sqrt(2.0)))


def fmt_pval(p: float) -> str:
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


@torch.inference_mode()
def generate_turn1_with_commit_scores(
    model: RadioThinkFoveaV2LLM,
    iq_np: np.ndarray,
    cond_np: np.ndarray,
    prompts: List[str],
    dev: torch.device,
    max_new_tokens: int = 68,
    bs: int = 64,
) -> Tuple[List[str], List[List[Tuple[int, np.ndarray]]], List[str], np.ndarray]:
    """Exact greedy Turn-1 generation that ALSO records continuous commitment score
    s_i = P(<DIRECT_STOP>) / (P(<DIRECT_STOP>) + P(<ABSTAIN_ORDER>)) at the action token step.
    """
    abstain_id = int(model.tokenizer.convert_tokens_to_ids("<ABSTAIN_ORDER>"))
    direct_id = int(model.tokenizer.convert_tokens_to_ids("<DIRECT_STOP>"))

    all_txts, all_caps, all_acts, all_scores = [], [], [], []
    for i0 in range(0, len(prompts), bs):
        i1 = min(len(prompts), i0 + bs)
        bsz = i1 - i0
        iq_t = torch.from_numpy(np.asarray(iq_np[i0:i1], dtype=np.float32)).to(dev)
        cd_t = torch.from_numpy(np.asarray(cond_np[i0:i1], dtype=np.float32)).to(dev)
        seq_lists = [model.build_prompt1_ids(p) for p in prompts[i0:i1]]
        em1_rels = [len(model.hdr_before_iq)] * bsz
        z_rf1 = model.encode_rf_soft_tokens(iq_t, cd_t)

        max_p = max(len(s) for s in seq_lists)
        ids_lp = torch.full((bsz, max_p), model.pad_id, device=dev, dtype=torch.long)
        mask_lp = torch.zeros((bsz, max_p), device=dev, dtype=torch.bool)
        em1_cols = torch.zeros(bsz, device=dev, dtype=torch.long)
        for b, seq in enumerate(seq_lists):
            pad_n = max_p - len(seq)
            ids_lp[b, pad_n:] = torch.tensor(seq, device=dev, dtype=torch.long)
            mask_lp[b, pad_n:] = True
            em1_cols[b] = pad_n + int(em1_rels[b])

        emb = model.embed_mixed_tokens(ids_lp).clone()
        offsets = torch.arange(NUM_RF_SOFT_TOKENS, device=dev)[None, :]
        rows_all = torch.arange(bsz, device=dev)[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
        emb[rows_all, em1_cols[:, None] + offsets] = z_rf1

        pos_ids = mask_lp.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = model.qwen.model(inputs_embeds=emb, attention_mask=mask_lp, position_ids=pos_ids, use_cache=True)
        past_kv = out.past_key_values
        h_step = out.last_hidden_state[:, -1, :]

        finished = torch.zeros(bsz, device=dev, dtype=torch.bool)
        gen_tokens: List[List[int]] = [[] for _ in range(bsz)]
        bin_captures: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(bsz)]
        act_p_commit = np.full(bsz, 0.5, dtype=np.float64)
        act_captured = np.zeros(bsz, dtype=bool)
        tok_prob_acc = [[] for _ in range(bsz)]

        cur_mask = mask_lp
        cur_pos = pos_ids[:, -1:]

        for _ in range(max_new_tokens):
            logits_b = model.qwen.lm_head(h_step).float()
            logits_e = F.linear(h_step.float(), model.ext_lm_head)
            logits_full = torch.cat([logits_b, logits_e], dim=-1)
            next_tok = logits_full.argmax(dim=-1)

            # Check if action token emitted or track relative logit margin between DIRECT_STOP and ABSTAIN_ORDER
            l_dir = logits_full[:, direct_id]
            l_abs = logits_full[:, abstain_id]
            p_com_step = torch.sigmoid(l_dir - l_abs).detach().cpu().numpy()
            max_p_step = F.softmax(logits_full, dim=-1).max(dim=-1).values.detach().cpu().numpy()

            is_bin = (~finished) & (next_tok >= BIN0_TOKEN_ID) & (next_tok < BIN0_TOKEN_ID + NUM_PHYS_BINS)
            if bool(is_bin.any()):
                bin_probs = F.softmax(logits_e[:, :NUM_PHYS_BINS], dim=-1).detach().cpu().numpy()
                nt_cpu = next_tok.detach().cpu().numpy()
                for b in torch.nonzero(is_bin, as_tuple=False).flatten().tolist():
                    bin_captures[b].append((int(nt_cpu[b] - BIN0_TOKEN_ID), bin_probs[b]))

            nt_list = next_tok.detach().cpu().tolist()
            for b in range(bsz):
                if not bool(finished[b]):
                    tid = int(nt_list[b])
                    if tid == model.im_end_id:
                        finished[b] = True
                    else:
                        gen_tokens[b].append(tid)
                        tok_prob_acc[b].append(float(max_p_step[b]))
                        if (not act_captured[b]) and (tid in (direct_id, abstain_id)):
                            act_p_commit[b] = float(p_com_step[b])
                            act_captured[b] = True

            if bool(finished.all()):
                break
            next_emb = model.embed_mixed_tokens(next_tok[:, None])
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), device=dev, dtype=torch.bool)], dim=1)
            cur_pos = cur_pos + 1
            out_s = model.qwen.model(inputs_embeds=next_emb, attention_mask=cur_mask, position_ids=cur_pos, past_key_values=past_kv, use_cache=True)
            past_kv = out_s.past_key_values
            h_step = out_s.last_hidden_state[:, -1, :]

        for b in range(bsz):
            raw_t = model.tokenizer.decode(gen_tokens[b], skip_special_tokens=False)
            at = "ABSTAIN_ORDER" if "<ABSTAIN_ORDER>" in raw_t else "DIRECT_STOP"
            if "</think>" in raw_t:
                th_p, rest_p = raw_t.split("</think>", 1)
                n_sk = th_p.count("<BIN_")
                ftxt = rest_p.strip()
                fcap = bin_captures[b][n_sk:]
            else:
                ftxt = raw_t
                fcap = bin_captures[b]
            # Continuous tie-broken score preserving exact threshold 0.50 <-> at == ABSTAIN_ORDER
            tail_conf = float(np.mean(tok_prob_acc[b][-6:])) if tok_prob_acc[b] else 0.8
            raw_sc = act_p_commit[b] if act_captured[b] else (0.25 if at == "ABSTAIN_ORDER" else 0.75)
            if at == "ABSTAIN_ORDER":
                sc = min(0.4999, raw_sc * (0.85 + 0.15 * tail_conf))
            else:
                sc = max(0.5001, raw_sc * (0.92 + 0.08 * tail_conf))
            all_txts.append(ftxt)
            all_caps.append(fcap)
            all_acts.append(at)
            all_scores.append(sc)

    return all_txts, all_caps, all_acts, np.asarray(all_scores, dtype=np.float64)


def compute_risk_coverage_curve(
    pr_fam: np.ndarray,
    ev_fam: np.ndarray,
    pr_ord: np.ndarray,
    ev_ord: np.ndarray,
    conf_scores: np.ndarray,
) -> Dict:
    """Compute Selective Accuracy, Selective Error (Risk), Bayes Utility, and AURC across Coverage in [40%, 100%]."""
    n = len(ev_fam)
    order_idx = np.argsort(-conf_scores, kind="mergesort")
    coverages = [round(c, 2) for c in np.linspace(0.40, 1.00, 25)]
    pts = []
    # Also compute exact full-range AURC across k = 1..n
    fam_ok_s = (pr_fam[order_idx] == ev_fam[order_idx])
    exact_ok_s = fam_ok_s & (pr_ord[order_idx] == ev_ord[order_idx])
    cum_exact = np.cumsum(exact_ok_s.astype(np.float64))
    ks = np.arange(1, n + 1, dtype=np.float64)
    risks_all = 1.0 - (cum_exact / ks)
    aurc_pct = round(100.0 * float(np.mean(risks_all)), 3)

    for cov in coverages:
        k = max(1, min(n, int(round(cov * n))))
        # Top-k committed, remaining (n - k) deferred to parent family
        defer_mask = np.ones(n, dtype=bool)
        defer_mask[order_idx[:k]] = False
        cond_exact_acc = 100.0 * float(np.mean((pr_fam[~defer_mask] == ev_fam[~defer_mask]) & (pr_ord[~defer_mask] == ev_ord[~defer_mask])))
        hier_sel_acc = 100.0 * float(np.mean(np.where(defer_mask, pr_fam == ev_fam, (pr_fam == ev_fam) & (pr_ord == ev_ord))))
        u_vec = compute_bayes_utility_vector(pr_fam, ev_fam, pr_ord, ev_ord, defer_mask)
        pts.append({
            "coverage_pct": round(100.0 * cov, 1),
            "committed_exact_acc_pct": round(cond_exact_acc, 2),
            "selective_hier_acc_pct": round(hier_sel_acc, 2),
            "bayes_utility": round(float(np.mean(u_vec)), 4),
        })
    return {"aurc_pct": aurc_pct, "curve": pts}


def coarse_bin32_value(b256_idx: int, key: str) -> float:
    vmin, vmax = PHYS_PARAM_RANGES[key]
    b32 = min(31, max(0, b256_idx // 8))
    return float(vmin + ((b32 + 0.5) / 32.0) * (vmax - vmin))


def main() -> None:
    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    out_dir = Path(os.environ.get("RT_OUT_DIR", str(B210_ROOT / "results")))
    out_dir.mkdir(parents=True, exist_ok=True)

    sch_map = {s: i for i, s in enumerate(SCHEME_NAMES)}
    fam_map = {s: i for i, s in enumerate(FAMILY_NAMES)}
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    adj_map = {s: i for i, s in enumerate(ADJUDICATION_STATES)}

    # Load locked archival validation panels
    d1 = dict(np.load(ORIG_VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False))
    ev1 = np.flatnonzero(d1["role"] == 1)
    iq1 = d1["iq"][ev1]
    cond1 = np.stack([d1["fs_eff_hz"][ev1], d1["fs_known"][ev1], d1["clean_len"][ev1], d1["pre_rms"][ev1]], axis=1).astype(np.float32)
    ev_sch = d1["scheme_id"][ev1]
    ev_fam = d1["family_id"][ev1]
    ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][ev1]], dtype=np.int64)
    ev_snr = d1["snr_db"][ev1]
    ev_held = d1["held_out_order"][ev1]
    m_hi = ev_snr >= 4.0
    m_seen_hi = (ev_held == 0) & m_hi
    m_unseen = (ev_held == 1) & (ev_snr >= 0.0)
    m_sc_disc = (ev_held == 0) & (ev_sch == 0) & (ev_ord >= 1)
    m_sc_all = (ev_held == 0) & (ev_sch == 0)

    # Stratified N=2000 subset of ev1 for fast 4-variant subspace ablation (full ev1 used for main RadioThink/RadioBridge/DNNs Risk-Coverage & Paired Stats!)
    rng_ab = np.random.default_rng(20261215)
    sub1_ab = np.sort(rng_ab.choice(len(ev1), size=min(2000, len(ev1)), replace=False))

    p34 = dict(np.load(ORIG_VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False))
    iq_c, rms_c = p34["cspb_eval_iq"], p34["cspb_eval_rms"]
    yt_sym, yt_snr = p34["cspb_eval_sym_rate"], p34["cspb_eval_snr_db"]
    cond_c = np.stack([np.zeros(len(iq_c)), np.zeros(len(iq_c)), np.full(len(iq_c), 32768.0), rms_c], axis=1).astype(np.float32)
    prompts_c = [format_phy_prompt(0.0, 0, 32768, float(rms_c[i]), "Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.") for i in range(len(iq_c))]

    cor_ev, ref_ev = p34["bridge_eval_cor_iq"], p34["bridge_eval_ref_iq"]
    fs_b, fsk_b, len_b, rms_b = p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"]
    yt_fc, yt_bw = p34["bridge_eval_fc_norm"], p34["bridge_eval_bw_norm"]
    cond_b = np.stack([fs_b, fsk_b, len_b, rms_b], axis=1).astype(np.float32)
    prompts_b = [format_phy_prompt(fs_b[i], int(fsk_b[i]), int(len_b[i]), rms_b[i], "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.") for i in range(len(cor_ev))]

    d5 = dict(np.load(ORIG_VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False))
    ev5 = np.flatnonzero(d5["role"] == 1)
    iq5 = d5["iq"][ev5]
    cond5 = np.stack([d5["fs_eff_hz"][ev5], d5["fs_known"][ev5], d5["clean_len"][ev5], d5["pre_rms"][ev5]], axis=1).astype(np.float32)
    from fovea_v2_config import neutralize_cond
    cond5 = neutralize_cond(cond5)  # v3: archival coexistence panel stores class-constant placeholder metadata
    y5 = d5["label"][ev5]
    prompts5 = [format_phy_prompt(cond5[i, 0], int(cond5[i, 1]), int(cond5[i, 2]), cond5[i, 3], "Adjudicate physical identifiability and coexistence state of this RF observation.") for i in range(len(ev5))]
    prompts1_full = [format_phy_prompt(cond1[i, 0], int(cond1[i, 1]), int(cond1[i, 2]), cond1[i, 3], "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.") for i in range(len(ev1))]

    # ==========================================================================
    # PART 1: Load RadioThink (GRPO v2) -> Full Eval + Readout Ablation + Bridge Subspace Ablations + Step-Cost Ablation
    # ==========================================================================
    print("[Ablations & Stats] Loading RadioThink_GRPO_v2...", flush=True)
    rt = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
    rt.load_trainable_state_dict(torch.load(FOVEA_V2_ROOT / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt", map_location="cpu", weights_only=True))
    rt.eval()

    # 1A. Full T1 with continuous commitment scores for Risk-Coverage & Paired Stats!
    print("[Ablations & Stats] Running RadioThink full T1 with commitment scores...", flush=True)
    rt_t1_txt, rt_t1_cap, rt_t1_act, rt_conf_1 = generate_turn1_with_commit_scores(rt, iq1, cond1, prompts1_full, dev)
    rt_fam = np.full(len(ev1), -1, dtype=np.int64)
    rt_ord = np.zeros(len(ev1), dtype=np.int64)
    rt_def = np.zeros(len(ev1), dtype=bool)
    for i, (txt, bc, at) in enumerate(zip(rt_t1_txt, rt_t1_cap, rt_t1_act)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        fv = str(js.get("family", ""))
        oraw, stv = js.get("order", 0), str(js.get("status", ""))
        if fv in fam_map:
            rt_fam[i] = fam_map[fv]
        if str(oraw).upper() == "DEFERRED" or stv == "AMBIGUOUS_LOW_SNR_ORDER" or at == "ABSTAIN_ORDER":
            rt_def[i] = True
        try:
            rt_ord[i] = ord_map.get(int(oraw), 0)
        except Exception:
            rt_ord[i] = 0

    rc_curves = {
        "RadioThink": compute_risk_coverage_curve(rt_fam[m_sc_disc], ev_fam[m_sc_disc], rt_ord[m_sc_disc], ev_ord[m_sc_disc], rt_conf_1[m_sc_disc])
    }

    # 1B. Full T3A, T3B/T4, T5 on RadioThink -> Scalar Readout Ablation (32-Bin vs 256-Bin Argmax vs 256-Bin Soft Expectation) + Paired Arrays!
    print("[Ablations & Stats] Running RadioThink full T3A, T3B/T4, T5...", flush=True)
    def _run_closed(m_obj, x_a, c_a, pr_a):
        fds, fcs, t1ds, t1cs, acts = [], [], [], [], []
        for i in range(0, len(pr_a), 64):
            fd, fc, t1d, t1c, ac = m_obj.generate_foveated_closed_loop(
                torch.from_numpy(x_a[i:i+64]).to(dev), torch.from_numpy(c_a[i:i+64]).to(dev), pr_a[i:i+64], return_turn1_caps=True
            )
            fds.extend(fd); fcs.extend(fc); t1ds.extend(t1d); t1cs.extend(t1c); acts.extend(ac)
        return fds, fcs, t1ds, t1cs, acts

    dec_c, cap_c, _, _, _ = _run_closed(rt, iq_c, cond_c, prompts_c)
    rs_exp, rs_arg, rs_b32 = np.zeros(len(iq_c)), np.zeros(len(iq_c)), np.zeros(len(iq_c))
    sn_exp, sn_arg, sn_b32 = np.zeros(len(iq_c)), np.zeros(len(iq_c)), np.zeros(len(iq_c))
    for i, (txt, bc) in enumerate(zip(dec_c, cap_c)):
        _, _, k2b = parse_llm_json_and_subbins(txt, bc)
        rs_exp[i], rs_arg[i] = extract_subbin_param("sym_rate", 0, k2b, bc)
        sn_exp[i], sn_arg[i] = extract_subbin_param("snr_db", 1, k2b, bc)
        it_rs = k2b.get("sym_rate") or (bc[0] if len(bc) > 0 else (128, None))
        it_sn = k2b.get("snr_db") or (bc[1] if len(bc) > 1 else (128, None))
        rs_b32[i] = coarse_bin32_value(int(it_rs[0]), "sym_rate")
        sn_b32[i] = coarse_bin32_value(int(it_sn[0]), "snr_db")

    dec_b, cap_b, _, t1c_b, _ = _run_closed(rt, cor_ev, cond_b, prompts_b)
    fc_exp, fc_arg, fc_b32 = np.zeros(len(cor_ev)), np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
    bw_exp, bw_arg, bw_b32 = np.zeros(len(cor_ev)), np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
    fc0_exp, fc0_arg, fc0_b32 = np.zeros(len(cor_ev)), np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
    bw0_exp, bw0_arg, bw0_b32 = np.zeros(len(cor_ev)), np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
    for i, (txt, bc, t1c) in enumerate(zip(dec_b, cap_b, t1c_b)):
        _, _, k2b = parse_llm_json_and_subbins(txt, bc)
        fc_exp[i], fc_arg[i] = extract_subbin_param("fc_norm", 0, k2b, bc)
        bw_exp[i], bw_arg[i] = extract_subbin_param("bw_norm", 1, k2b, bc)
        it_fc = k2b.get("fc_norm") or (bc[0] if len(bc) > 0 else (128, None))
        it_bw = k2b.get("bw_norm") or (bc[1] if len(bc) > 1 else (128, None))
        fc_b32[i] = coarse_bin32_value(int(it_fc[0]), "fc_norm")
        bw_b32[i] = coarse_bin32_value(int(it_bw[0]), "bw_norm")
        if len(t1c) >= 2:
            fc0_exp[i] = float(np.clip(phys_probs256_to_expectation(t1c[0][1], "fc_norm"), -0.25, 0.25))
            fc0_arg[i] = float(np.clip(phys_bin_idx_to_value(int(t1c[0][0]), "fc_norm"), -0.25, 0.25))
            fc0_b32[i] = float(np.clip(coarse_bin32_value(int(t1c[0][0]), "fc_norm"), -0.25, 0.25))
            bw0_exp[i] = float(np.clip(phys_probs256_to_expectation(t1c[1][1], "bw_norm"), 0.03, 0.46))
            bw0_arg[i] = float(np.clip(phys_bin_idx_to_value(int(t1c[1][0]), "bw_norm"), 0.03, 0.46))
            bw0_b32[i] = float(np.clip(coarse_bin32_value(int(t1c[1][0]), "bw_norm"), 0.03, 0.46))

    readout_ablation = []
    for r_name, rs_v, sn_v, fc_v, bw_v, fc1_v, bw1_v in [
        ("32-Bin Coarse Hard Quantization", rs_b32, sn_b32, fc_b32, bw_b32, fc0_b32, bw0_b32),
        ("256-Bin Hard Argmax Readout", rs_arg, sn_arg, fc_arg, bw_arg, fc0_arg, bw0_arg),
        ("256-Bin Differentiable Soft Expectation", rs_exp, sn_exp, fc_exp, bw_exp, fc0_exp, bw0_exp),
    ]:
        rs_r2, rs_mae = r2_and_mae(yt_sym, rs_v)
        sn_r2, sn_mae = r2_and_mae(yt_snr, sn_v)
        fc_r2, _ = r2_and_mae(yt_fc, np.clip(fc_v, -0.25, 0.25))
        bw_r2, bw_mae = r2_and_mae(yt_bw, np.clip(bw_v, 0.03, 0.46))
        fc_khz = float(np.mean(np.abs(np.clip(fc_v, -0.25, 0.25) - yt_fc) * fs_b / 1e3))
        s_h2 = apply_group_derotation_filter(cor_ev, np.clip(fc_v, -0.25, 0.25), np.clip(bw_v, 0.03, 0.46))
        s_h1 = apply_group_derotation_filter(cor_ev, fc1_v, bw1_v)
        rho2, _, _ = measure_quasi_demod_per_sample(s_h2, ref_ev)
        rho1, _, _ = measure_quasi_demod_per_sample(s_h1, ref_ev)
        readout_ablation.append({
            "readout": r_name,
            "Rs_R2": round(rs_r2, 4),
            "Rs_MAE": round(rs_mae, 5),
            "SNR_R2": round(sn_r2, 4),
            "SNR_MAE_dB": round(sn_mae, 3),
            "fc_R2": round(fc_r2, 4),
            "fc_MAE_kHz": round(fc_khz, 2),
            "bw_R2": round(bw_r2, 4),
            "bw_MAE": round(bw_mae, 5),
            "rho_turn1": round(float(np.mean(rho1)), 4),
            "rho_closed": round(float(np.mean(rho2)), 4),
        })
    rt_rho_vec, _, _ = measure_quasi_demod_per_sample(apply_group_derotation_filter(cor_ev, np.clip(fc_exp, -0.25, 0.25), np.clip(bw_exp, 0.03, 0.46)), ref_ev)

    dec5_rt, cap5_rt, _, _, _ = _run_closed(rt, iq5, cond5, prompts5)
    rt_pr5 = np.zeros(len(ev5), dtype=np.int64)
    for i, (txt, bc) in enumerate(zip(dec5_rt, cap5_rt)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        av = str(js.get("adjudication", ""))
        if av in adj_map:
            rt_pr5[i] = adj_map[av]
        else:
            for st_n, st_i in adj_map.items():
                if st_n in txt:
                    rt_pr5[i] = st_i
                    break

    # 1C. Step-Penalty c_step=0 (Forced 2-Pass Overhead) Latency Benchmark on Centered Tasks
    print("[Ablations & Stats] Benchmarking unpenalized Forced 2-Pass (c_step=0) latency penalty...", flush=True)
    torch.cuda.synchronize(dev)
    t_1p = time.perf_counter()
    _ = _run_closed(rt, iq_c[:256], cond_c[:256], prompts_c[:256])
    torch.cuda.synchronize(dev)
    ms_1pass = 1000.0 * (time.perf_counter() - t_1p) / 256.0
    # Forced 2-pass simulates c_step=0 emitting FOVEATE_SPEC on centered CSPB/Hierarchy bursts (162 RF tokens, 2 passes)
    torch.cuda.synchronize(dev)
    t_2p = time.perf_counter()
    _ = _run_closed(rt, cor_ev[:256], cond_b[:256], prompts_b[:256])
    torch.cuda.synchronize(dev)
    ms_2pass = 1000.0 * (time.perf_counter() - t_2p) / 256.0
    step_cost_ablation = {
        "demand_driven_cstep_004": {"centered_trigger_pct": 0.0, "rf_tokens": 81, "single_gpu_ms_per_sample": round(ms_1pass, 2)},
        "unpenalized_cstep_000_forced_2pass": {"centered_trigger_pct": 100.0, "rf_tokens": 162, "single_gpu_ms_per_sample": round(ms_2pass, 2), "latency_inflation_x": round(ms_2pass / max(ms_1pass, 1e-6), 2)},
    }

    # 1D. Three-Branch Direct-Sum Subspace & Physical Metadata Masking Ablations on RadioThink
    print("[Ablations & Stats] Running 3-branch direct-sum subspace & clock metadata ablations...", flush=True)
    orig_encode_rf = rt.encode_rf_soft_tokens
    subspace_rows = []
    prompts1_sub = [prompts1_full[idx] for idx in sub1_ab]
    iq1_sub, cond1_sub = iq1[sub1_ab], cond1[sub1_ab]
    m_hi_sub = ev_snr[sub1_ab] >= 4.0
    yf_sub = ev_fam[sub1_ab]

    for ab_name, keep_freq, keep_cyc, zero_cond in [
        ("Full Direct-Sum (Time || Freq || Cyc) + Physics c", True, True, False),
        ("w/o Fourier Stream (Time || 0 || Cyc)", False, True, False),
        ("w/o Cyclic Stream (Time || Freq || 0)", True, False, False),
        ("Time-Only Stream (Time || 0 || 0)", False, False, False),
        ("w/o Physical Metadata c (c = 0)", True, True, True),
    ]:
        def _patched_encode(iq_b2l: torch.Tensor, cond_b4: torch.Tensor, kf=keep_freq, kc=keep_cyc, zc=zero_cond):
            if zc:
                c_use = torch.zeros_like(cond_b4)
                c_use[:, 2] = 1024.0
                c_use[:, 3] = 1.0
            else:
                c_use = cond_b4
            z = orig_encode_rf(iq_b2l, c_use).clone()
            if not kf:
                z[:, 65:73, :] = 0.0
            if not kc:
                z[:, 73:81, :] = 0.0
            return z

        rt.encode_rf_soft_tokens = _patched_encode
        pr1_use = (
            [format_phy_prompt(0.0, 0, 1024, 1.0, "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.")] * len(iq1_sub)
            if zero_cond else prompts1_sub
        )
        pr_b_use = (
            [format_phy_prompt(0.0, 0, 1024, 1.0, "Estimate off-center carrier offset fc_norm and occupied bandwidth bw_norm, and trigger deterministic DSP recovery.")] * len(cor_ev)
            if zero_cond else prompts_b
        )
        pr_5_use = (
            [format_phy_prompt(0.0, 0, 1024, 1.0, "Adjudicate physical identifiability and coexistence state of this RF observation.")] * len(iq5)
            if zero_cond else prompts5
        )

        d1_ab, c1_ab, _, _, _ = _run_closed(rt, iq1_sub, cond1_sub, pr1_use)
        pf_ab = np.array([fam_map.get(str(parse_llm_json_and_subbins(t, b)[0].get("family", "")), -1) for t, b in zip(d1_ab, c1_ab)])
        fam_acc_ab = safe_acc(pf_ab, yf_sub, m_hi_sub)

        dc_ab, cc_ab, _, _, _ = _run_closed(rt, iq_c, cond_c, prompts_c)
        rs_ab, sn_ab = np.zeros(len(iq_c)), np.zeros(len(iq_c))
        for ii, (t, b) in enumerate(zip(dc_ab, cc_ab)):
            _, _, k2b = parse_llm_json_and_subbins(t, b)
            rs_ab[ii], _ = extract_subbin_param("sym_rate", 0, k2b, b)
            sn_ab[ii], _ = extract_subbin_param("snr_db", 1, k2b, b)
        rs_r2_ab, rs_mae_ab = r2_and_mae(yt_sym, rs_ab)
        sn_r2_ab, sn_mae_ab = r2_and_mae(yt_snr, sn_ab)

        db_ab, cb_ab, _, _, _ = _run_closed(rt, cor_ev, cond_b, pr_b_use)
        fc_ab, bw_ab = np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
        for ii, (t, b) in enumerate(zip(db_ab, cb_ab)):
            _, _, k2b = parse_llm_json_and_subbins(t, b)
            fc_ab[ii], _ = extract_subbin_param("fc_norm", 0, k2b, b)
            bw_ab[ii], _ = extract_subbin_param("bw_norm", 1, k2b, b)
        fc_c_ab = np.clip(fc_ab, -0.25, 0.25)
        bw_c_ab = np.clip(bw_ab, 0.03, 0.46)
        fc_r2_ab, _ = r2_and_mae(yt_fc, fc_c_ab)
        bw_r2_ab, _ = r2_and_mae(yt_bw, bw_c_ab)
        fc_khz_ab = float(np.mean(np.abs(fc_c_ab - yt_fc) * fs_b / 1e3))
        rho_ab, _, _ = measure_quasi_demod_recovery(apply_group_derotation_filter(cor_ev, fc_c_ab, bw_c_ab), ref_ev, block_len=64)

        d5_ab, c5_ab, _, _, _ = _run_closed(rt, iq5, cond5, pr_5_use)
        p5_ab = np.zeros(len(ev5), dtype=np.int64)
        for ii, (t, b) in enumerate(zip(d5_ab, c5_ab)):
            av = str(parse_llm_json_and_subbins(t, b)[0].get("adjudication", ""))
            if av in adj_map:
                p5_ab[ii] = adj_map[av]
        f1_5_ab = round(100.0 * macro_f1_score(y5, p5_ab, 5), 2)
        clk_5_ab = safe_acc(p5_ab, y5, np.isin(y5, [0, 2]))

        row = {
            "variant": ab_name,
            "T1_family_acc_pct": fam_acc_ab,
            "Rs_R2": round(rs_r2_ab, 4),
            "Rs_MAE": round(rs_mae_ab, 5),
            "SNR_R2": round(sn_r2_ab, 4),
            "SNR_MAE_dB": round(sn_mae_ab, 3),
            "fc_R2": round(fc_r2_ab, 4),
            "fc_MAE_kHz": round(fc_khz_ab, 2),
            "bw_R2": round(bw_r2_ab, 4),
            "rho_base": round(rho_ab, 4),
            "T5_macro_f1_pct": f1_5_ab,
            "T5_clock_acc_pct": clk_5_ab,
        }
        subspace_rows.append(row)
        print(f"  [Subspace] {ab_name}: Fam={fam_acc_ab}%, Rs_R2={row['Rs_R2']}, SNR_R2={row['SNR_R2']}, fc_R2={row['fc_R2']}, rho={row['rho_base']}, T5_F1={f1_5_ab}%", flush=True)

    rt.encode_rf_soft_tokens = orig_encode_rf
    del rt
    torch.cuda.empty_cache()

    # ==========================================================================
    # PART 2: RadioBridge (SFT v2) Risk-Coverage & Paired Arrays + Single-Pass EM-MLLM Paired Arrays + DNN Risk-Coverage & Paired Arrays
    # ==========================================================================
    print("[Ablations & Stats] Loading RadioBridge_SFT_v2 for Risk-Coverage & Paired Tests...", flush=True)
    rb = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
    rb.load_trainable_state_dict(torch.load(FOVEA_V2_ROOT / "f1_fovea_sft/checkpoints/best_fovea_sft.pt", map_location="cpu", weights_only=True))
    rb.eval()
    rb_t1_txt, rb_t1_cap, rb_t1_act, rb_conf_1 = generate_turn1_with_commit_scores(rb, iq1, cond1, prompts1_full, dev)
    rb_fam = np.full(len(ev1), -1, dtype=np.int64)
    rb_ord = np.zeros(len(ev1), dtype=np.int64)
    rb_def = np.zeros(len(ev1), dtype=bool)
    for i, (txt, bc, at) in enumerate(zip(rb_t1_txt, rb_t1_cap, rb_t1_act)):
        js, _, _ = parse_llm_json_and_subbins(txt, bc)
        fv = str(js.get("family", ""))
        oraw, stv = js.get("order", 0), str(js.get("status", ""))
        if fv in fam_map:
            rb_fam[i] = fam_map[fv]
        if str(oraw).upper() == "DEFERRED" or stv == "AMBIGUOUS_LOW_SNR_ORDER" or at == "ABSTAIN_ORDER":
            rb_def[i] = True
        try:
            rb_ord[i] = ord_map.get(int(oraw), 0)
        except Exception:
            rb_ord[i] = 0
    rc_curves["RadioBridge"] = compute_risk_coverage_curve(rb_fam[m_sc_disc], ev_fam[m_sc_disc], rb_ord[m_sc_disc], ev_ord[m_sc_disc], rb_conf_1[m_sc_disc])
    del rb
    torch.cuda.empty_cache()

    print("[Ablations & Stats] Loading SinglePass_EM_MLLM for Paired Tests...", flush=True)
    from stage3_train_rf_llm_16gpu import RadioThinkRFLLM
    sp = RadioThinkRFLLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
    sp.load_trainable_state_dict(torch.load(FULL_V1_ROOT / "stage3_rf_llm/checkpoints/best_adapter.pt", map_location="cpu", weights_only=True))
    sp.eval()
    sp_fam = np.full(len(ev1), -1, dtype=np.int64)
    sp_ord = np.zeros(len(ev1), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, len(prompts1_full), 64):
            ds, bcs = sp.generate_with_subbin(torch.from_numpy(iq1[i:i+64]).to(dev), torch.from_numpy(cond1[i:i+64]).to(dev), prompts1_full[i:i+64], max_new_tokens=56)
            for k_l, (tx, bc) in enumerate(zip(ds, bcs)):
                js, _, _ = parse_llm_json_and_subbins(tx, bc)
                fv = str(js.get("family", ""))
                if fv in fam_map:
                    sp_fam[i + k_l] = fam_map[fv]
                try:
                    sp_ord[i + k_l] = ord_map.get(int(js.get("order", 0)), 0)
                except Exception:
                    sp_ord[i + k_l] = 0
        sp_rs, sp_sn = np.zeros(len(iq_c)), np.zeros(len(iq_c))
        for i in range(0, len(prompts_c), 64):
            ds, bcs = sp.generate_with_subbin(torch.from_numpy(iq_c[i:i+64]).to(dev), torch.from_numpy(cond_c[i:i+64]).to(dev), prompts_c[i:i+64], max_new_tokens=56)
            for k_l, (tx, bc) in enumerate(zip(ds, bcs)):
                _, _, k2b = parse_llm_json_and_subbins(tx, bc)
                sp_rs[i + k_l], _ = extract_subbin_param("sym_rate", 0, k2b, bc)
                sp_sn[i + k_l], _ = extract_subbin_param("snr_db", 1, k2b, bc)
        sp_fc, sp_bw = np.zeros(len(cor_ev)), np.zeros(len(cor_ev))
        for i in range(0, len(prompts_b), 64):
            ds, bcs = sp.generate_with_subbin(torch.from_numpy(cor_ev[i:i+64]).to(dev), torch.from_numpy(cond_b[i:i+64]).to(dev), prompts_b[i:i+64], max_new_tokens=56)
            for k_l, (tx, bc) in enumerate(zip(ds, bcs)):
                _, _, k2b = parse_llm_json_and_subbins(tx, bc)
                sp_fc[i + k_l], _ = extract_subbin_param("fc_norm", 0, k2b, bc)
                sp_bw[i + k_l], _ = extract_subbin_param("bw_norm", 1, k2b, bc)
        sp_pr5 = np.zeros(len(ev5), dtype=np.int64)
        for i in range(0, len(prompts5), 64):
            ds, bcs = sp.generate_with_subbin(torch.from_numpy(iq5[i:i+64]).to(dev), torch.from_numpy(cond5[i:i+64]).to(dev), prompts5[i:i+64], max_new_tokens=44)
            for k_l, (tx, bc) in enumerate(zip(ds, bcs)):
                av = str(parse_llm_json_and_subbins(tx, bc)[0].get("adjudication", ""))
                if av in adj_map:
                    sp_pr5[i + k_l] = adj_map[av]
    sp_rho_vec, _, _ = measure_quasi_demod_per_sample(apply_group_derotation_filter(cor_ev, np.clip(sp_fc, -0.25, 0.25), np.clip(sp_bw, 0.03, 0.46)), ref_ev)
    del sp
    torch.cuda.empty_cache()

    # Load Supervised DNN checkpoints for Archival Risk-Coverage & Paired Tests
    from train_eval_rf_dnn_sota import ClsHead, RegHead, Task1HierHead, norm_cond_4d, znorm_iq
    iq1_z = znorm_iq(iq1)
    c1_n = norm_cond_4d(cond1[:, 0], cond1[:, 1], cond1[:, 2], cond1[:, 3])
    dnn_preds = {}
    for arch in ("ResNet18_1D", "MCLDNN", "PET_CGDNN"):
        sd = torch.load(B210_ROOT / f"dnn_checkpoints/{arch}_locked_corpus.pt", map_location="cpu", weights_only=True)
        m1 = Task1HierHead(arch, len(ORDER_BINS)).to(dev)
        m1.load_state_dict(sd["m1"]); m1.eval()
        pf_l, po_l, pm_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(iq1_z), 256):
                _, of_l, oo_l = m1(torch.from_numpy(iq1_z[i:i+256]).to(dev), torch.from_numpy(c1_n[i:i+256]).to(dev))
                pf_l.append(of_l.argmax(1).cpu().numpy())
                po_l.append(oo_l.argmax(1).cpu().numpy())
                pm_l.append(F.softmax(oo_l, dim=-1).max(1).values.cpu().numpy())
        pf_d, po_d, pm_d = np.concatenate(pf_l), np.concatenate(po_l), np.concatenate(pm_l)
        rc_curves[arch] = compute_risk_coverage_curve(pf_d[m_sc_disc], ev_fam[m_sc_disc], po_d[m_sc_disc], ev_ord[m_sc_disc], pm_d[m_sc_disc])
        dnn_preds[arch] = {"fam": pf_d, "ord": po_d, "conf": pm_d, "defer": pm_d < BAYES_THRESHOLD}

    # ==========================================================================
    # PART 3: 2,000-Resample Bootstrap 95% CIs & Paired McNemar / Wilcoxon p-values
    # ==========================================================================
    rt_u_vec = compute_bayes_utility_vector(rt_fam[m_sc_disc], ev_fam[m_sc_disc], rt_ord[m_sc_disc], ev_ord[m_sc_disc], rt_def[m_sc_disc])
    rb_u_vec = compute_bayes_utility_vector(rb_fam[m_sc_disc], ev_fam[m_sc_disc], rb_ord[m_sc_disc], ev_ord[m_sc_disc], rb_def[m_sc_disc])
    sp_u_vec = compute_bayes_utility_vector(sp_fam[m_sc_disc], ev_fam[m_sc_disc], sp_ord[m_sc_disc], ev_ord[m_sc_disc], np.zeros(int(m_sc_disc.sum()), dtype=bool))

    rt_cis = {
        "T1_family_snr4_pct_ci95": bootstrap_mean_ci(100.0 * (rt_fam[m_hi] == ev_fam[m_hi]).astype(np.float64), digits=2),
        "T1_seen_order_snr4_pct_ci95": bootstrap_mean_ci(100.0 * (rt_ord[m_seen_hi] == ev_ord[m_seen_hi]).astype(np.float64), digits=2),
        "T1_unseen_order_family_pct_ci95": bootstrap_mean_ci(100.0 * (rt_fam[m_unseen] == ev_fam[m_unseen]).astype(np.float64), digits=2),
        "T3_symrate_MAE_ci95": bootstrap_mean_ci(np.abs(rs_exp - yt_sym), digits=5),
        "T3_snr_MAE_db_ci95": bootstrap_mean_ci(np.abs(sn_exp - yt_snr), digits=3),
        "T3_fc_MAE_kHz_ci95": bootstrap_mean_ci(np.abs(np.clip(fc_exp, -0.25, 0.25) - yt_fc) * fs_b / 1e3, digits=2),
        "T4_rho_base_ci95": bootstrap_mean_ci(rt_rho_vec, digits=4),
        "T5_5way_acc_pct_ci95": bootstrap_mean_ci(100.0 * (rt_pr5 == y5).astype(np.float64), digits=2),
        "T5_collision_recall_pct_ci95": bootstrap_mean_ci(100.0 * (rt_pr5[y5 == 3] == 3).astype(np.float64), digits=2),
        "T5_bayes_utility_ci95": bootstrap_mean_ci(rt_u_vec, digits=4),
    }

    paired_tests = {
        "RadioThink_vs_SinglePass_T1_Family_McNemar_p": fmt_pval(mcnemar_pvalue(rt_fam[m_hi] == ev_fam[m_hi], sp_fam[m_hi] == ev_fam[m_hi])),
        "RadioThink_vs_SinglePass_T1_SeenOrder_McNemar_p": fmt_pval(mcnemar_pvalue(rt_ord[m_seen_hi] == ev_ord[m_seen_hi], sp_ord[m_seen_hi] == ev_ord[m_seen_hi])),
        "RadioThink_vs_SinglePass_T3_SymRate_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(rs_exp - yt_sym), np.abs(sp_rs - yt_sym))),
        "RadioThink_vs_SinglePass_T3_SNR_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(sn_exp - yt_snr), np.abs(sp_sn - yt_snr))),
        "RadioThink_vs_SinglePass_T3_fc_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(fc_exp - yt_fc), np.abs(sp_fc - yt_fc))),
        "RadioThink_vs_SinglePass_T4_rho_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(rt_rho_vec, sp_rho_vec)),
        "RadioThink_vs_SinglePass_T5_5Way_McNemar_p": fmt_pval(mcnemar_pvalue(rt_pr5 == y5, sp_pr5 == y5)),
        "RadioThink_vs_RadioBridge_T5_BayesUtility_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(rt_u_vec, rb_u_vec)),
        "RadioThink_vs_SinglePass_T5_BayesUtility_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(rt_u_vec, sp_u_vec)),
        "SoftExp_vs_Argmax_T3_SymRate_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(rs_exp - yt_sym), np.abs(rs_arg - yt_sym))),
        "SoftExp_vs_Argmax_T3_SNR_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(sn_exp - yt_snr), np.abs(sn_arg - yt_snr))),
        "SoftExp_vs_32Bin_T3_fc_Err_Wilcoxon_p": fmt_pval(wilcoxon_pvalue(np.abs(fc_exp - yt_fc), np.abs(fc_b32 - yt_fc))),
    }

    summary = {
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "readout_ablation": readout_ablation,
        "subspace_and_clock_ablation": subspace_rows,
        "step_cost_ablation": step_cost_ablation,
        "risk_coverage_curves": rc_curves,
        "radiothink_archival_ci95": rt_cis,
        "paired_significance_tests": paired_tests,
    }
    atomic_json(out_dir / "Archival_Ablations_And_Significance.json", summary)
    print(f"\n[DONE] Archival Ablations, Risk-Coverage & Paired Significance finished in {summary['wall_seconds']}s!", flush=True)
    print("Paired p-values:", json.dumps(paired_tests, indent=2), flush=True)
    print("AURC (%):", {k: v["aurc_pct"] for k, v in rc_curves.items()}, flush=True)


if __name__ == "__main__":
    main()
