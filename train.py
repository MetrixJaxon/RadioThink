#!/usr/bin/env python3
"""Two-stage multi-task SFT and prefix-cached online trajectory GRPO training for RadioThink."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from radiothink.data import MultiSubbandSceneDataset, collate_scenes
from radiothink.dsp import reconstruct_and_correlate
from radiothink.model import FAMILY_NAMES, SCHEME_NAMES, RadioThinkUnifiedModel, make_grpo_step_feat

ROOT = Path(__file__).resolve().parent

RULE_NAMES = (
    "ENV_LINEAR", "ENV_CONST", "BAUD_LOW", "BAUD_HIGH", "OPP_HALF_BLK", "SAME_HALF_BLK",
    "COND_PA_SIDE", "COND_DISP_SIDE", "COND_CONTRA_PA", "COND_CONTRA_DISP",
)
INTENT_PHRASES = (
    "linear amplitude modulation",
    "constant envelope phase frequency",
    "low symbol baud narrowband",
    "high symbol baud wideband",
    "opposite frequency sideband",
    "same frequency sideband",
)
UTILITY_WEIGHTS = (1.20, 0.95, 0.55, 0.25)


def build_sft_text_targets(
    rule_ids: torch.Tensor,
    blk_slots: torch.Tensor,
    wide_feats: torch.Tensor,
    schemes: torch.Tensor,
    families: torch.Tensor,
    orders: torch.Tensor,
) -> Tuple[List[str], List[str]]:
    thinks, jsons = [], []
    for i in range(len(rule_ids)):
        rname = RULE_NAMES[int(rule_ids[i])]
        k_blk = int(blk_slots[i])
        blk_pos = float(wide_feats[i, k_blk, 4]) > 0.0
        if rname == "ENV_LINEAR":
            g = 0
        elif rname == "ENV_CONST":
            g = 1
        elif rname == "BAUD_LOW":
            g = 2
        elif rname == "BAUD_HIGH":
            g = 3
        elif rname == "OPP_HALF_BLK":
            g = 4
        elif rname == "SAME_HALF_BLK":
            g = 5
        elif rname == "COND_PA_SIDE":
            g = 0 if blk_pos else 1
        elif rname == "COND_DISP_SIDE":
            g = 2 if blk_pos else 3
        elif rname == "COND_CONTRA_PA":
            g = 1 if blk_pos else 0
        else:
            g = 3 if blk_pos else 2
        side_w = "upper" if blk_pos else "lower"
        thinks.append(f"<think>jammer {side_w}; target {INTENT_PHRASES[g]}</think>")
        jsons.append(
            json.dumps(
                {
                    "scheme": SCHEME_NAMES[int(schemes[i])],
                    "family": FAMILY_NAMES[int(families[i])],
                    "order": int(orders[i]),
                },
                separators=(",", ":"),
            )
        )
    return thinks, jsons


def build_sft_optimizer(model: RadioThinkUnifiedModel):
    spec_dec, spec_nodec, time_dec, time_nodec, head_dec, head_nodec, lora_ps = [], [], [], [], [], [], []
    ext_ps = [model.ext_embed, model.ext_lm_head]

    for name, p in model.named_parameters():
        if not p.requires_grad or name in ("ext_embed", "ext_lm_head"):
            continue
        if name.startswith("grpo_"):
            p.requires_grad_(False)
            continue
        is_dec = p.ndim >= 2 and not name.endswith(".bias")
        if name.startswith(("projector.fourier_", "projector.cyclic_")):
            (spec_dec if is_dec else spec_nodec).append(p)
        elif name.startswith("projector."):
            (time_dec if is_dec else time_nodec).append(p)
        elif name.startswith((
            "slot_emb", "cand_mlp", "diag_", "probe_tag", "norm0", "norm1",
            "slot0_", "gain0_", "p4_", "fcbw0_", "verify_", "act1_sft_", "cand16_", "df1_", "bw1_",
        )):
            (head_dec if is_dec else head_nodec).append(p)
        else:
            lora_ps.append(p)

    lora_lr = 5.2e-5 * math.sqrt(1024.0 / float(model.d))
    groups = [
        {"name": "spec_dec", "params": spec_dec, "lr": 3.4e-4, "base_lr": 3.4e-4, "weight_decay": 0.01},
        {"name": "spec_nodec", "params": spec_nodec, "lr": 3.4e-4, "base_lr": 3.4e-4, "weight_decay": 0.0},
        {"name": "time_dec", "params": time_dec, "lr": 1.5e-4, "base_lr": 1.5e-4, "weight_decay": 0.01},
        {"name": "time_nodec", "params": time_nodec, "lr": 1.5e-4, "base_lr": 1.5e-4, "weight_decay": 0.0},
        {"name": "ext", "params": ext_ps, "lr": 2.0e-4, "base_lr": 2.0e-4, "weight_decay": 0.0},
        {"name": "head_dec", "params": head_dec, "lr": 4.5e-4, "base_lr": 4.5e-4, "weight_decay": 0.01},
        {"name": "head_nodec", "params": head_nodec, "lr": 4.5e-4, "base_lr": 4.5e-4, "weight_decay": 0.0},
        {"name": "lora_trunk", "params": lora_ps, "lr": lora_lr, "base_lr": lora_lr, "weight_decay": 0.01},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    all_ps = spec_dec + spec_nodec + time_dec + time_nodec + ext_ps + head_dec + head_nodec + lora_ps
    return opt, all_ps, lora_ps


def update_two_stage_sft_lr(opt: torch.optim.Optimizer, step: int, total_steps: int, stage1_steps: int) -> bool:
    in_stage1 = step < stage1_steps
    warm = min(60, max(2, total_steps // 20))
    fac_m = (step + 1) / warm if step < warm else 0.12 + 0.44 * (
        1.0 + math.cos(math.pi * (step - warm) / max(total_steps - warm, 1))
    )
    for pg in opt.param_groups:
        if pg["name"] == "lora_trunk":
            if in_stage1:
                pg["lr"] = 0.0
            else:
                s2 = step - stage1_steps
                s2_t = max(total_steps - stage1_steps, 1)
                s2_w = min(70, max(2, s2_t // 12))
                fac_l = (s2 + 1) / s2_w if s2 < s2_w else 0.12 + 0.44 * (
                    1.0 + math.cos(math.pi * (s2 - s2_w) / max(s2_t - s2_w, 1))
                )
                pg["lr"] = pg["base_lr"] * fac_l
        else:
            pg["lr"] = pg["base_lr"] * fac_m
    return in_stage1


def sft_joint_loss(
    model: RadioThinkUnifiedModel,
    batch: Dict[str, object],
    cur_step: int,
    device: torch.device,
) -> torch.Tensor:
    obs_iq = batch["obs_iq"].to(device)
    wf = batch["wide_feats"].to(device)
    wc = batch["wide_cands"].to(device)
    z_iq = batch["zoom_iq"].to(device)
    z_dg = batch["zoom_diag"].to(device)
    z_c16 = batch["zoom_cands16"].to(device)
    z_cf16 = batch["zoom_cand_feats16"].to(device)
    soi_slot = batch["soi_slot"].to(device)
    blk_slot = batch["blk_slot"].to(device)
    soi_fc = batch["soi_fc"].to(device)
    soi_bw = batch["soi_bw"].to(device)
    soi_p4 = batch["soi_params4"].to(device)

    think_strs, ans_json_strs = build_sft_text_targets(
        batch["rule_id"], blk_slot, wf, batch["soi_scheme"], batch["soi_family"], batch["soi_order"]
    )
    bsz = len(obs_iq)
    td = model.trunk_dtype()
    b_ix = torch.arange(bsz, device=device)

    emb0, att0, th_tgts, th_pmask = model.build_turn0_embeds(
        obs_iq, wf, batch["prompts"], teacher_think_strs=think_strs
    )
    l0 = emb0.size(1)
    ziq_pos, zdg_pos, zc16_pos, zcf16_pos = z_iq[b_ix, soi_slot], z_dg[b_ix, soi_slot], z_c16[b_ix, soi_slot], z_cf16[b_ix, soi_slot]
    emb01, att01 = model.append_zoom_embeds(emb0, att0, ziq_pos, zdg_pos, soi_slot)
    l01 = emb01.size(1)

    ans_lists = [model.tokenizer.encode(s, add_special_tokens=False) + [model.im_end_id] for s in ans_json_strs]
    max_a = max(len(a) for a in ans_lists)
    a_ids = np.full((bsz, max_a), model.pad_id, dtype=np.int64)
    a_att = np.zeros((bsz, max_a), dtype=bool)
    for i, a in enumerate(ans_lists):
        a_ids[i, : len(a)] = a
        a_att[i, : len(a)] = True
    a_ids_t = torch.as_tensor(a_ids, dtype=torch.long, device=device)
    a_att_t = torch.as_tensor(a_att, dtype=torch.bool, device=device)
    a_emb = model.embed_mixed_tokens(a_ids_t).to(td)

    full_emb = torch.cat([emb01, a_emb], dim=1)
    full_att = torch.cat([att01, a_att_t], dim=1)
    l_full = full_emb.size(1)

    wrong_slot = (soi_slot + 1) % 4
    emb_neg, att_neg = model.append_zoom_embeds(emb0, att0, z_iq[b_ix, wrong_slot], z_dg[b_ix, wrong_slot], wrong_slot)
    pad_neg = l_full - emb_neg.size(1)
    pad_vec = model.embed_mixed_tokens(torch.tensor([[model.pad_id]], dtype=torch.long, device=device)).to(td)[0, 0]
    if pad_neg > 0:
        emb_neg = torch.cat([pad_vec.view(1, 1, model.d).expand(bsz, pad_neg, model.d), emb_neg], dim=1)
        att_neg = torch.cat([torch.zeros((bsz, pad_neg), dtype=torch.bool, device=device), att_neg], dim=1)

    h_cat = model.run_causal(torch.cat([full_emb, emb_neg], dim=0), torch.cat([full_att, att_neg], dim=0))
    h_all = h_cat[:bsz]
    h1_neg = model.norm1(h_cat[bsz:, -1].float())

    h_th = h_all[:, :l0, :][th_pmask]
    loss_think = F.cross_entropy(
        torch.cat([model.qwen.lm_head(h_th).float(), F.linear(h_th.float(), model.ext_lm_head)], dim=-1),
        th_tgts,
        label_smoothing=0.01,
    )

    h0 = model.norm0(h_all[:, l0 - 1].float())
    l_slot0 = model.score_slot0(h0, wf).float()
    g_pred0 = model.gain0_head(h0).float().squeeze(-1)
    p4_0 = model.p4_med[None, :] + model.p4_0_head(h0).float() * model.scale4[None, :]
    fb0 = model.fcbw0_head(h0).float()
    df0 = 0.030 * torch.tanh(fb0[:, 0])
    bw0 = 0.042 + 0.115 * torch.sigmoid(fb0[:, 1])

    loss_slot0 = F.cross_entropy(l_slot0, soi_slot)
    gain_target = batch["oracle_corr64"].to(device).clamp(0.0, 1.0)
    loss_gain0 = F.mse_loss(g_pred0, gain_target)
    msk4 = torch.ones_like(p4_0)
    msk4[:, 2] = soi_p4[:, 4]
    loss_p4_0 = (((p4_0 - soi_p4[:, :4]).abs() * msk4 / model.scale4[None, :]).sum(-1) / msk4.sum(-1)).mean()
    c_true0 = wc.gather(1, soi_slot[:, None]).squeeze(1)
    loss_fb0 = ((c_true0 + df0 - soi_fc).abs() * 25.0 + (bw0 - soi_bw).abs() * 10.0).mean()

    h1_pos = model.norm1(h_all[:, l01 - 1].float())
    v_pos, act1_pos, c16_pos, df1_pos, p4_1, bw1, _ = model.score_verify_and_readouts(
        h1_pos, zdg_pos, zc16_pos, soi_slot, zcf16_pos
    )
    best_c16_idx = torch.argmin((zc16_pos - soi_fc[:, None]).abs(), dim=-1)
    loss_cand16 = F.cross_entropy(c16_pos.float(), best_c16_idx)

    fc_ora16 = zc16_pos.gather(1, best_c16_idx[:, None]).squeeze(1)
    fc_pred16 = zc16_pos.gather(1, c16_pos.detach().argmax(dim=-1, keepdim=True)).squeeze(1)
    err_ora = (fc_ora16 + df1_pos.float()) - soi_fc
    err_prd = (fc_pred16 + df1_pos.float()) - soi_fc
    l_fc_ora = (err_ora.abs() * 180.0 + 1.2 * (1.0 - torch.sinc(1024.0 * err_ora))).mean()
    l_fc_prd = (err_prd.abs() * 180.0 + 1.2 * (1.0 - torch.sinc(1024.0 * err_prd))).mean()
    loss_fc1 = l_fc_ora if cur_step < 150 else (0.4 * l_fc_ora + 0.6 * l_fc_prd)

    loss_p4_1 = (((p4_1.float() - soi_p4[:, :4]).abs() * msk4 / model.scale4[None, :]).sum(-1) / msk4.sum(-1)).mean()
    loss_bw1 = (bw1.float() - soi_bw).abs().mean() * 12.0

    v_neg, act1_neg, _, _, _, _, _ = model.score_verify_and_readouts(
        h1_neg, z_dg[b_ix, wrong_slot], z_c16[b_ix, wrong_slot], wrong_slot, z_cf16[b_ix, wrong_slot]
    )
    loss_ver = 0.5 * (
        F.binary_cross_entropy_with_logits(v_pos.float(), torch.ones_like(v_pos.float()))
        + F.binary_cross_entropy_with_logits(v_neg.float(), torch.zeros_like(v_neg.float()))
    )
    loss_act1_sft = (
        0.70 * F.cross_entropy(act1_pos.float(), torch.zeros(bsz, dtype=torch.long, device=device))
        + 0.30 * F.cross_entropy(act1_neg.float(), 1 + soi_slot)
    )

    h_ans = h_all[:, l01 - 1 : l01 + max_a - 1, :][a_att_t]
    y_ans = a_ids_t[a_att_t]
    loss_gen = F.cross_entropy(
        torch.cat([model.qwen.lm_head(h_ans).float(), F.linear(h_ans.float(), model.ext_lm_head)], dim=-1),
        y_ans,
        label_smoothing=0.02,
    )

    loss_lm = 1.6 * loss_think + 1.0 * loss_gen
    loss_reg = 0.8 * loss_gain0 + 0.6 * loss_p4_0 + 1.1 * loss_p4_1 + 0.8 * loss_bw1
    loss_sync = 1.6 * loss_slot0 + 0.4 * loss_fb0 + 2.0 * loss_ver + 0.6 * loss_act1_sft + 1.6 * loss_cand16 + 1.2 * loss_fc1
    return loss_lm + loss_reg + loss_sync


def compute_physical_utility(
    lock_vec: np.ndarray,
    corr1024_vec: np.ndarray,
    corr64_vec: np.ndarray,
    err4_vec: np.ndarray,
) -> np.ndarray:
    w1, w2, w3, w4 = UTILITY_WEIGHTS
    return (
        w1 * lock_vec.astype(np.float32)
        + w2 * corr1024_vec.astype(np.float32)
        + w3 * corr64_vec.astype(np.float32)
        - w4 * np.minimum(err4_vec.astype(np.float32), 2.0)
    ).astype(np.float32)


@torch.no_grad()
def build_grpo_rollout_cache(
    model: RadioThinkUnifiedModel,
    dataset: MultiSubbandSceneDataset,
    batch_size: int,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_scenes)
    scale4_np = model.scale4.detach().cpu().numpy().astype(np.float64)
    h0_l, lp0_l, pr0_l, g0_l, h1_l, zdg_l, vp_l, a1_l, u0_l, u1_l = [], [], [], [], [], [], [], [], [], []
    use_amp = (device.type == "cuda") and (model.scale_name != "compact_mt")

    for batch in loader:
        obs_iq = batch["obs_iq"].to(device)
        obs_iq_np = batch["obs_iq"].numpy()
        ref_iq_np = batch["ref_iq"].numpy()
        wf = batch["wide_feats"].to(device)
        wc_np = batch["wide_cands"].numpy()
        z_iq = batch["zoom_iq"].to(device)
        z_dg = batch["zoom_diag"].to(device)
        z_c16 = batch["zoom_cands16"].to(device)
        z_cf16 = batch["zoom_cand_feats16"].to(device)
        soi_slot_np = batch["soi_slot"].numpy()
        soi_p4_np = batch["soi_params4"].numpy().astype(np.float64)
        bsz = len(obs_iq)

        y4 = soi_p4_np[:, :4]
        msk = np.ones((bsz, 4), dtype=np.float64)
        msk[:, 2] = soi_p4_np[:, 4]

        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            ep, ap = model.build_turn0_embeds(obs_iq, wf, batch["prompts"])
            emb0, att0, h0, _, _, kv0 = model.decode_think_and_h0(ep, ap, return_kv=True)
            lp0 = F.log_softmax(model.score_slot0(h0, wf).float(), dim=-1)
            pr0 = lp0.exp()
            g0 = model.gain0_head(h0).float().squeeze(-1)

            p4_0 = (model.p4_med[None, :] + model.p4_0_head(h0).float() * model.scale4[None, :]).cpu().numpy()
            fb0 = model.fcbw0_head(h0).float()
            k0_np = pr0.argmax(dim=-1).cpu().numpy()
            fc0_np = wc_np[np.arange(bsz), k0_np] + (0.030 * torch.tanh(fb0[:, 0])).cpu().numpy()
            bw0_np = (0.042 + 0.115 * torch.sigmoid(fb0[:, 1])).cpu().numpy()
            c1024_0, c64_0 = reconstruct_and_correlate(obs_iq_np, ref_iq_np, fc0_np, bw0_np)
            err0 = (np.abs(p4_0 - y4) * msk / scale4_np[None, :]).sum(1) / msk.sum(1)
            u0 = compute_physical_utility(k0_np == soi_slot_np, c1024_0, c64_0, err0)

            h1_k = torch.empty((bsz, 4, model.d), dtype=torch.float32, device=device)
            zdg_k = torch.empty((bsz, 4, 20), dtype=torch.float32, device=device)
            vp_k = torch.empty((bsz, 4), dtype=torch.float32, device=device)
            a1_k = torch.empty((bsz, 4, 5), dtype=torch.float32, device=device)
            u1_k = np.empty((bsz, 4), dtype=np.float32)

            for kk in range(4):
                kt = torch.full((bsz,), kk, dtype=torch.long, device=device)
                _, _, hk = model.probe_with_cached_prefix(kv0, emb0, att0, z_iq[:, kk], z_dg[:, kk], kt)
                vl, al, c16r, df1t, p4_kt, bwk, zn_dg = model.score_verify_and_readouts(
                    hk, z_dg[:, kk], z_c16[:, kk], kt, z_cf16[:, kk]
                )
                q16 = c16r.float().argmax(dim=-1).cpu().numpy()
                fc1_np = z_c16[:, kk].cpu().numpy()[np.arange(bsz), q16] + df1t.float().cpu().numpy()
                p4_np = p4_kt.float().cpu().numpy()
                ck_1024, ck_64 = reconstruct_and_correlate(obs_iq_np, ref_iq_np, fc1_np, bwk.float().cpu().numpy())
                err_k = (np.abs(p4_np - y4) * msk / scale4_np[None, :]).sum(1) / msk.sum(1)
                u1_k[:, kk] = compute_physical_utility(soi_slot_np == kk, ck_1024, ck_64, err_k)
                h1_k[:, kk] = hk
                zdg_k[:, kk] = zn_dg.float()
                vp_k[:, kk] = torch.sigmoid(vl.float())
                a1_k[:, kk] = al.float()

        h0_l.append(h0.cpu())
        lp0_l.append(lp0.cpu())
        pr0_l.append(pr0.cpu())
        g0_l.append(g0.cpu())
        h1_l.append(h1_k.cpu())
        zdg_l.append(zdg_k.cpu())
        vp_l.append(vp_k.cpu())
        a1_l.append(a1_k.cpu())
        u0_l.append(torch.as_tensor(u0))
        u1_l.append(torch.as_tensor(u1_k))

    return {
        "h0": torch.cat(h0_l, dim=0),
        "lp0": torch.cat(lp0_l, dim=0),
        "pr0": torch.cat(pr0_l, dim=0),
        "g0": torch.cat(g0_l, dim=0),
        "h1": torch.cat(h1_l, dim=0),
        "zndg": torch.cat(zdg_l, dim=0),
        "vp": torch.cat(vp_l, dim=0),
        "act1_sft": torch.cat(a1_l, dim=0),
        "u0": torch.cat(u0_l, dim=0),
        "u1": torch.cat(u1_l, dim=0),
    }


@torch.no_grad()
def evaluate_grpo_cache(
    model: RadioThinkUnifiedModel,
    cache: Dict[str, torch.Tensor],
    soi_slots: np.ndarray,
    lambda_probe: float,
    device: torch.device,
) -> Tuple[float, float, float]:
    h0 = cache["h0"].to(device)
    lp0 = cache["lp0"].to(device)
    pr0 = cache["pr0"].to(device)
    g0 = cache["g0"].to(device)
    h1 = cache["h1"].to(device)
    vp = cache["vp"].to(device)
    sft1 = cache["act1_sft"].to(device)
    zd = cache["zndg"].to(device)
    u0 = cache["u0"].to(device)
    u1 = cache["u1"].to(device)
    nv = len(h0)
    rv = torch.arange(nv, device=device)

    a0 = model.grpo_mlp0(h0, lp0, g0).argmax(dim=-1)
    p1 = a0 < 4
    k1 = a0.clamp(max=3)
    vis1 = F.one_hot(k1, 4).float()
    vps1 = torch.where(vis1 > 0.5, vp, torch.full_like(vp, 0.5))
    f1 = make_grpo_step_feat(h1[rv, k1], pr0, vp[rv, k1], vps1, zd[rv, k1], k1, vis1)
    m1 = torch.cat([torch.zeros((nv, 1), dtype=torch.bool, device=device), vis1 > 0.5], dim=-1)
    a1 = model.grpo_mlp1(f1, sft1[rv, k1]).masked_fill(m1, -1e9).argmax(dim=-1)
    piv1 = p1 & (a1 >= 1)
    k2 = torch.where(piv1, (a1 - 1).clamp(0, 3), k1)

    vis2 = torch.clamp(vis1 + F.one_hot(k2, 4).float(), 0.0, 1.0)
    vps2 = torch.where(vis2 > 0.5, vp, torch.full_like(vp, 0.5))
    f2 = make_grpo_step_feat(h1[rv, k2], pr0, vp[rv, k2], vps2, zd[rv, k2], k2, vis2)
    m2 = torch.cat([torch.zeros((nv, 1), dtype=torch.bool, device=device), vis2 > 0.5], dim=-1)
    a2 = model.grpo_mlp1(f2, sft1[rv, k2]).masked_fill(m2, -1e9).argmax(dim=-1)
    piv2 = piv1 & (a2 >= 1)
    kf = torch.where(piv2, (a2 - 1).clamp(0, 3), k2)

    uf = torch.where(p1, u1.gather(1, kf[:, None]).squeeze(1), u0)
    cf = p1.float() + piv1.float() + piv2.float()
    net_ret = float((uf - lambda_probe * cf).mean().item())
    lock_pct = float((kf.cpu().numpy() == soi_slots).mean() * 100.0)
    return net_ret, lock_pct, float(cf.mean().item())


def grpo_policy_step(
    model: RadioThinkUnifiedModel,
    optimizer: torch.optim.Optimizer,
    h0_b: torch.Tensor,
    lp0_b: torch.Tensor,
    pr0_b: torch.Tensor,
    g0_b: torch.Tensor,
    h1_b: torch.Tensor,
    zd_b: torch.Tensor,
    vp_b: torch.Tensor,
    sft1_b: torch.Tensor,
    u0_b: torch.Tensor,
    u1_b: torch.Tensor,
    group_size: int = 16,
    lambda_probe: float = 0.068,
    tau_roll: float = 1.15,
    beta_kl: float = 0.015,
    eta_ent: float = 0.010,
) -> float:
    bsz = len(h0_b)
    dev = h0_b.device
    lref_b = torch.cat([pr0_b * 0.92, torch.full((bsz, 1), 0.08, device=dev)], dim=-1).clamp_min(1e-5).log()

    logits0 = model.grpo_mlp0(h0_b, lp0_b, g0_b)
    logp0 = F.log_softmax(logits0, dim=-1)
    probs0 = logp0.exp()
    samp_p0 = F.softmax(logits0.detach() / tau_roll, dim=-1)
    a0 = torch.multinomial(samp_p0, num_samples=group_size, replacement=True)
    lp_a0 = logp0.gather(1, a0)
    did_p1 = a0 < 4
    k1 = a0.clamp(max=3)

    b_idx = torch.arange(bsz, device=dev)[:, None].expand(-1, group_size)
    vis1 = F.one_hot(k1, num_classes=4).float()
    vp_bg4 = vp_b[:, None, :].expand(-1, group_size, -1)
    vps1 = torch.where(vis1 > 0.5, vp_bg4, torch.full_like(vp_bg4, 0.5))
    pr0_bg = pr0_b[:, None, :].expand(-1, group_size, -1)

    feat1 = make_grpo_step_feat(
        h1_b[b_idx, k1].reshape(-1, model.d),
        pr0_bg.reshape(-1, 4),
        vp_b[b_idx, k1].reshape(-1),
        vps1.reshape(-1, 4),
        zd_b[b_idx, k1].reshape(-1, 20),
        k1.reshape(-1),
        vis1.reshape(-1, 4),
    )
    mask1 = torch.cat([torch.zeros((bsz, group_size, 1), dtype=torch.bool, device=dev), vis1 > 0.5], dim=-1)
    logits1 = model.grpo_mlp1(feat1, sft1_b[b_idx, k1].reshape(-1, 5)).view(bsz, group_size, 5).masked_fill(mask1, -1e9)
    logp1 = F.log_softmax(logits1, dim=-1)
    probs1 = logp1.exp()
    samp_p1 = F.softmax((logits1.detach() / tau_roll).masked_fill(mask1, -1e9), dim=-1)
    a1 = torch.multinomial(samp_p1.view(bsz * group_size, 5), num_samples=1).view(bsz, group_size)
    lp_a1 = logp1.gather(2, a1.unsqueeze(-1)).squeeze(-1)

    did_piv1 = did_p1 & (a1 >= 1)
    k2 = torch.where(did_piv1, (a1 - 1).clamp(0, 3), k1)

    vis2 = torch.clamp(vis1 + F.one_hot(k2, num_classes=4).float(), 0.0, 1.0)
    vps2 = torch.where(vis2 > 0.5, vp_bg4, torch.full_like(vp_bg4, 0.5))
    feat2 = make_grpo_step_feat(
        h1_b[b_idx, k2].reshape(-1, model.d),
        pr0_bg.reshape(-1, 4),
        vp_b[b_idx, k2].reshape(-1),
        vps2.reshape(-1, 4),
        zd_b[b_idx, k2].reshape(-1, 20),
        k2.reshape(-1),
        vis2.reshape(-1, 4),
    )
    mask2 = torch.cat([torch.zeros((bsz, group_size, 1), dtype=torch.bool, device=dev), vis2 > 0.5], dim=-1)
    logits2 = model.grpo_mlp1(feat2, sft1_b[b_idx, k2].reshape(-1, 5)).view(bsz, group_size, 5).masked_fill(mask2, -1e9)
    logp2 = F.log_softmax(logits2, dim=-1)
    probs2 = logp2.exp()
    samp_p2 = F.softmax((logits2.detach() / tau_roll).masked_fill(mask2, -1e9), dim=-1)
    a2 = torch.multinomial(samp_p2.view(bsz * group_size, 5), num_samples=1).view(bsz, group_size)
    lp_a2 = logp2.gather(2, a2.unsqueeze(-1)).squeeze(-1)

    did_piv2 = did_piv1 & (a2 >= 1)
    k_final = torch.where(did_piv2, (a2 - 1).clamp(0, 3), k2)

    traj_logp = lp_a0 + torch.where(did_p1, lp_a1, torch.zeros_like(lp_a1)) + torch.where(did_piv1, lp_a2, torch.zeros_like(lp_a2))
    u_traj = torch.where(did_p1, u1_b.gather(1, k_final), u0_b[:, None].expand(-1, group_size))
    cost_traj = did_p1.float() + did_piv1.float() + did_piv2.float()
    rew = u_traj - lambda_probe * cost_traj

    adv = (rew - rew.mean(dim=1, keepdim=True)) / (rew.std(dim=1, keepdim=True, unbiased=False) + 1e-4)
    kl0 = (probs0 * (logp0 - lref_b)).sum(dim=-1).mean()
    ent12 = -0.5 * ((probs1 * logp1.clamp_min(-20.0)).sum(-1).mean() + (probs2 * logp2.clamp_min(-20.0)).sum(-1).mean())
    loss_g = -(adv.detach() * traj_logp).mean() + beta_kl * kl0 - eta_ent * ent12

    optimizer.zero_grad(set_to_none=True)
    loss_g.backward()
    torch.nn.utils.clip_grad_norm_(
        list(model.grpo_mlp0.mlp0.parameters()) + list(model.grpo_mlp1.mlp1.parameters()), 1.0
    )
    optimizer.step()
    return float(rew.mean().item())


def resolve_cand16_path(scene_npz: Path) -> Path:
    stem = scene_npz.name[:-4] if scene_npz.name.endswith(".npz") else scene_npz.stem
    return scene_npz.with_name(f"{stem}_cand16_blind.npz")


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage SFT and prefix-cached trajectory GRPO trainer.")
    parser.add_argument("--stage", choices=["sft", "grpo"], default="grpo")
    parser.add_argument("--model", choices=["compact_mt", "0.6b", "1.7b", "4b"], default="4b")
    parser.add_argument("--train-npz", type=Path, required=True)
    parser.add_argument("--val-npz", type=Path, default=ROOT / "data/validation/dev_scenes_1000.npz")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--base-model-dir", type=Path, default=None)
    parser.add_argument("--save-ckpt", type=Path, required=True)
    parser.add_argument("--sft-steps", type=int, default=1600)
    parser.add_argument("--sft-stage1-steps", type=int, default=400)
    parser.add_argument("--sft-batch-size", type=int, default=64)
    parser.add_argument("--grpo-steps", type=int, default=900)
    parser.add_argument("--grpo-batch-size", type=int, default=256)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--lambda-probe", type=float, default=0.068)
    parser.add_argument("--lr-grpo", type=float, default=3.0e-4)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)

    train_ds = MultiSubbandSceneDataset(args.train_npz, resolve_cand16_path(args.train_npz))
    val_ds = MultiSubbandSceneDataset(args.val_npz, resolve_cand16_path(args.val_npz)) if args.val_npz.is_file() else None
    enc_pt = args.weights_dir / "encoder/radiomind_12l_encoder.pt"
    model = RadioThinkUnifiedModel(
        scale_name=args.model,
        encoder_pt=enc_pt,
        tokenizer_dir=ROOT / "radiothink/tokenizer",
        stats_npz=ROOT / "radiothink/config/feature_normalization_stats.npz",
        device=dev,
        compact_config_json=ROOT / "radiothink/config/qwen3_compact_config.json",
        base_model_dir=args.base_model_dir,
    )
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        model.load_unified_checkpoint(args.init_ckpt, dev)

    if args.stage == "sft":
        opt, trainable_all, lora_ps = build_sft_optimizer(model)
        use_amp = (dev.type == "cuda") and (model.scale_name != "compact_mt")
        scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)
        loader = DataLoader(train_ds, batch_size=args.sft_batch_size, shuffle=True, collate_fn=collate_scenes)
        it = iter(loader)
        stage1 = min(args.sft_stage1_steps, args.sft_steps // 4)
        for step in range(args.sft_steps):
            in_s1 = update_two_stage_sft_lr(opt, step, args.sft_steps, stage1)
            model.train()
            model.encoder.eval()
            if use_amp:
                model.qwen.eval()
            for p in lora_ps:
                p.requires_grad_(not in_s1)
            active_ps = [p for p in trainable_all if p.requires_grad]
            try:
                batch = next(it)
            except StopIteration:
                it = iter(loader)
                batch = next(it)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = sft_joint_loss(model, batch, step, dev)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(active_ps, 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(active_ps, 1.0)
                opt.step()
            if (step + 1) % 50 == 0 or (step + 1) == args.sft_steps:
                phase = "stage1-warmup" if in_s1 else "stage2-lora"
                print(f"[SFT {step + 1:4d}/{args.sft_steps} ({phase})] loss={float(loss.item()):.4f}")
        for p in lora_ps:
            p.requires_grad_(True)
    else:
        tr_cache = build_grpo_rollout_cache(model, train_ds, batch_size=32, device=dev)
        dv_cache = build_grpo_rollout_cache(model, val_ds, batch_size=32, device=dev) if val_ds is not None else None
        model.requires_grad_(False)
        grpo_ps = list(model.grpo_mlp0.mlp0.parameters()) + list(model.grpo_mlp1.mlp1.parameters())
        for p in grpo_ps:
            p.requires_grad_(True)
        with torch.no_grad():
            nn.init.normal_(model.grpo_mlp0.mlp0[-1].weight, std=0.005)
            nn.init.zeros_(model.grpo_mlp0.mlp0[-1].bias)
            nn.init.normal_(model.grpo_mlp1.mlp1[-1].weight, std=0.005)
            nn.init.zeros_(model.grpo_mlp1.mlp1[-1].bias)
        opt = torch.optim.AdamW(grpo_ps, lr=args.lr_grpo, weight_decay=1e-3)
        n_total = len(train_ds)
        rng = np.random.default_rng(args.seed)
        best_ret = -1e9
        best_sd = None
        for step in range(1, args.grpo_steps + 1):
            ix = torch.as_tensor(rng.integers(0, n_total, size=min(args.grpo_batch_size, n_total)), dtype=torch.long)
            mean_ret = grpo_policy_step(
                model, opt,
                tr_cache["h0"][ix].to(dev),
                tr_cache["lp0"][ix].to(dev),
                tr_cache["pr0"][ix].to(dev),
                tr_cache["g0"][ix].to(dev),
                tr_cache["h1"][ix].to(dev),
                tr_cache["zndg"][ix].to(dev),
                tr_cache["vp"][ix].to(dev),
                tr_cache["act1_sft"][ix].to(dev),
                tr_cache["u0"][ix].to(dev),
                tr_cache["u1"][ix].to(dev),
                group_size=args.group_size,
                lambda_probe=args.lambda_probe,
            )
            if dv_cache is not None and (step % 150 == 0 or step == args.grpo_steps):
                dv_ret, dv_lk, dv_pr = evaluate_grpo_cache(model, dv_cache, val_ds.soi_slot, args.lambda_probe, dev)
                print(f"[GRPO {step:4d}/{args.grpo_steps}] train_R={mean_ret:.4f} dev_R={dv_ret:.4f} dev_lock={dv_lk:.2f}% probes={dv_pr:.3f}")
                if dv_ret > best_ret:
                    best_ret = dv_ret
                    best_sd = (
                        {k: v.detach().cpu().clone() for k, v in model.grpo_mlp0.mlp0.state_dict().items()},
                        {k: v.detach().cpu().clone() for k, v in model.grpo_mlp1.mlp1.state_dict().items()},
                    )
            elif step % 50 == 0 or step == args.grpo_steps:
                print(f"[GRPO {step:4d}/{args.grpo_steps}] mean_return={mean_ret:.4f}")
        if best_sd is not None:
            model.grpo_mlp0.mlp0.load_state_dict(best_sd[0])
            model.grpo_mlp1.mlp1.load_state_dict(best_sd[1])

    args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.export_checkpoint_dict(), str(args.save_ckpt))
    print(f"Saved checkpoint to {args.save_ckpt}")


if __name__ == "__main__":
    main()
