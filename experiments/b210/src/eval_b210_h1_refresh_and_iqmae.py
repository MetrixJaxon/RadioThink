"""Refresh Zero-Shot USRP B210 H1 & H3 Evaluations on Standardized Capture +
Train/Evaluate Frozen `Vanilla IQ-MAE` (Global-Pooled, c=0, MUSE-FM Paradigm) and
`RadioMind` Encoder Ablations (Pooled vs. Unpooled, w/o Clock c vs. Full c)
across BOTH the 7-Corpus Archival Suite and Zero-Shot USRP B210 Hardware Testbed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ORIG_VP_DIR = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z/val_panels")
FOVEA_V2_ROOT = Path("./workspace_data/RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z")
FULL_V1_ROOT = Path("./workspace_data/RadioThink_Full_v1/full_20261212T044000Z")
EXT_SRC_DIR = Path("./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/src")
VERIFY_SRC_DIR = Path("./workspace_data/RadioThink_DSP_Verify_v1/verify_20261211T171000Z/src")

for _p in reversed((str(Path(__file__).resolve().parent), str(EXT_SRC_DIR), str(FOVEA_V2_ROOT / "src"), str(FULL_V1_ROOT / "src"), str(VERIFY_SRC_DIR))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b210_eval_metrics import (
    ADJUDICATION_STATES,
    BAYES_THRESHOLD,
    FAMILY_NAMES,
    ORDER_BINS,
    SCHEME_NAMES,
    apply_group_derotation_filter,
    atomic_json,
    bootstrap_mean_ci,
    evaluate_b210_h1_h3,
    evaluate_b210_h4,
    measure_quasi_demod_per_sample,
    r2_and_mae,
)
from eval_b210_zero_shot_server import load_b210_panels, score_h2a_h2b_common


def merge_h1_h3_into_existing(out_dir: Path, tag: str, h1_m: Dict, h1_curves: Dict, extra_fields: Dict = None) -> None:
    sum_p = out_dir / f"B210_{tag}_summary.json"
    cur_p = out_dir / f"B210_{tag}_curves.json"
    base_s = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {"model": tag}
    for k in list(base_s.keys()):
        if k.startswith("H1_") or k.startswith("H3_"):
            del base_s[k]
    base_s.update(h1_m)
    if extra_fields:
        base_s.update(extra_fields)
    atomic_json(sum_p, base_s)

    base_c = json.loads(cur_p.read_text(encoding="utf-8")) if cur_p.is_file() else {}
    base_c.update(h1_curves)
    atomic_json(cur_p, base_c)


# ==============================================================================
# Probe Heads over Frozen SSL Representations (Pooled [B, 512] vs. Unpooled [B, 128, 512])
# ==============================================================================
class FrozenSSLProbeHead(nn.Module):
    def __init__(self, out_dims: Tuple[int, ...], unpooled: bool, use_cond: bool):
        super().__init__()
        self.unpooled = bool(unpooled)
        self.use_cond = bool(use_cond)
        if self.unpooled:
            # Lightweight temporal conv + mean/std preserving patch locality without collapsing transients/subbands
            self.tconv = nn.Sequential(
                nn.Conv1d(512, 256, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv1d(256, 256, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
            )
            in_d = 256 * 2 + (4 if self.use_cond else 0)
        else:
            in_d = 512 + (4 if self.use_cond else 0)
        self.trunk = nn.Sequential(nn.LayerNorm(in_d), nn.Linear(in_d, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU())
        self.heads = nn.ModuleList([nn.Linear(256, d) for d in out_dims])

    def forward(self, h_seq_or_pool: torch.Tensor, cond4: torch.Tensor):
        if self.unpooled:
            z = self.tconv(h_seq_or_pool.transpose(1, 2))  # [B, 256, 32]
            zm = z.mean(dim=-1)
            zs = (z.var(dim=-1, unbiased=False) + 1e-6).sqrt()
            feat = torch.cat([zm, zs], dim=-1)
        else:
            feat = h_seq_or_pool
        if self.use_cond:
            feat = torch.cat([feat, cond4], dim=-1)
        u = self.trunk(feat)
        outs = [hd(u) for hd in self.heads]
        return outs[0] if len(outs) == 1 else tuple(outs)


@torch.inference_mode()
def extract_ssl_features(
    encoder_kind: str,
    net: nn.Module,
    iq_np: np.ndarray,
    fs_hz: np.ndarray,
    fs_known: np.ndarray,
    clen: np.ndarray,
    rms: np.ndarray,
    dev: torch.device,
    unpooled: bool,
    zero_clock: bool = False,
    bs: int = 256,
) -> np.ndarray:
    from train_eval_rf_dnn_sota import znorm_iq

    iq_z = znorm_iq(iq_np)
    feats = []
    for i in range(0, len(iq_z), bs):
        j = min(len(iq_z), i + bs)
        bx = torch.from_numpy(iq_z[i:j]).to(dev, dtype=torch.float32)
        if encoder_kind == "vanilla_p0":
            # HistoricalNativeP0Encoder expects unit-std/scaled IQ with already_scaled=True
            h12 = net.forward_iq_b2l(bx, already_scaled=True).float()  # [B, 128, 512]
        else:
            if zero_clock:
                f_t = torch.zeros(j - i, device=dev, dtype=torch.float32)
                k_t = torch.zeros(j - i, device=dev, dtype=torch.bool)
                l_t = torch.full((j - i,), 1024.0, device=dev, dtype=torch.float32)
                r_t = torch.zeros(j - i, device=dev, dtype=torch.float32)
            else:
                f_t = torch.from_numpy(np.asarray(fs_hz[i:j], dtype=np.float32)).to(dev)
                k_t = torch.from_numpy(np.asarray(fs_known[i:j]) > 0.5).to(dev)
                l_t = torch.from_numpy(np.asarray(clen[i:j], dtype=np.float32)).to(dev)
                r_t = torch.log10(torch.clamp(torch.from_numpy(np.asarray(rms[i:j], dtype=np.float32)).to(dev), min=1e-5))
            out = net.encode_full(bx, f_t, k_t, return_layers=(12,), burst_len=l_t, log10_rms_override=r_t)
            h12 = out["layers"][12].float()
        if unpooled:
            feats.append(h12.cpu().to(torch.float16).numpy())
        else:
            feats.append(h12.mean(dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def run_group_dsp_dnns_and_iqmae(b210_dir: Path, out_dir: Path) -> None:
    from ext_common import (
        binary_roc_auc_and_eer,
        evaluate_task1_arrays,
        macro_f1_score,
        measure_quasi_demod_recovery,
        safe_acc,
    )
    from fovea_v2_config import FROZEN_FULL_ENCODER_PT, SignalEncoderUnified
    from train_eval_rf_dnn_sota import ClsHead, RegHead, Task1HierHead, norm_cond_4d, seed_all, znorm_iq
    from verify_config import HistoricalNativeP0Encoder, P0_42_PT_NODE09, P0_42_SCALE

    dev = torch.device("cuda:0")
    d1, p34, d5 = load_b210_panels(b210_dir / "val_panels")
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)

    # 1. Refresh ResNet18_1D, MCLDNN, PET_CGDNN on Standardized B210 H1 & H3
    b_iq1 = znorm_iq(d1["iq"])
    b_c1 = norm_cond_4d(d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"])
    ckpt_dir = b210_dir / "dnn_checkpoints"

    for arch in ("ResNet18_1D", "MCLDNN", "PET_CGDNN"):
        print(f"[B210 H1 Refresh] Evaluating {arch}...", flush=True)
        m1 = Task1HierHead(arch, len(ORDER_BINS)).to(dev)
        sd = torch.load(ckpt_dir / f"{arch}_locked_corpus.pt", map_location="cpu", weights_only=True)
        m1.load_state_dict(sd["m1"])
        m1.eval()

        def _inf_dnn(iq_a, c_a):
            ps, pf, po, pmx = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(iq_a), 256):
                    os_l, of_l, oo_l = m1(torch.from_numpy(iq_a[i:i+256]).to(dev), torch.from_numpy(c_a[i:i+256]).to(dev))
                    ps.append(os_l.argmax(1).cpu().numpy())
                    pf.append(of_l.argmax(1).cpu().numpy())
                    po.append(oo_l.argmax(1).cpu().numpy())
                    pmx.append(F.softmax(oo_l, dim=-1).max(1).values.cpu().numpy())
            return np.concatenate(ps), np.concatenate(pf), np.concatenate(po), np.concatenate(pmx)

        pr_sch, pr_fam, pr_ord, po_max = _inf_dnn(b_iq1, b_c1)
        pr_defer = po_max < BAYES_THRESHOLD
        _, pr_fam_mm, _, _ = _inf_dnn(np.roll(b_iq1, 137, axis=0), b_c1)
        h1_m, h1_curves = evaluate_b210_h1_h3(
            pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
            d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
            d1["gain_tier"], d1["is_pa_compression"], order_conf=po_max,
        )
        merge_h1_h3_into_existing(out_dir, arch, h1_m, h1_curves)
        print(f"  -> {arch}: B210 H1 Fam={h1_m['H1_linear_snr4_family_acc_pct']}%, SC_Fam={h1_m['H1_linear_snr4_sc_family_acc_pct']}%, PA85_Sel={h1_m['H1_pa_comp85_selective_acc_pct']}%", flush=True)

    # 2. Evaluate External SSL Baseline `Vanilla_IQ_MAE` (Global-Pooled, c=0) +
    #    `RadioMind` Encoder Ablations (Pooled vs. Unpooled, NoClock vs. Full) on Archival + B210!
    print("[SSL Encoder Suite] Loading P0_42 (Vanilla IQ-MAE, c=0) and Full_Encoder (RadioMind, c=4)...", flush=True)
    net_p0 = HistoricalNativeP0Encoder(scale=P0_42_SCALE)
    net_p0.load_state_dict(torch.load(str(P0_42_PT_NODE09), map_location="cpu", weights_only=True), strict=True)
    net_p0.requires_grad_(False).eval().to(dev)

    net_rm = SignalEncoderUnified(cond_dim=4)
    net_rm.load_state_dict(torch.load(str(FROZEN_FULL_ENCODER_PT), map_location="cpu", weights_only=True), strict=True)
    net_rm.requires_grad_(False).eval().to(dev)

    # Also read existing RFF metrics of P0_42 vs Full_Encoder from VERIFY_PREV_DIR & FULL_V1_ROOT!
    p0_prev = json.loads((Path("./workspace_data/RadioThink_DSP_Verify_v1/verify_20261211T171000Z/eval_5tasks/P0_42/five_tasks_summary.json")).read_text(encoding="utf-8"))
    rm_prev = json.loads((FULL_V1_ROOT / "eval_5tasks/Full_Encoder/five_tasks_summary.json").read_text(encoding="utf-8"))

    # Load ORIG corpus splits
    od1 = dict(np.load(ORIG_VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False))
    op34 = dict(np.load(ORIG_VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False))
    od5 = dict(np.load(ORIG_VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False))

    fit1 = np.flatnonzero((od1["role"] == 0) & (od1["held_out_order"] == 0))
    ev1 = np.flatnonzero(od1["role"] == 1)
    ord1_fit = np.array([ord_map.get(int(v), 0) for v in od1["order_val"][fit1]], dtype=np.int64)
    ord1_ev = np.array([ord_map.get(int(v), 0) for v in od1["order_val"][ev1]], dtype=np.int64)
    c1_fit = norm_cond_4d(od1["fs_eff_hz"][fit1], od1["fs_known"][fit1], od1["clean_len"][fit1], od1["pre_rms"][fit1])
    c1_ev = norm_cond_4d(od1["fs_eff_hz"][ev1], od1["fs_known"][ev1], od1["clean_len"][ev1], od1["pre_rms"][ev1])

    nc_tr, nc_ev = len(op34["cspb_fit_iq"]), len(op34["cspb_eval_iq"])
    c_c_tr = norm_cond_4d(np.zeros(nc_tr), np.zeros(nc_tr), np.full(nc_tr, 32768.0), op34["cspb_fit_rms"])
    c_c_ev = norm_cond_4d(np.zeros(nc_ev), np.zeros(nc_ev), np.full(nc_ev, 32768.0), op34["cspb_eval_rms"])
    y_c_tr = np.stack([op34["cspb_fit_sym_rate"], op34["cspb_fit_cfo"], op34["cspb_fit_rolloff"], op34["cspb_fit_snr_db"]], axis=1).astype(np.float32)
    rv_tr = op34["cspb_fit_rolloff_valid"].astype(np.float32)
    ym_c, ys_c = y_c_tr.mean(0, keepdims=True), np.maximum(y_c_tr.std(0, keepdims=True), 1e-6)
    yc_n = ((y_c_tr - ym_c) / ys_c).astype(np.float32)

    c_b_tr = norm_cond_4d(op34["bridge_fit_fs_hz"], op34["bridge_fit_fs_known"], op34["bridge_fit_len"], op34["bridge_fit_rms"])
    c_b_ev = norm_cond_4d(op34["bridge_eval_fs_hz"], op34["bridge_eval_fs_known"], op34["bridge_eval_len"], op34["bridge_eval_rms"])
    y_b_tr = np.stack([op34["bridge_fit_fc_norm"], op34["bridge_fit_bw_norm"]], axis=1).astype(np.float32)
    ym_b, ys_b = y_b_tr.mean(0, keepdims=True), np.maximum(y_b_tr.std(0, keepdims=True), 1e-6)
    yb_n = ((y_b_tr - ym_b) / ys_b).astype(np.float32)

    r0_5 = np.flatnonzero(od5["role"] == 0)
    ev5 = np.flatnonzero(od5["role"] == 1)
    c5_tr = norm_cond_4d(od5["fs_eff_hz"][r0_5], od5["fs_known"][r0_5], od5["clean_len"][r0_5], od5["pre_rms"][r0_5])
    c5_ev = norm_cond_4d(od5["fs_eff_hz"][ev5], od5["fs_known"][ev5], od5["clean_len"][ev5], od5["pre_rms"][ev5])

    b_c_c = norm_cond_4d(np.zeros(len(p34["cspb_eval_iq"])), np.zeros(len(p34["cspb_eval_iq"])), np.full(len(p34["cspb_eval_iq"]), 32768.0), p34["cspb_eval_rms"])
    b_c_b = norm_cond_4d(p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"])
    b_c5 = norm_cond_4d(d5["fs_eff_hz"], d5["fs_known"], d5["clean_len"], d5["pre_rms"])

    ssl_configs = [
        # (tag, encoder_kind, net, unpooled, use_cond_in_probe, zero_clock_in_encoder, eval_on_b210)
        ("Vanilla_IQ_MAE", "vanilla_p0", net_p0, False, False, True, True),
        ("RadioMind_Pooled_NoClock", "radiomind", net_rm, False, False, True, False),
        ("RadioMind_Unpooled_NoClock", "radiomind", net_rm, True, False, True, False),
        ("RadioMind_Pooled_WithClock", "radiomind", net_rm, False, True, False, False),
        ("RadioMind_Full_Probes", "radiomind", net_rm, True, True, False, True),
    ]

    if (out_dir / "SSL_Encoder_Ablations.json").is_file() and (out_dir / "B210_Vanilla_IQ_MAE_summary.json").is_file():
        print("[SSL Encoder Suite] Archival SSL ablations already cached; refreshing B210 H1/H3 for Vanilla_IQ_MAE & RadioMind_Full_Probes...", flush=True)
        for s_tag, ekind, net_obj, unp, use_c, z_clk, do_b210 in ssl_configs:
            if not do_b210:
                continue
            seed_all(20261215)
            f1_tr = extract_ssl_features(ekind, net_obj, od1["iq"][fit1], od1["fs_eff_hz"][fit1], od1["fs_known"][fit1], od1["clean_len"][fit1], od1["pre_rms"][fit1], dev, unp, z_clk)
            p1 = FrozenSSLProbeHead((4, 10, len(ORDER_BINS)), unp, use_c).to(dev)
            opt = torch.optim.AdamW(p1.parameters(), lr=1.5e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
            dl1 = DataLoader(TensorDataset(torch.from_numpy(f1_tr), torch.from_numpy(c1_fit), torch.from_numpy(od1["scheme_id"][fit1]), torch.from_numpy(od1["family_id"][fit1]), torch.from_numpy(ord1_fit)), batch_size=256, shuffle=True)
            p1.train()
            for _ in range(22):
                for bf, bc, bs_y, bf_y, bo_y in dl1:
                    os_l, of_l, oo_l = p1(bf.to(dev, dtype=torch.float32), bc.to(dev))
                    loss = F.cross_entropy(os_l, bs_y.to(dev)) + F.cross_entropy(of_l, bf_y.to(dev)) + F.cross_entropy(oo_l, bo_y.to(dev))
                    opt.zero_grad(); loss.backward(); opt.step()
                sch.step()
            p1.eval()
            bf1 = extract_ssl_features(ekind, net_obj, d1["iq"], d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"], dev, unp, z_clk)
            ps, pf, po, pmx = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(bf1), 256):
                    os_l, of_l, oo_l = p1(torch.from_numpy(bf1[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(b_c1[i:i+256]).to(dev))
                    ps.append(os_l.argmax(1).cpu().numpy())
                    pf.append(of_l.argmax(1).cpu().numpy())
                    po.append(oo_l.argmax(1).cpu().numpy())
                    pmx.append(F.softmax(oo_l, dim=-1).max(1).values.cpu().numpy())
            bps, bpf, bpo, bpmx = np.concatenate(ps), np.concatenate(pf), np.concatenate(po), np.concatenate(pmx)
            pf_mm_l = []
            bf1_mm = np.roll(bf1, 137, axis=0)
            with torch.no_grad():
                for i in range(0, len(bf1_mm), 256):
                    _, of_l, _ = p1(torch.from_numpy(bf1_mm[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(b_c1[i:i+256]).to(dev))
                    pf_mm_l.append(of_l.argmax(1).cpu().numpy())
            bpf_mm = np.concatenate(pf_mm_l)
            bpdef = bpmx < BAYES_THRESHOLD
            bh1_m, bh1_c = evaluate_b210_h1_h3(
                bps, bpf, bpo, bpdef, bpf_mm,
                d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
                d1["gain_tier"], d1["is_pa_compression"], order_conf=bpmx,
            )
            merge_h1_h3_into_existing(out_dir, s_tag, bh1_m, bh1_c)
            print(f"  -> B210 {s_tag}: H1_Fam={bh1_m['H1_linear_snr4_family_acc_pct']}%, PA85_Sel={bh1_m['H1_pa_comp85_selective_acc_pct']}%", flush=True)
        return

    ssl_ablation_rows = []
    for s_tag, ekind, net_obj, unp, use_c, z_clk, do_b210 in ssl_configs:
        print(f"[SSL Encoder Suite] Probing {s_tag} (unpooled={unp}, use_cond={use_c}, zero_clock={z_clk})...", flush=True)
        t_s0 = time.perf_counter()
        seed_all(20261215)

        f1_tr = extract_ssl_features(ekind, net_obj, od1["iq"][fit1], od1["fs_eff_hz"][fit1], od1["fs_known"][fit1], od1["clean_len"][fit1], od1["pre_rms"][fit1], dev, unp, z_clk)
        f1_ev = extract_ssl_features(ekind, net_obj, od1["iq"][ev1], od1["fs_eff_hz"][ev1], od1["fs_known"][ev1], od1["clean_len"][ev1], od1["pre_rms"][ev1], dev, unp, z_clk)

        fc_tr = extract_ssl_features(ekind, net_obj, op34["cspb_fit_iq"], np.zeros(nc_tr), np.zeros(nc_tr), np.full(nc_tr, 32768.0), op34["cspb_fit_rms"], dev, unp, z_clk)
        fc_ev = extract_ssl_features(ekind, net_obj, op34["cspb_eval_iq"], np.zeros(nc_ev), np.zeros(nc_ev), np.full(nc_ev, 32768.0), op34["cspb_eval_rms"], dev, unp, z_clk)

        fb_tr = extract_ssl_features(ekind, net_obj, op34["bridge_fit_cor_iq"], op34["bridge_fit_fs_hz"], op34["bridge_fit_fs_known"], op34["bridge_fit_len"], op34["bridge_fit_rms"], dev, unp, z_clk)
        fb_ev = extract_ssl_features(ekind, net_obj, op34["bridge_eval_cor_iq"], op34["bridge_eval_fs_hz"], op34["bridge_eval_fs_known"], op34["bridge_eval_len"], op34["bridge_eval_rms"], dev, unp, z_clk)

        f5_tr = extract_ssl_features(ekind, net_obj, od5["iq"][r0_5], od5["fs_eff_hz"][r0_5], od5["fs_known"][r0_5], od5["clean_len"][r0_5], od5["pre_rms"][r0_5], dev, unp, z_clk)
        f5_ev = extract_ssl_features(ekind, net_obj, od5["iq"][ev5], od5["fs_eff_hz"][ev5], od5["fs_known"][ev5], od5["clean_len"][ev5], od5["pre_rms"][ev5], dev, unp, z_clk)

        # Train lightweight probe heads strictly on role==0
        p1 = FrozenSSLProbeHead((4, 10, len(ORDER_BINS)), unp, use_c).to(dev)
        opt = torch.optim.AdamW(p1.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=22)
        dl1 = DataLoader(TensorDataset(torch.from_numpy(f1_tr), torch.from_numpy(c1_fit), torch.from_numpy(od1["scheme_id"][fit1]), torch.from_numpy(od1["family_id"][fit1]), torch.from_numpy(ord1_fit)), batch_size=256, shuffle=True)
        p1.train()
        for _ in range(22):
            for bf, bc, bs_y, bf_y, bo_y in dl1:
                os_l, of_l, oo_l = p1(bf.to(dev, dtype=torch.float32), bc.to(dev))
                loss = F.cross_entropy(os_l, bs_y.to(dev)) + F.cross_entropy(of_l, bf_y.to(dev)) + F.cross_entropy(oo_l, bo_y.to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        p1.eval()

        p3a = FrozenSSLProbeHead((4,), unp, use_c).to(dev)
        opt = torch.optim.AdamW(p3a.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)
        dl3a = DataLoader(TensorDataset(torch.from_numpy(fc_tr), torch.from_numpy(c_c_tr), torch.from_numpy(yc_n), torch.from_numpy(rv_tr)), batch_size=128, shuffle=True)
        p3a.train()
        for _ in range(28):
            for bf, bc, by, brv in dl3a:
                pr = p3a(bf.to(dev, dtype=torch.float32), bc.to(dev))
                w = torch.ones_like(by).to(dev); w[:, 2] = brv.to(dev)
                loss = (F.smooth_l1_loss(pr, by.to(dev), reduction="none") * w).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        p3a.eval()

        p3b = FrozenSSLProbeHead((2,), unp, use_c).to(dev)
        opt = torch.optim.AdamW(p3b.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28)
        dl3b = DataLoader(TensorDataset(torch.from_numpy(fb_tr), torch.from_numpy(c_b_tr), torch.from_numpy(yb_n)), batch_size=128, shuffle=True)
        p3b.train()
        for _ in range(28):
            for bf, bc, by in dl3b:
                loss = F.smooth_l1_loss(p3b(bf.to(dev, dtype=torch.float32), bc.to(dev)), by.to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        p3b.eval()

        p5 = FrozenSSLProbeHead((5,), unp, use_c).to(dev)
        opt = torch.optim.AdamW(p5.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=24)
        dl5 = DataLoader(TensorDataset(torch.from_numpy(f5_tr), torch.from_numpy(c5_tr), torch.from_numpy(od5["label"][r0_5])), batch_size=128, shuffle=True)
        p5.train()
        for _ in range(24):
            for bf, bc, by in dl5:
                loss = F.cross_entropy(p5(bf.to(dev, dtype=torch.float32), bc.to(dev)), by.to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        p5.eval()

        # Evaluate on Archival Locked Panels
        def _eval_p1(fa, ca):
            ps, pf, po, pmx = [], [], [], []
            with torch.no_grad():
                for i in range(0, len(fa), 256):
                    os_l, of_l, oo_l = p1(torch.from_numpy(fa[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(ca[i:i+256]).to(dev))
                    ps.append(os_l.argmax(1).cpu().numpy())
                    pf.append(of_l.argmax(1).cpu().numpy())
                    po.append(oo_l.argmax(1).cpu().numpy())
                    pmx.append(F.softmax(oo_l, dim=-1).max(1).values.cpu().numpy())
            return np.concatenate(ps), np.concatenate(pf), np.concatenate(po), np.concatenate(pmx)

        ps_a, pf_a, po_a, pmx_a = _eval_p1(f1_ev, c1_ev)
        _, pf_mm_a, _, _ = _eval_p1(np.roll(f1_ev, 317, axis=0), c1_ev)
        pdef_a = pmx_a < BAYES_THRESHOLD
        t1_arch, _ = evaluate_task1_arrays(ps_a, pf_a, po_a, pdef_a, pf_mm_a, od1["scheme_id"][ev1], od1["family_id"][ev1], ord1_ev, od1["snr_db"][ev1], od1["held_out_order"][ev1])

        with torch.no_grad():
            pc_a = np.concatenate([p3a(torch.from_numpy(fc_ev[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(c_c_ev[i:i+256]).to(dev)).cpu().numpy() * ys_c + ym_c for i in range(0, len(fc_ev), 256)])
            pb_a = np.concatenate([p3b(torch.from_numpy(fb_ev[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(c_b_ev[i:i+256]).to(dev)).cpu().numpy() * ys_b + ym_b for i in range(0, len(fb_ev), 256)])
            p5_pr = np.concatenate([F.softmax(p5(torch.from_numpy(f5_ev[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(c5_ev[i:i+256]).to(dev)), dim=-1).cpu().numpy() for i in range(0, len(f5_ev), 256)])

        rs_r2, rs_mae = r2_and_mae(op34["cspb_eval_sym_rate"], pc_a[:, 0])
        sn_r2, sn_mae = r2_and_mae(op34["cspb_eval_snr_db"], pc_a[:, 3])
        fc_c = np.clip(pb_a[:, 0], -0.25, 0.25)
        bw_c = np.clip(pb_a[:, 1], 0.03, 0.46)
        fc_r2, _ = r2_and_mae(op34["bridge_eval_fc_norm"], fc_c)
        bw_r2, bw_mae = r2_and_mae(op34["bridge_eval_bw_norm"], bw_c)
        fc_khz = float(np.mean(np.abs(fc_c - op34["bridge_eval_fc_norm"]) * op34["bridge_eval_fs_hz"] / 1e3))
        s_rec = apply_group_derotation_filter(op34["bridge_eval_cor_iq"], fc_c, bw_c)
        rho_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(op34["bridge_eval_cor_iq"], op34["bridge_eval_ref_iq"], block_len=64)
        rho_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_rec, op34["bridge_eval_ref_iq"], block_len=64)

        y5_ev = od5["label"][ev5]
        pr5_a = p5_pr.argmax(1)
        mf1_5 = round(100.0 * macro_f1_score(y5_ev, pr5_a, 5), 2)
        acc5 = safe_acc(pr5_a, y5_ev)
        coll_rec = safe_acc(pr5_a, y5_ev, y5_ev == 3)
        noise_rec = safe_acc(pr5_a, y5_ev, y5_ev == 4)
        clk_acc = safe_acc(pr5_a, y5_ev, np.isin(y5_ev, [0, 2]))

        prev_ref = p0_prev if ekind == "vanilla_p0" else rm_prev
        arch_doc = {
            "model": s_tag,
            "unpooled": unp,
            "use_clock_cond": (not z_clk),
            **t1_arch,
            "T2_lora_day5_acc_pct": round(float(prev_ref.get("T2_lora_day5_raw_rssi_fused_acc_pct") or prev_ref.get("T2_lora_day5_mid_25dev_acc_pct", 0.0)), 2),
            "T2_lora_unseen_auroc": round(float(prev_ref.get("T2_lora_unseen_dev21_25_auroc", 0.5)), 4),
            "T2_lora_unseen_eer_pct": round(float(prev_ref.get("T2_lora_unseen_dev21_25_eer_pct", 50.0)), 2),
            "T2_dronerfb_11uav_acc_pct": round(float(prev_ref.get("T2_dronerfb_11drone_seen_acc_pct", 0.0)), 2),
            "T2_dronerfb_A1_auroc": round(float(prev_ref.get("T2_dronerfb_unseen_A1_vs_fleet_auroc", 0.5)), 4),
            "T2_dronerfb_A1_eer_pct": round(float(prev_ref.get("T2_dronerfb_unseen_A1_vs_fleet_eer_pct", 50.0)), 2),
            "T3_cspb_symrate_R2": round(rs_r2, 4),
            "T3_cspb_symrate_MAE": round(rs_mae, 5),
            "T3_cspb_snr_R2": round(sn_r2, 4),
            "T3_cspb_snr_MAE_db": round(sn_mae, 3),
            "T3_bridge_fc_R2": round(fc_r2, 4),
            "T3_bridge_fc_MAE_kHz": round(fc_khz, 2),
            "T3_bridge_bw_R2": round(bw_r2, 4),
            "T3_bridge_bw_MAE": round(bw_mae, 5),
            "T4_corr_after": round(rho_aft, 4),
            "T4_evm_after_pct": round(evm_aft, 2),
            "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
            "T5_5way_acc_pct": acc5,
            "T5_5way_macro_f1_pct": mf1_5,
            "T5_collision_recall_pct": coll_rec,
            "T5_noise_recall_pct": noise_rec,
            "T5_clock_acc_pct": clk_acc,
            "wall_seconds": round(time.perf_counter() - t_s0, 2),
        }
        ssl_ablation_rows.append(arch_doc)
        atomic_json(out_dir / f"Archival_{s_tag}_summary.json", arch_doc)
        print(f"  -> Archival {s_tag}: Fam={arch_doc['T1_family_acc_snr4_pct']}%, OpenFam={arch_doc['T1_unseen_order_family_acc_pct']}%, FRR={arch_doc['T1_deferral_trigger_rate_high_snr_pct']}%, Rs_R2={arch_doc['T3_cspb_symrate_R2']}, fc_R2={arch_doc['T3_bridge_fc_R2']}, T5_F1={arch_doc['T5_5way_macro_f1_pct']}%", flush=True)

        if do_b210:
            bf1 = extract_ssl_features(ekind, net_obj, d1["iq"], d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"], dev, unp, z_clk)
            bfc = extract_ssl_features(ekind, net_obj, p34["cspb_eval_iq"], np.zeros(len(p34["cspb_eval_iq"])), np.zeros(len(p34["cspb_eval_iq"])), np.full(len(p34["cspb_eval_iq"]), 32768.0), p34["cspb_eval_rms"], dev, unp, z_clk)
            bfb = extract_ssl_features(ekind, net_obj, p34["bridge_eval_cor_iq"], p34["bridge_eval_fs_hz"], p34["bridge_eval_fs_known"], p34["bridge_eval_len"], p34["bridge_eval_rms"], dev, unp, z_clk)
            bf5 = extract_ssl_features(ekind, net_obj, d5["iq"], d5["fs_eff_hz"], d5["fs_known"], d5["clean_len"], d5["pre_rms"], dev, unp, z_clk)

            bps, bpf, bpo, bpmx = _eval_p1(bf1, b_c1)
            _, bpf_mm, _, _ = _eval_p1(np.roll(bf1, 137, axis=0), b_c1)
            bpdef = bpmx < BAYES_THRESHOLD
            bh1_m, bh1_c = evaluate_b210_h1_h3(
                bps, bpf, bpo, bpdef, bpf_mm,
                d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
                d1["gain_tier"], d1["is_pa_compression"], order_conf=bpmx,
            )
            with torch.no_grad():
                bpc = np.concatenate([p3a(torch.from_numpy(bfc[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(b_c_c[i:i+256]).to(dev)).cpu().numpy() * ys_c + ym_c for i in range(0, len(bfc), 256)])
                bpb = np.concatenate([p3b(torch.from_numpy(bfb[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(b_c_b[i:i+256]).to(dev)).cpu().numpy() * ys_b + ym_b for i in range(0, len(bfb), 256)])
                bp5 = np.concatenate([F.softmax(p5(torch.from_numpy(bf5[i:i+256]).to(dev, dtype=torch.float32), torch.from_numpy(b_c5[i:i+256]).to(dev)), dim=-1).cpu().numpy() for i in range(0, len(bf5), 256)])
            bh2_m, _, _ = score_h2a_h2b_common(p34, bpc[:, 0], bpc[:, 1], bpc[:, 2], bpc[:, 3], bpb[:, 0], bpb[:, 1])
            bh4_m, bh4_c = evaluate_b210_h4(bp5.argmax(1), d5["label"], d5.get("subkind"), coll_scores=bp5[:, 3])
            atomic_json(out_dir / f"B210_{s_tag}_summary.json", {"model": s_tag, **bh1_m, **bh2_m, **bh4_m})
            atomic_json(out_dir / f"B210_{s_tag}_curves.json", {**bh1_c, **bh4_c})
            print(f"  -> B210 {s_tag}: H1_Fam={bh1_m['H1_linear_snr4_family_acc_pct']}%, H2B_rho={bh2_m['H2B_corr_after']}, H4_F1={bh4_m['H4_5way_macro_f1_pct']}%", flush=True)

    atomic_json(out_dir / "SSL_Encoder_Ablations.json", {"rows": ssl_ablation_rows})


def run_group_merlin_and_qwen_h1_only(b210_dir: Path, out_dir: Path) -> None:
    from eval_merlin_and_qwen_locked import MerlinWrapper, QwenTextWrapper
    from iq_text_protocol import build_task_instruction, parse_t1_response

    d1, _, _ = load_b210_panels(b210_dir / "val_panels")
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)
    proto_p = Path("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/protocol.json")
    native_amc_p = json.loads(proto_p.read_text(encoding="utf-8"))["prompt"]

    for kind in ("MERLIN", "MERLIN_AMC", "QWEN3_TEXT"):
        print(f"[B210 H1 Refresh] Running {kind}...", flush=True)
        use_text_iq = (kind == "QWEN3_TEXT")
        runner = QwenTextWrapper() if use_text_iq else MerlinWrapper(kind, out_dir / f"logs_{kind}")
        iq1 = d1["iq"]
        fs1, fsk1, len1, rms1 = d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"]
        pr1 = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1[i]) for i in range(len(iq1))] if use_text_iq else ([native_amc_p] * len(iq1))
        dec1 = runner.generate_batch(pr1, iq1, max_new_tokens=(48 if use_text_iq else 24), batch_size=32)

        pr_sch = np.full(len(iq1), -1, dtype=np.int64)
        pr_fam = np.full(len(iq1), -1, dtype=np.int64)
        pr_ord = np.zeros(len(iq1), dtype=np.int64)
        pr_defer = np.zeros(len(iq1), dtype=bool)
        for i, txt in enumerate(dec1):
            sc, fm, od, df, _ = parse_t1_response(txt)
            pr_sch[i], pr_fam[i], pr_ord[i], pr_defer[i] = sc, fm, od, df

        iq1_mm = np.roll(iq1, 137, axis=0)
        pr1_mm = [build_task_instruction("T1", fs1[i], fsk1[i], len1[i], rms1[i], True, iq1_mm[i]) for i in range(len(iq1))] if use_text_iq else ([native_amc_p] * len(iq1))
        dec1_mm = runner.generate_batch(pr1_mm, iq1_mm, max_new_tokens=(48 if use_text_iq else 24), batch_size=32)
        pr_fam_mm = np.array([parse_t1_response(txt)[1] for txt in dec1_mm], dtype=np.int64)

        h1_m, h1_curves = evaluate_b210_h1_h3(
            pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
            d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
            d1["gain_tier"], d1["is_pa_compression"],
        )
        merge_h1_h3_into_existing(out_dir, kind, h1_m, h1_curves)
        del runner
        torch.cuda.empty_cache()
        print(f"  -> {kind}: B210 H1 Fam={h1_m['H1_linear_snr4_family_acc_pct']}%, PA85_Sel={h1_m['H1_pa_comp85_selective_acc_pct']}%", flush=True)


def run_group_radiothink_family_h1_only(b210_dir: Path, out_dir: Path) -> None:
    from f3_eval_complete_paper_suite import format_phy_prompt, parse_llm_json_and_subbins
    from fovea_v2_config import FROZEN_FULL_ENCODER_PT, FROZEN_FULL_ENCODER_SHA256

    d1, _, _ = load_b210_panels(b210_dir / "val_panels")
    sch_map = {s: i for i, s in enumerate(SCHEME_NAMES)}
    fam_map = {s: i for i, s in enumerate(FAMILY_NAMES)}
    ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
    b_ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"]], dtype=np.int64)
    cond1 = np.stack([d1["fs_eff_hz"], d1["fs_known"], d1["clean_len"], d1["pre_rms"]], axis=1).astype(np.float32)
    prompts1 = [
        format_phy_prompt(cond1[i, 0], int(cond1[i, 1]), int(cond1[i, 2]), cond1[i, 3],
                          "Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.")
        for i in range(len(cond1))
    ]
    dev = torch.device("cuda:0")

    configs = [
        ("SinglePass_EM_MLLM", False, FULL_V1_ROOT / "stage3_rf_llm/checkpoints/best_adapter.pt"),
        ("RadioBridge_SFT_v2", True, FOVEA_V2_ROOT / "f1_fovea_sft/checkpoints/best_fovea_sft.pt"),
        ("RadioThink_GRPO_v2", True, FOVEA_V2_ROOT / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt"),
    ]
    for tag, is_fov, adp_pt in configs:
        print(f"[B210 H1 Refresh] Running {tag}...", flush=True)
        if is_fov:
            from f1_train_neural_fovea_v2_sft_20gpu import RadioThinkFoveaV2LLM
            model = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
        else:
            from stage3_train_rf_llm_16gpu import RadioThinkRFLLM
            model = RadioThinkRFLLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=dev, lora_r=32, lora_alpha=64.0)
        model.load_trainable_state_dict(torch.load(adp_pt, map_location="cpu", weights_only=True))
        model.eval()
        assert model.encoder_sha256 == FROZEN_FULL_ENCODER_SHA256

        def _inf_rt(iq_np):
            fds, fcs, acts = [], [], []
            for i in range(0, len(prompts1), 64):
                j = min(len(prompts1), i + 64)
                iq_t = torch.from_numpy(np.asarray(iq_np[i:j], dtype=np.float32)).to(dev)
                cd_t = torch.from_numpy(np.asarray(cond1[i:j], dtype=np.float32)).to(dev)
                if is_fov:
                    fd, fc, _, _, ac = model.generate_foveated_closed_loop(iq_t, cd_t, prompts1[i:j], return_turn1_caps=True)
                    fds.extend(fd); fcs.extend(fc); acts.extend(ac)
                else:
                    ds, bc = model.generate_with_subbin(iq_t, cd_t, prompts1[i:j], max_new_tokens=56)
                    fds.extend(ds); fcs.extend(bc); acts.extend(["DIRECT"] * (j - i))
            return fds, fcs, acts

        dec1, cap1, act1 = _inf_rt(d1["iq"])
        pr_sch = np.full(len(cond1), -1, dtype=np.int64)
        pr_fam = np.full(len(cond1), -1, dtype=np.int64)
        pr_ord = np.zeros(len(cond1), dtype=np.int64)
        pr_defer = np.zeros(len(cond1), dtype=bool)
        for i, (txt, bc, at) in enumerate(zip(dec1, cap1, act1)):
            js, _, _ = parse_llm_json_and_subbins(txt, bc)
            sv, fv = str(js.get("scheme", "")), str(js.get("family", ""))
            oraw, stv = js.get("order", 0), str(js.get("status", ""))
            if sv in sch_map:
                pr_sch[i] = sch_map[sv]
            if fv in fam_map:
                pr_fam[i] = fam_map[fv]
            if str(oraw).upper() == "DEFERRED" or stv == "AMBIGUOUS_LOW_SNR_ORDER" or at == "ABSTAIN_ORDER":
                pr_defer[i] = True
            try:
                pr_ord[i] = ord_map.get(int(oraw), 0)
            except Exception:
                pr_ord[i] = 0

        dec1_mm, cap1_mm, _ = _inf_rt(np.roll(d1["iq"], 137, axis=0))
        pr_fam_mm = np.full(len(cond1), -1, dtype=np.int64)
        for i, (txt, bc) in enumerate(zip(dec1_mm, cap1_mm)):
            js, _, _ = parse_llm_json_and_subbins(txt, bc)
            fv = str(js.get("family", ""))
            if fv in fam_map:
                pr_fam_mm[i] = fam_map[fv]

        h1_m, h1_curves = evaluate_b210_h1_h3(
            pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm,
            d1["scheme_id"], d1["family_id"], b_ev_ord, d1["snr_db"], d1["held_out_order"],
            d1["gain_tier"], d1["is_pa_compression"],
        )
        merge_h1_h3_into_existing(out_dir, tag, h1_m, h1_curves)
        del model
        torch.cuda.empty_cache()
        print(f"  -> {tag}: B210 H1 Fam={h1_m['H1_linear_snr4_family_acc_pct']}%, SC_Fam={h1_m['H1_linear_snr4_sc_family_acc_pct']}%, OpenFam={h1_m['H1_unseen_order_family_acc_pct']}%, PA85_Sel={h1_m['H1_pa_comp85_selective_acc_pct']}%, SelGain=+{h1_m['H3_selective_gain_pp']}pp", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b210-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--group", required=True, choices=["dsp_dnns_iqmae", "merlin_and_qwen", "radiothink_family"])
    args = ap.parse_args()
    b210_dir, out_dir = Path(args.b210_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.group == "dsp_dnns_iqmae":
        run_group_dsp_dnns_and_iqmae(b210_dir, out_dir)
    elif args.group == "merlin_and_qwen":
        run_group_merlin_and_qwen_h1_only(b210_dir, out_dir)
    elif args.group == "radiothink_family":
        run_group_radiothink_family_h1_only(b210_dir, out_dir)


if __name__ == "__main__":
    main()
