"""Frozen 5-Task MERLIN-Inspired Framework Evaluation Suite (Zero Encoder Gradient Updates).

Evaluates any list of frozen encoders (F0, v2_B_16384, v2_D_16384, v3_FINAL_53796, P0_42, C1_16384, C2_16384, C3_16384)
on the strictly isolated validation panels (val_panels/*.npz):
  - Task 1: 3-Level Physical Deconstruction (Scheme -> Family -> Order) + Unseen Modulation Order Generalization
            + Mismatched-IQ Counterfactual Grounding Check.
  - Task 2: Emitter Hardware Fingerprinting & Open-Set Unseen Device Verification (LoRa Day 1-4 -> Day 5 25-device
            & unseen Device 21-25 ROC-AUC/EER; Onset PA-Transient vs Mid-Packet ablation; DroneRFb 11-drone -> Unseen A1).
  - Task 3: Blind Continuous Physical Parameter Regression (CSPB validation exact symbol_rate, CFO, rolloff, SNR;
            plus off-center wideband subband fc_norm & bw_norm).
  - Task 4: Module-4 Zero-Parameter Deterministic DSP Recovery Bridge (NCO de-rotation + 129-tap Kaiser FIR)
            + Closed-Loop Re-Encoding Accuracy Gain (Thinking interface verification!).
  - Task 5: 5-Way Constrained-Observation Identifiability & Real Coexistence Collision Adjudication
            + Selective Low-SNR Order-to-Family Deferral Risk-Coverage Gain.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal
import torch
from torch import nn
from torch.nn import functional as F

from eval_rreb_5dim import load_frozen_encoder, resolve_model_spec
from verify_config import (
    atomic_csv,
    atomic_json,
    encoder_tensor_sha256,
)


def binary_roc_auc_and_eer(y_true_01: np.ndarray, scores: np.ndarray) -> Tuple[float, float]:
    """Exact vectorized ROC-AUC and Equal Error Rate (EER %) without sklearn dependency."""
    y = np.asarray(y_true_01, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 50.0
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.r_[0.0, tps / float(n_pos), 1.0]
    fpr = np.r_[0.0, fps / float(n_neg), 1.0]
    fnr = 1.0 - tpr
    auc = float(np.trapz(tpr, fpr))
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = 50.0 * float(fpr[idx_eer] + fnr[idx_eer])
    return auc, eer_pct


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def r2_and_mae(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mae = float(np.mean(np.abs(yp - yt)))
    var = float(np.var(yt))
    r2 = 1.0 - float(np.mean((yp - yt) ** 2)) / max(var, 1e-12)
    return r2, mae


@torch.inference_mode()
def extract_tokens_and_cond(
    net,
    spec: Dict,
    iq_b2l: np.ndarray,
    fs_hz: np.ndarray,
    fs_kn: np.ndarray,
    clean_len: np.ndarray,
    pre_rms: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frozen [N, 128, 512] temporal tokens + [N, 512] rate_state (zeros for native_p0)."""
    n = len(iq_b2l)
    tokens = np.empty((n, 128, 512), dtype=np.float32)
    rstates = np.zeros((n, 512), dtype=np.float32)

    for i in range(0, n, batch_size):
        j = min(n, i + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(iq_b2l[i:j])).to(device)
        if spec["kind"] == "native_p0":
            # Unit-RMS windows scaled by ~0.485 to match P0-42 native RadioML post-scale operating RMS!
            h = net.forward_iq_b2l(xb * 0.485, already_scaled=True)
            tokens[i:j] = h.cpu().numpy()
        else:
            hz_b = torch.as_tensor(fs_hz[i:j], device=device, dtype=torch.float32)
            kn_b = torch.as_tensor(fs_kn[i:j], device=device).bool()
            len_b = torch.as_tensor(clean_len[i:j], device=device, dtype=torch.float32)
            lrms_b = torch.log10(torch.clamp(torch.as_tensor(pre_rms[i:j], device=device, dtype=torch.float32), min=1e-6))
            out = net.encode_full(xb, hz_b, kn_b, return_layers=(12,), burst_len=len_b, log10_rms_override=lrms_b)
            tokens[i:j] = out["layers"][12].cpu().numpy()
            rstates[i:j] = out["rate_state"].cpu().numpy()
    return tokens, rstates


class TemporalProjectorBackbone(nn.Module):
    """Lightweight time-preserving multi-scale 1D-Conv backbone over [B, 128, 512] tokens."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(512, 128, kernel_size=1), nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1), nn.GELU(),
        )
        self.proj = nn.Sequential(nn.Linear(256, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, h_btd: torch.Tensor) -> torch.Tensor:
        z = self.conv(h_btd.transpose(1, 2))
        v, m = torch.var_mean(z, dim=2, unbiased=False)
        return self.proj(torch.cat((m, (v + 1e-8).sqrt()), dim=1))


def standardize_tokens(fit_tok: np.ndarray, eval_tok_list: List[np.ndarray]):
    mu = fit_tok.reshape(-1, 512).mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = fit_tok.reshape(-1, 512).std(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(sd, 1e-5)
    return (fit_tok - mu) / sd, [((e - mu) / sd) for e in eval_tok_list], mu, sd


# ==============================================================================
# Task 1: 3-Level Physical Deconstruction (Scheme -> Family -> Order)
# ==============================================================================
class HierarchicalHead(nn.Module):
    def __init__(self, n_schemes: int = 4, n_families: int = 10, n_orders: int = 9):
        super().__init__()
        self.backbone = TemporalProjectorBackbone(256)
        self.head_scheme = nn.Linear(256, n_schemes)
        self.head_family = nn.Linear(256, n_families)
        self.head_order = nn.Linear(256, n_orders)

    def forward(self, h_btd: torch.Tensor):
        f = self.backbone(h_btd)
        return self.head_scheme(f), self.head_family(f), self.head_order(f)


def eval_task1_hierarchy(net, spec: Dict, vp_dir: Path, device: torch.device):
    d = np.load(vp_dir / "task1_hierarchy_panel.npz", allow_pickle=False)
    iq = d["iq"]
    role = d["role"]
    scheme = d["scheme_id"]
    family = d["family_id"]
    order_val = d["order_val"]
    held_flag = d["held_out_order"]
    snr_db = d["snr_db"]

    order_bins = (0, 2, 4, 8, 16, 32, 64, 128, 256)
    ord_map = {v: i for i, v in enumerate(order_bins)}
    order_id = np.array([ord_map.get(int(v), 0) for v in order_val], dtype=np.int64)

    tok_all, _ = extract_tokens_and_cond(
        net, spec, iq, d["fs_eff_hz"], d["fs_known"], d["clean_len"], d["pre_rms"], device
    )
    fit_ix = np.flatnonzero(role == 0)
    ev_ix = np.flatnonzero(role == 1)

    fit_tok_n, [ev_tok_n], tok_mu, tok_sd = standardize_tokens(tok_all[fit_ix], [tok_all[ev_ix]])

    def train_hier_probe(sub_fit_mask: np.ndarray, seed: int = 20261201):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        probe = HierarchicalHead(4, 10, len(order_bins)).to(device)
        opt = torch.optim.AdamW(probe.parameters(), lr=1.2e-3, weight_decay=0.01)
        xf = torch.from_numpy(fit_tok_n[sub_fit_mask]).to(device)
        ys = torch.as_tensor(scheme[fit_ix][sub_fit_mask], device=device)
        yf = torch.as_tensor(family[fit_ix][sub_fit_mask], device=device)
        yo = torch.as_tensor(order_id[fit_ix][sub_fit_mask], device=device)

        for _ep in range(25):
            probe.train()
            for b_i in torch.randperm(len(xf), generator=g).split(256):
                jj = b_i.to(device)
                ls, lf, lo = probe(xf[jj])
                loss = F.cross_entropy(ls, ys[jj]) + F.cross_entropy(lf, yf[jj]) + 0.7 * F.cross_entropy(lo, yo[jj])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        probe.eval()
        return probe

    # 1A) Full multi-source hierarchy probe
    probe_full = train_hier_probe(np.ones(len(fit_ix), dtype=bool), seed=20261201)
    x_ev = torch.from_numpy(ev_tok_n).to(device)
    with torch.no_grad():
        ps, pf, po = probe_full(x_ev)
        pr_sch = ps.argmax(dim=1).cpu().numpy()
        pr_fam = pf.argmax(dim=1).cpu().numpy()
        pr_ord = po.argmax(dim=1).cpu().numpy()
        prob_ord_max = F.softmax(po, dim=1).max(dim=1).values.cpu().numpy()

        # Mismatched-IQ counterfactual check (cyclic shift across evaluation samples of different families)
        perm_mm = np.roll(np.arange(len(x_ev)), 317)
        _, pf_mm, _ = probe_full(x_ev[perm_mm])
        pr_fam_mm = pf_mm.argmax(dim=1).cpu().numpy()

    ev_sch = scheme[ev_ix]
    ev_fam = family[ev_ix]
    ev_ord = order_id[ev_ix]
    ev_snr = snr_db[ev_ix]
    ev_held = held_flag[ev_ix]

    # Allowed family -> scheme mapping for tree consistency check
    fam_to_valid_scheme = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 1, 8: 2, 9: 3}
    tree_consistent = np.mean([fam_to_valid_scheme[int(f)] == int(s) for s, f in zip(pr_sch, pr_fam)])
    hi_snr_mask = ev_snr >= 4.0

    # 1B) Held-out unseen modulation order probe (exclude 8ASK, 32PSK, 64APSK, 32QAM, 128QAM from training!)
    seen_fit_mask = held_flag[fit_ix] == 0
    probe_held = train_hier_probe(seen_fit_mask, seed=20261202)
    with torch.no_grad():
        ps_h, pf_h, _ = probe_held(x_ev)
        pr_sch_h = ps_h.argmax(dim=1).cpu().numpy()
        pr_fam_h = pf_h.argmax(dim=1).cpu().numpy()

    unseen_ev_mask = (ev_held == 1) & (ev_snr >= 0.0)
    seen_rml_ev_mask = (ev_held == 0) & (ev_sch == 0) & (ev_snr >= 0.0)

    res = {
        "T1_scheme_acc_all_pct": round(100.0 * float(np.mean(pr_sch == ev_sch)), 2),
        "T1_scheme_acc_snr4_pct": round(100.0 * float(np.mean(pr_sch[hi_snr_mask] == ev_sch[hi_snr_mask])), 2),
        "T1_family_acc_all_pct": round(100.0 * float(np.mean(pr_fam == ev_fam)), 2),
        "T1_family_acc_snr4_pct": round(100.0 * float(np.mean(pr_fam[hi_snr_mask] == ev_fam[hi_snr_mask])), 2),
        "T1_order_acc_snr4_pct": round(100.0 * float(np.mean(pr_ord[hi_snr_mask] == ev_ord[hi_snr_mask])), 2),
        "T1_tree_consistency_pct": round(100.0 * float(tree_consistent), 2),
        "T1_mismatch_iq_family_acc_pct": round(100.0 * float(np.mean(pr_fam_mm == ev_fam)), 2),
        "T1_unseen_order_scheme_acc_pct": round(100.0 * float(np.mean(pr_sch_h[unseen_ev_mask] == ev_sch[unseen_ev_mask])), 2),
        "T1_unseen_order_family_acc_pct": round(100.0 * float(np.mean(pr_fam_h[unseen_ev_mask] == ev_fam[unseen_ev_mask])), 2),
        "T1_seen_order_family_acc_pct": round(100.0 * float(np.mean(pr_fam_h[seen_rml_ev_mask] == ev_fam[seen_rml_ev_mask])), 2),
    }
    return res, (probe_full, tok_mu, tok_sd, pr_fam, ev_fam, pr_ord, ev_ord, prob_ord_max, ev_snr, ev_sch)


# ==============================================================================
# Task 2: Emitter Hardware Fingerprinting & Open-Set Unseen Device Verification
# ==============================================================================
class MetricFingerprintHead(nn.Module):
    """Module-2A L2-Normalized Hardware Fingerprint Metric Head with Cosine Margin Classifier."""
    def __init__(self, n_classes: int, emb_dim: int = 128, scale: float = 16.0, margin: float = 0.20):
        super().__init__()
        self.backbone = TemporalProjectorBackbone(256)
        self.emb = nn.Linear(256, emb_dim)
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def embed(self, h_btd: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.emb(self.backbone(h_btd)), p=2, dim=-1)

    def forward(self, h_btd: torch.Tensor, targets: torch.Tensor = None):
        z = self.embed(h_btd)
        w = F.normalize(self.weight, p=2, dim=-1)
        cos = z @ w.T
        if targets is not None:
            one_hot = F.one_hot(targets, num_classes=w.shape[0]).float()
            logits = self.scale * (cos - one_hot * self.margin)
        else:
            logits = self.scale * cos
        return logits, z


def _train_metric_head(fit_tok: np.ndarray, fit_y: np.ndarray, n_cls: int, device: torch.device, epochs: int = 30, seed: int = 20261203):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    head = MetricFingerprintHead(n_cls, emb_dim=128).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.2e-3, weight_decay=0.01)
    xf = torch.from_numpy(fit_tok).to(device)
    yf = torch.as_tensor(fit_y, device=device)
    for _ep in range(epochs):
        head.train()
        for bi in torch.randperm(len(xf), generator=g).split(128):
            jj = bi.to(device)
            logits, _ = head(xf[jj], yf[jj])
            loss = F.cross_entropy(logits, yf[jj])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    head.eval()
    return head


def _pairwise_verification_auc_eer(embs: np.ndarray, labels: np.ndarray, max_pairs_per_side: int = 20000) -> Tuple[float, float]:
    rng = np.random.default_rng(20261255)
    n = len(labels)
    pos_scores, neg_scores = [], []
    by_lbl = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    lbls = sorted(by_lbl.keys())
    for c in lbls:
        ix = by_lbl[c]
        if len(ix) >= 2:
            k_take = min(max_pairs_per_side // max(1, len(lbls)), len(ix) * (len(ix) - 1) // 2)
            a = rng.choice(ix, size=k_take * 2, replace=True)
            b = rng.choice(ix, size=k_take * 2, replace=True)
            diff = a != b
            a, b = a[diff][:k_take], b[diff][:k_take]
            pos_scores.append(np.sum(embs[a] * embs[b], axis=1))
    if len(lbls) >= 2:
        for _ in range(max_pairs_per_side):
            c1, c2 = rng.choice(lbls, size=2, replace=False)
            i1 = int(rng.choice(by_lbl[int(c1)]))
            i2 = int(rng.choice(by_lbl[int(c2)]))
            neg_scores.append(float(np.dot(embs[i1], embs[i2])))
    pos_arr = np.concatenate(pos_scores) if pos_scores else np.zeros(10)
    neg_arr = np.asarray(neg_scores, dtype=np.float64)
    y01 = np.r_[np.ones(len(pos_arr), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)]
    sc = np.r_[pos_arr, neg_arr]
    return binary_roc_auc_and_eer(y01, sc)


def eval_task2_rff(net, spec: Dict, vp_dir: Path, device: torch.device) -> Dict:
    # --- Part 2.1: LoRa Indoor Cross-Day (Day 1-4 -> Day 5) 25-Device RFF & Unseen-Device Verification ---
    dl = np.load(vp_dir / "task2_lora_rff_panel.npz", allow_pickle=False)
    fs_l = float(dl["fs_eff_hz"])
    nf, ne = len(dl["fit_device"]), len(dl["eval_device"])

    tok_f_on, _ = extract_tokens_and_cond(
        net, spec, dl["fit_iq_onset"], np.full(nf, fs_l, np.float32), np.ones(nf, np.uint8), dl["fit_len"], dl["fit_pre_rms"], device
    )
    tok_e_on, _ = extract_tokens_and_cond(
        net, spec, dl["eval_iq_onset"], np.full(ne, fs_l, np.float32), np.ones(ne, np.uint8), dl["eval_len"], dl["eval_pre_rms"], device
    )
    tok_f_mid, _ = extract_tokens_and_cond(
        net, spec, dl["fit_iq_mid"], np.full(nf, fs_l, np.float32), np.ones(nf, np.uint8), dl["fit_len"], dl["fit_pre_rms"], device
    )
    tok_e_mid, _ = extract_tokens_and_cond(
        net, spec, dl["eval_iq_mid"], np.full(ne, fs_l, np.float32), np.ones(ne, np.uint8), dl["eval_len"], dl["eval_pre_rms"], device
    )

    f_on_n, [e_on_n], _, _ = standardize_tokens(tok_f_on, [tok_e_on])
    f_mid_n, [e_mid_n], _, _ = standardize_tokens(tok_f_mid, [tok_e_mid])
    y_f_dev = dl["fit_device"]
    y_e_dev = dl["eval_device"]

    # Closed-set 25-device cross-day (Onset PA-Transient vs Mid-Packet vs Fused)
    h_on = _train_metric_head(f_on_n, y_f_dev, 25, device, epochs=30, seed=20261203)
    h_mid = _train_metric_head(f_mid_n, y_f_dev, 25, device, epochs=30, seed=20261203)
    with torch.no_grad():
        log_on, _ = h_on(torch.from_numpy(e_on_n).to(device))
        log_mid, _ = h_mid(torch.from_numpy(e_mid_n).to(device))
        log_fused = 0.5 * (log_on + log_mid)
        acc_on = 100.0 * float((log_on.argmax(1).cpu().numpy() == y_e_dev).mean())
        acc_mid = 100.0 * float((log_mid.argmax(1).cpu().numpy() == y_e_dev).mean())
        acc_fused = 100.0 * float((log_fused.argmax(1).cpu().numpy() == y_e_dev).mean())
        top3_fused = 100.0 * float(np.mean([y_e_dev[i] in row for i, row in enumerate(torch.topk(log_fused, 3, dim=1).indices.cpu().numpy())]))

    # Open-set Unseen-Device Verification: train ONLY on Device 0..19 (Day 1-4), verify unseen Device 20..24 on Day 5!
    open_fit_m = y_f_dev < 20
    open_ev_m = y_e_dev >= 20
    h_open_on = _train_metric_head(f_on_n[open_fit_m], y_f_dev[open_fit_m], 20, device, epochs=30, seed=20261204)
    h_open_mid = _train_metric_head(f_mid_n[open_fit_m], y_f_dev[open_fit_m], 20, device, epochs=30, seed=20261204)
    with torch.no_grad():
        emb_u_on = h_open_on.embed(torch.from_numpy(e_on_n[open_ev_m]).to(device)).cpu().numpy()
        emb_u_mid = h_open_mid.embed(torch.from_numpy(e_mid_n[open_ev_m]).to(device)).cpu().numpy()
        emb_u_fused = emb_u_on + emb_u_mid
        emb_u_fused /= np.maximum(np.linalg.norm(emb_u_fused, axis=1, keepdims=True), 1e-12)
    lora_unseen_auc, lora_unseen_eer = _pairwise_verification_auc_eer(emb_u_fused, y_e_dev[open_ev_m])

    # --- Part 2.2: DroneRFb-DIR 11-Drone RFF & Unseen DJI Mavic 2 Air Individual A1 Open-Set Verification ---
    db = np.load(vp_dir / "task2_dronerfb_rff_panel.npz", allow_pickle=False)
    tok_bf, _ = extract_tokens_and_cond(
        net, spec, db["fit_iq"], db["fit_fs_hz"], np.ones(len(db["fit_iq"]), np.uint8), db["fit_len"], db["fit_pre_rms"], device
    )
    tok_bs, _ = extract_tokens_and_cond(
        net, spec, db["seen_eval_iq"], db["seen_eval_fs_hz"], np.ones(len(db["seen_eval_iq"]), np.uint8), db["seen_eval_len"], db["seen_eval_pre_rms"], device
    )
    tok_ba1, _ = extract_tokens_and_cond(
        net, spec, db["unseen_a1_iq"], db["unseen_a1_fs_hz"], np.ones(len(db["unseen_a1_iq"]), np.uint8), db["unseen_a1_len"], db["unseen_a1_pre_rms"], device
    )
    bf_n, [bs_n, ba1_n], _, _ = standardize_tokens(tok_bf, [tok_bs, tok_ba1])
    h_rfb = _train_metric_head(bf_n, db["fit_label"], 11, device, epochs=30, seed=20261205)
    with torch.no_grad():
        log_bs, emb_bs = h_rfb(torch.from_numpy(bs_n).to(device))
        log_ba1, emb_ba1 = h_rfb(torch.from_numpy(ba1_n).to(device))
        emb_bf = h_rfb.embed(torch.from_numpy(bf_n).to(device)).cpu().numpy()
    rfb_seen_acc = 100.0 * float((log_bs.argmax(1).cpu().numpy() == db["seen_eval_label"]).mean())

    # Unseen individual A1 vs Seen Twin A2 (label 0) & Seen Fleet verification ROC-AUC:
    # Positive pairs: cross-session A1 bursts (session S1 vs S2!); Negative pairs: A1 vs seen fleet bursts (including twin A2!)
    emb_bs_np = emb_bs.cpu().numpy()
    emb_ba1_np = emb_ba1.cpu().numpy()
    a1_sess = db["unseen_a1_session"]
    rng_b = np.random.default_rng(20261266)
    pos_a1, neg_a1, neg_twin_a2 = [], [], []
    s_uniq = np.unique(a1_sess)
    for _ in range(8000):
        if len(s_uniq) >= 2:
            sa, sb = rng_b.choice(s_uniq, size=2, replace=False)
            ia = int(rng_b.choice(np.flatnonzero(a1_sess == sa)))
            ib = int(rng_b.choice(np.flatnonzero(a1_sess == sb)))
        else:
            ia, ib = rng_b.choice(len(emb_ba1_np), size=2, replace=False)
        pos_a1.append(float(np.dot(emb_ba1_np[ia], emb_ba1_np[ib])))
        j_seen = int(rng_b.integers(0, len(emb_bs_np)))
        neg_a1.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[j_seen])))
    a2_ix = np.flatnonzero(db["seen_eval_label"] == 0)
    for _ in range(4000):
        ia = int(rng_b.integers(0, len(emb_ba1_np)))
        ja2 = int(rng_b.choice(a2_ix))
        neg_twin_a2.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[ja2])))

    rfb_unseen_auc, rfb_unseen_eer = binary_roc_auc_and_eer(
        np.r_[np.ones(len(pos_a1), np.int64), np.zeros(len(neg_a1), np.int64)],
        np.r_[np.asarray(pos_a1), np.asarray(neg_a1)],
    )
    rfb_twin_auc, rfb_twin_eer = binary_roc_auc_and_eer(
        np.r_[np.ones(len(pos_a1[:4000]), np.int64), np.zeros(len(neg_twin_a2), np.int64)],
        np.r_[np.asarray(pos_a1[:4000]), np.asarray(neg_twin_a2)],
    )

    return {
        "T2_lora_day5_onset_25dev_acc_pct": round(acc_on, 2),
        "T2_lora_day5_mid_25dev_acc_pct": round(acc_mid, 2),
        "T2_lora_day5_fused_25dev_acc_pct": round(acc_fused, 2),
        "T2_lora_day5_fused_top3_acc_pct": round(top3_fused, 2),
        "T2_lora_unseen_dev21_25_auroc": round(lora_unseen_auc, 4),
        "T2_lora_unseen_dev21_25_eer_pct": round(lora_unseen_eer, 2),
        "T2_dronerfb_11drone_seen_acc_pct": round(rfb_seen_acc, 2),
        "T2_dronerfb_unseen_A1_vs_fleet_auroc": round(rfb_unseen_auc, 4),
        "T2_dronerfb_unseen_A1_vs_fleet_eer_pct": round(rfb_unseen_eer, 2),
        "T2_dronerfb_unseen_A1_vs_twinA2_auroc": round(rfb_twin_auc, 4),
    }


# ==============================================================================
# Task 3 & Task 4: Continuous Physical Parameter Head + Deterministic DSP Bridge
# ==============================================================================
class ContinuousParamRegressor(nn.Module):
    """Module-2B Continuous Physical Parameter Regression Head over [B, 128, 512] + rate_state."""
    def __init__(self, out_dim: int):
        super().__init__()
        self.backbone = TemporalProjectorBackbone(256)
        self.cond_proj = nn.Sequential(nn.Linear(512, 64), nn.GELU())
        self.mlp = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, out_dim))

    def forward(self, h_btd: torch.Tensor, r_bd: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat((self.backbone(h_btd), self.cond_proj(r_bd)), dim=1))


def deterministic_dsp_recovery_bridge(
    corrupted_b2l: np.ndarray,
    fc_hat_norm: np.ndarray,
    bw_hat_norm: np.ndarray,
    n_taps: int = 129,
) -> np.ndarray:
    """Module 4: Zero-Parameter Deterministic NCO Complex De-Rotation + Odd-Tap Linear-Phase Kaiser FIR Bridge.
    Input: corrupted_b2l [N, 2, 1024], predicted fc_hat_norm (cycles/sample), bw_hat_norm (cycles/sample).
    Output: s_hat_b2l [N, 2, 1024] unit-RMS complex baseband waveform with exact zero group-delay shift!
    """
    m = len(corrupted_b2l)
    L = corrupted_b2l.shape[2]
    n_ax = np.arange(L, dtype=np.float64)
    out = np.empty_like(corrupted_b2l)
    half_d = (n_taps - 1) // 2

    # Cache Kaiser taps on quantized cutoff grid (0.03..0.46 step 0.005) for fast exact linear-phase filtering
    tap_cache = {}
    for i in range(m):
        z_in = corrupted_b2l[i, 0].astype(np.float64) + 1j * corrupted_b2l[i, 1].astype(np.float64)
        # 1) NCO Complex Exponential De-Rotation
        z_derot = z_in * np.exp(-1j * 2.0 * math.pi * float(fc_hat_norm[i]) * n_ax)
        # 2) Linear-Phase Kaiser Matched Low-Pass Filter (60 dB stopband attenuation -> beta=5.653)
        f_cut = float(np.clip(0.62 * float(bw_hat_norm[i]), 0.030, 0.450))
        q_cut = round(f_cut * 200.0) / 200.0
        if q_cut not in tap_cache:
            tap_cache[q_cut] = signal.firwin(n_taps, cutoff=q_cut, window=("kaiser", 5.653), fs=1.0).astype(np.float64)
        h_fir = tap_cache[q_cut]
        # Reflect-pad edges to suppress transient ringing and compensate exact group delay D_g = (N_taps - 1)/2
        z_pad = np.pad(z_derot, (half_d, half_d), mode="reflect")
        z_filt = signal.fftconvolve(z_pad, h_fir, mode="valid")[:L]
        rms = math.sqrt(float(np.mean(np.abs(z_filt) ** 2)))
        z_clean = z_filt / max(rms, 1e-12)
        out[i, 0] = z_clean.real.astype(np.float32)
        out[i, 1] = z_clean.imag.astype(np.float32)
    return out


def measure_waveform_recovery(s_hat_b2l: np.ndarray, s_ref_b2l: np.ndarray) -> Tuple[float, float, float]:
    """Compute phase-aligned complex correlation rho, EVM (%), and Effective Output SNR (dB)."""
    zh = s_hat_b2l[:, 0].astype(np.float64) + 1j * s_hat_b2l[:, 1].astype(np.float64)
    zr = s_ref_b2l[:, 0].astype(np.float64) + 1j * s_ref_b2l[:, 1].astype(np.float64)
    nh = np.sqrt(np.maximum(np.sum(np.abs(zh) ** 2, axis=1), 1e-18))
    nr = np.sqrt(np.maximum(np.sum(np.abs(zr) ** 2, axis=1), 1e-18))
    inner = np.sum(zh * np.conj(zr), axis=1)
    rho = np.abs(inner) / (nh * nr)
    # Optimal complex scalar projection alpha = <zh, zr> / ||zh||^2 removes global carrier phase offset phi0!
    alpha = np.conj(inner) / (nh ** 2)
    zh_aligned = zh * alpha[:, None]
    err_p = np.mean(np.abs(zh_aligned - zr) ** 2, axis=1)
    ref_p = np.maximum(np.mean(np.abs(zr) ** 2, axis=1), 1e-18)
    evm_pct = 100.0 * np.sqrt(err_p / ref_p)
    snr_out_db = 10.0 * np.log10(ref_p / np.maximum(err_p, 1e-12))
    return float(np.mean(rho)), float(np.median(evm_pct)), float(np.mean(snr_out_db))


def eval_task3_and_4(
    net,
    spec: Dict,
    vp_dir: Path,
    out_dir: Path,
    t1_bundle,
    device: torch.device,
) -> Dict:
    p = np.load(vp_dir / "task3_4_param_recovery_panel.npz", allow_pickle=False)

    # --- Task 3A: CSPB Validation Exact Ground-Truth Parameter Regression ---
    nf_c, ne_c = len(p["cspb_fit_iq"]), len(p["cspb_eval_iq"])
    tok_cf, rs_cf = extract_tokens_and_cond(
        net, spec, p["cspb_fit_iq"], np.zeros(nf_c, np.float32), np.zeros(nf_c, np.uint8), np.full(nf_c, 32768, np.int32), p["cspb_fit_rms"], device
    )
    tok_ce, rs_ce = extract_tokens_and_cond(
        net, spec, p["cspb_eval_iq"], np.zeros(ne_c, np.float32), np.zeros(ne_c, np.uint8), np.full(ne_c, 32768, np.int32), p["cspb_eval_rms"], device
    )
    cf_n, [ce_n], _, _ = standardize_tokens(tok_cf, [tok_ce])

    y_cf = np.stack([p["cspb_fit_sym_rate"], p["cspb_fit_cfo"], p["cspb_fit_rolloff"], p["cspb_fit_snr_db"]], axis=1)
    y_ce = np.stack([p["cspb_eval_sym_rate"], p["cspb_eval_cfo"], p["cspb_eval_rolloff"], p["cspb_eval_snr_db"]], axis=1)
    ym = y_cf.mean(axis=0)
    ys = np.maximum(y_cf.std(axis=0), 1e-6)
    y_cf_z = ((y_cf - ym) / ys).astype(np.float32)

    torch.manual_seed(20261206)
    g = torch.Generator().manual_seed(20261206)
    reg_cspb = ContinuousParamRegressor(4).to(device)
    opt_c = torch.optim.AdamW(reg_cspb.parameters(), lr=1.2e-3, weight_decay=0.01)
    xcf_t = torch.from_numpy(cf_n).to(device)
    rcf_t = torch.from_numpy(rs_cf).to(device)
    ycf_t = torch.from_numpy(y_cf_z).to(device)
    rv_t = torch.from_numpy(p["cspb_fit_rolloff_valid"].astype(np.float32)).to(device)

    for _ep in range(30):
        reg_cspb.train()
        for bi in torch.randperm(nf_c, generator=g).split(128):
            jj = bi.to(device)
            pr = reg_cspb(xcf_t[jj], rcf_t[jj])
            l_mat = F.smooth_l1_loss(pr, ycf_t[jj], beta=0.5, reduction="none")
            w_mat = torch.ones_like(l_mat)
            w_mat[:, 2] = rv_t[jj]
            loss = (l_mat * w_mat).sum() / torch.clamp(w_mat.sum(), min=1.0)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            opt_c.step()

    reg_cspb.eval()
    with torch.no_grad():
        pr_ce = reg_cspb(torch.from_numpy(ce_n).to(device), torch.from_numpy(rs_ce).to(device)).cpu().numpy() * ys + ym

    sym_r2, sym_mae = r2_and_mae(y_ce[:, 0], pr_ce[:, 0])
    cfo_r2, cfo_mae = r2_and_mae(y_ce[:, 1], pr_ce[:, 1])
    rv_ev = p["cspb_eval_rolloff_valid"] == 1
    rol_r2, rol_mae = r2_and_mae(y_ce[rv_ev, 2], pr_ce[rv_ev, 2])
    snr_r2, snr_mae = r2_and_mae(y_ce[:, 3], pr_ce[:, 3])

    # --- Task 3B & Task 4: Wideband Off-Center Parameter Regression + Module-4 Deterministic DSP Recovery Bridge ---
    nf_b, ne_b = len(p["bridge_fit_cor_iq"]), len(p["bridge_eval_cor_iq"])
    tok_bf, rs_bf = extract_tokens_and_cond(
        net, spec, p["bridge_fit_cor_iq"], p["bridge_fit_fs_hz"], p["bridge_fit_fs_known"], p["bridge_fit_len"], p["bridge_fit_rms"], device
    )
    tok_be, rs_be = extract_tokens_and_cond(
        net, spec, p["bridge_eval_cor_iq"], p["bridge_eval_fs_hz"], p["bridge_eval_fs_known"], p["bridge_eval_len"], p["bridge_eval_rms"], device
    )
    bf_n, [be_n], _, _ = standardize_tokens(tok_bf, [tok_be])
    y_bf = np.stack([p["bridge_fit_fc_norm"], p["bridge_fit_bw_norm"]], axis=1)
    y_be = np.stack([p["bridge_eval_fc_norm"], p["bridge_eval_bw_norm"]], axis=1)
    bm = y_bf.mean(axis=0)
    bs = np.maximum(y_bf.std(axis=0), 1e-6)

    torch.manual_seed(20261207)
    gb = torch.Generator().manual_seed(20261207)
    reg_br = ContinuousParamRegressor(2).to(device)
    opt_b = torch.optim.AdamW(reg_br.parameters(), lr=1.2e-3, weight_decay=0.01)
    xbf_t = torch.from_numpy(bf_n).to(device)
    rbf_t = torch.from_numpy(rs_bf).to(device)
    ybf_t = torch.from_numpy(((y_bf - bm) / bs).astype(np.float32)).to(device)

    for _ep in range(30):
        reg_br.train()
        for bi in torch.randperm(nf_b, generator=gb).split(128):
            jj = bi.to(device)
            loss = F.smooth_l1_loss(reg_br(xbf_t[jj], rbf_t[jj]), ybf_t[jj], beta=0.25)
            opt_b.zero_grad(set_to_none=True)
            loss.backward()
            opt_b.step()

    reg_br.eval()
    with torch.no_grad():
        pr_be = reg_br(torch.from_numpy(be_n).to(device), torch.from_numpy(rs_be).to(device)).cpu().numpy() * bs + bm

    fc_hat = np.clip(pr_be[:, 0], -0.25, 0.25)
    bw_hat = np.clip(pr_be[:, 1], 0.03, 0.46)
    br_fc_r2, br_fc_mae = r2_and_mae(y_be[:, 0], fc_hat)
    br_bw_r2, br_bw_mae = r2_and_mae(y_be[:, 1], bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - y_be[:, 0]) * p["bridge_eval_fs_hz"]) / 1e3)

    # Run Module-4 Zero-Parameter Deterministic DSP Recovery Bridge!
    cor_eval = p["bridge_eval_cor_iq"]
    ref_eval = p["bridge_eval_ref_iq"]
    s_hat_pred = deterministic_dsp_recovery_bridge(cor_eval, fc_hat, bw_hat)
    s_hat_orac = deterministic_dsp_recovery_bridge(cor_eval, y_be[:, 0], y_be[:, 1])

    rho_before, evm_before, snr_before = measure_waveform_recovery(cor_eval, ref_eval)
    rho_pred, evm_pred, snr_pred = measure_waveform_recovery(s_hat_pred, ref_eval)
    rho_orac, evm_orac, snr_orac = measure_waveform_recovery(s_hat_orac, ref_eval)

    # Closed-Loop Thinking Interface Verification: re-encode recovered s_hat_pred through Frozen Module 1 -> Frozen Task-1 Head!
    probe_t1, t1_mu, t1_sd = t1_bundle[0], t1_bundle[1], t1_bundle[2]
    tok_ref_cl, _ = extract_tokens_and_cond(
        net, spec, ref_eval, p["bridge_eval_fs_hz"], p["bridge_eval_fs_known"], p["bridge_eval_len"], p["bridge_eval_rms"], device
    )
    tok_rec_cl, _ = extract_tokens_and_cond(
        net, spec, s_hat_pred, p["bridge_eval_fs_hz"], p["bridge_eval_fs_known"], p["bridge_eval_len"], p["bridge_eval_rms"], device
    )
    with torch.no_grad():
        _, pf_ref_cl, _ = probe_t1(torch.from_numpy((tok_ref_cl - t1_mu) / t1_sd).to(device))
        _, pf_cor_cl, _ = probe_t1(torch.from_numpy((tok_be - t1_mu) / t1_sd).to(device))
        _, pf_rec_cl, _ = probe_t1(torch.from_numpy((tok_rec_cl - t1_mu) / t1_sd).to(device))
    ref_fam_pseudo = pf_ref_cl.argmax(dim=1).cpu().numpy()
    cl_agree_before = 100.0 * float(np.mean(pf_cor_cl.argmax(1).cpu().numpy() == ref_fam_pseudo))
    cl_agree_after = 100.0 * float(np.mean(pf_rec_cl.argmax(1).cpu().numpy() == ref_fam_pseudo))

    # Save 6 representative recovered waveforms for visual figures!
    np.savez_compressed(
        out_dir / "task4_bridge_examples.npz",
        cor_iq=cor_eval[:6],
        ref_iq=ref_eval[:6],
        rec_iq=s_hat_pred[:6],
        fc_true=y_be[:6, 0],
        fc_hat=fc_hat[:6],
        bw_true=y_be[:6, 1],
        bw_hat=bw_hat[:6],
        fs_hz=p["bridge_eval_fs_hz"][:6],
    )

    return {
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T4_corr_before": round(rho_before, 4),
        "T4_corr_after_bridge": round(rho_pred, 4),
        "T4_corr_oracle_bridge": round(rho_orac, 4),
        "T4_evm_before_pct": round(evm_before, 2),
        "T4_evm_after_bridge_pct": round(evm_pred, 2),
        "T4_snr_gain_db": round(snr_pred - snr_before, 2),
        "T4_closedloop_consistency_before_pct": round(cl_agree_before, 2),
        "T4_closedloop_consistency_after_pct": round(cl_agree_after, 2),
    }


# ==============================================================================
# Task 5: 5-Way Constrained-Observation Identifiability & Collision Adjudication
# ==============================================================================
class AdjudicationHead(nn.Module):
    def __init__(self, n_states: int = 5):
        super().__init__()
        self.backbone = TemporalProjectorBackbone(256)
        self.cond_proj = nn.Sequential(nn.Linear(512, 64), nn.LayerNorm(64), nn.GELU())
        self.cls = nn.Sequential(nn.Linear(320, 128), nn.GELU(), nn.Linear(128, n_states))

    def forward(self, h_btd: torch.Tensor, r_bd: torch.Tensor) -> torch.Tensor:
        return self.cls(torch.cat((self.backbone(h_btd), self.cond_proj(r_bd)), dim=1))


def eval_task5_adjudication(net, spec: Dict, vp_dir: Path, out_dir: Path, t1_bundle, device: torch.device) -> Dict:
    d = np.load(vp_dir / "task5_adjudication_panel.npz", allow_pickle=False)
    tok_all, rs_all = extract_tokens_and_cond(
        net, spec, d["iq"], d["fs_eff_hz"], d["fs_known"], d["clean_len"], d["pre_rms"], device
    )
    role = d["role"]
    y = d["label"]
    fit_ix = np.flatnonzero(role == 0)
    ev_ix = np.flatnonzero(role == 1)

    fit_tok_n, [ev_tok_n], _, _ = standardize_tokens(tok_all[fit_ix], [tok_all[ev_ix]])
    r_mu = rs_all[fit_ix].mean(axis=0, keepdims=True)
    r_sd = np.maximum(rs_all[fit_ix].std(axis=0, keepdims=True), 1e-5)
    fit_rs_n = (rs_all[fit_ix] - r_mu) / r_sd
    ev_rs_n = (rs_all[ev_ix] - r_mu) / r_sd

    torch.manual_seed(20261208)
    g = torch.Generator().manual_seed(20261208)
    head = AdjudicationHead(5).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.2e-3, weight_decay=0.01)
    xf_t = torch.from_numpy(fit_tok_n).to(device)
    rf_t = torch.from_numpy(fit_rs_n).to(device)
    yf_t = torch.as_tensor(y[fit_ix], device=device)

    for _ep in range(25):
        head.train()
        for bi in torch.randperm(len(xf_t), generator=g).split(128):
            jj = bi.to(device)
            loss = F.cross_entropy(head(xf_t[jj], rf_t[jj]), yf_t[jj])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    head.eval()
    with torch.no_grad():
        logits = head(torch.from_numpy(ev_tok_n).to(device), torch.from_numpy(ev_rs_n).to(device))
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    y_ev = y[ev_ix]
    acc5 = 100.0 * float(np.mean(preds == y_ev))
    mf1 = 100.0 * macro_f1_score(y_ev, preds, 5)

    # Real hardware coexistence collision detection ROC-AUC (Class 3 vs Clean Signal Classes 0/2)
    coll_sub = np.isin(y_ev, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y_ev[coll_sub] == 3).astype(np.int64), probs[coll_sub, 3])

    # Missing-clock identifiability recall (Class 2 vs Class 0)
    clk_sub = np.isin(y_ev, [0, 2])
    clk_acc = 100.0 * float(np.mean(preds[clk_sub] == y_ev[clk_sub]))

    # Selective Hierarchy Deferral Gain on Task-1 Single-Carrier Evaluation:
    # When order confidence < 0.55 (ambiguous low-SNR), defer fine-order claim to Level-2 Family claim!
    _, _, _, pr_fam, ev_fam, pr_ord, ev_ord, prob_ord_max, ev_snr, ev_sch = t1_bundle
    sc_mask = ev_sch == 0
    forced_fine_acc = 100.0 * float(np.mean((pr_fam[sc_mask] == ev_fam[sc_mask]) & (pr_ord[sc_mask] == ev_ord[sc_mask])))
    defer = prob_ord_max[sc_mask] < 0.55
    selective_hier_acc = 100.0 * float(
        np.mean(
            np.where(
                defer,
                pr_fam[sc_mask] == ev_fam[sc_mask],
                (pr_fam[sc_mask] == ev_fam[sc_mask]) & (pr_ord[sc_mask] == ev_ord[sc_mask]),
            )
        )
    )

    np.savez_compressed(out_dir / "task5_confusion_and_probs.npz", y_true=y_ev, y_pred=preds, probs=probs)

    return {
        "T5_adjudication_5way_acc_pct": round(acc5, 2),
        "T5_adjudication_5way_macro_f1_pct": round(mf1, 2),
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_real_collision_eer_pct": round(coll_eer, 2),
        "T5_clock_identifiability_acc_pct": round(clk_acc, 2),
        "T5_forced_fine_order_acc_pct": round(forced_fine_acc, 2),
        "T5_selective_hierarchy_acc_pct": round(selective_hier_acc, 2),
        "T5_selective_gain_pp": round(selective_hier_acc - forced_fine_acc, 2),
    }


def evaluate_model_5tasks(run_dir: Path, model_tag: str, gpu_id: int = 0) -> Dict:
    t0 = time.perf_counter()
    out_dir = run_dir / "eval_5tasks" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "five_tasks_summary.json"
    if summary_p.is_file():
        print(f"[SKIP] 5-Task evaluation already completed for {model_tag}", flush=True)
        return json.loads(summary_p.read_text(encoding="utf-8"))

    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    spec = resolve_model_spec(run_dir, model_tag)
    print(f"\n=== [5-Task Suite] Evaluating {model_tag} on {device} ===", flush=True)
    net, sha_before = load_frozen_encoder(spec, device)
    vp_dir = run_dir / "val_panels"

    r1, t1_bundle = eval_task1_hierarchy(net, spec, vp_dir, device)
    r2 = eval_task2_rff(net, spec, vp_dir, device)
    r34 = eval_task3_and_4(net, spec, vp_dir, out_dir, t1_bundle, device)
    r5 = eval_task5_adjudication(net, spec, vp_dir, out_dir, t1_bundle, device)

    sha_after = encoder_tensor_sha256(net)
    assert sha_after == sha_before, f"FROZEN VIOLATION on {model_tag}!"

    merged = {
        "model": model_tag,
        **r1,
        **r2,
        **r34,
        **r5,
        "frozen_encoder_sha256": sha_after,
        "base_encoder_updates": 0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(summary_p, merged)
    print(f"  -> [{model_tag}] 5-Task Suite DONE in {merged['wall_seconds']:.1f}s!", flush=True)
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    for m in args.models:
        evaluate_model_5tasks(run_dir, m, gpu_id=args.gpu)

    # Refresh merged CSV table across all completed models
    order = ("F0", "v2_B_16384", "v2_D_16384", "v3_FINAL_53796", "P0_42", "C1_16384", "C2_16384", "C3_16384")
    rows = []
    for m in order:
        sp = run_dir / "eval_5tasks" / m / "five_tasks_summary.json"
        if sp.is_file():
            rows.append(json.loads(sp.read_text(encoding="utf-8")))
    if rows:
        atomic_csv(run_dir / "tables/five_tasks_frozen_comparison.csv", rows)


if __name__ == "__main__":
    main()
