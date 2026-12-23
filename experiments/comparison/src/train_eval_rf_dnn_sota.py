"""Supervised & Metric-Learning Domain-Specific Physical-Layer DNN SOTA Baselines.
Strict train/eval isolation on locked RadioThink val_panels (zero unseen-order
or unseen-emitter leakage). Supports:
  - Modulation / Parameter / Coexistence SOTA (Tasks 1, 3, 4, 5):
      ResNet18_1D, MCLDNN (Xu et al. WCL 2020), PET_CGDNN (Zhang et al. CommL 2021)
  - RF Fingerprinting SOTA (Task 2):
      SpectrogramCNN_CosFace (Shen et al. INFOCOM 2021), ResNet1D_CosFace
"""
import argparse
import math
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ext_common import (
    BAYES_THRESHOLD,
    ORDER_BINS,
    VP_DIR,
    apply_group_derotation_filter,
    atomic_json,
    binary_roc_auc_and_eer,
    eval_a1_open_set,
    evaluate_task1_arrays,
    macro_f1_score,
    measure_quasi_demod_recovery,
    r2_and_mae,
    safe_acc,
    sample_pairs,
)


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def norm_cond_4d(fs_hz: np.ndarray, fs_known: np.ndarray, clen: np.ndarray, rms: np.ndarray) -> np.ndarray:
    c0 = np.where(fs_known > 0, np.log10(np.maximum(fs_hz, 1.0)) / 9.0, 0.0)
    c1 = fs_known.astype(np.float32)
    c2 = np.log10(np.maximum(clen, 1.0)) / 5.0
    c3 = np.log10(np.maximum(rms, 1e-6)) / 3.0
    return np.stack([c0, c1, c2, c3], axis=1).astype(np.float32)


def znorm_iq(iq: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(iq[:, 0] ** 2 + iq[:, 1] ** 2, axis=1, keepdims=True))[:, None, :]
    return (iq / np.maximum(rms, 1e-6)).astype(np.float32)


# ==============================================================================
# Classic Physical-Layer Architectures (Tasks 1, 3, 4, 5)
# ==============================================================================
class ResBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, 5, stride=stride, padding=2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 5, stride=1, padding=2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.short = (
            nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
            if (stride != 1 or c_in != c_out)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.short(x))


class ResNet18_1DBackbone(nn.Module):
    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.layer1 = nn.Sequential(ResBlock1D(64, 64, 1), ResBlock1D(64, 64, 1))
        self.layer2 = nn.Sequential(ResBlock1D(64, 128, 2), ResBlock1D(128, 128, 1))
        self.layer3 = nn.Sequential(ResBlock1D(128, 256, 2), ResBlock1D(256, 256, 1))
        self.layer4 = nn.Sequential(ResBlock1D(256, 512, 2), ResBlock1D(512, 512, 1))
        self.proj = nn.Linear(512 + 4, feat_dim)
        self.feat_dim = feat_dim

    def forward(self, iq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.stem(iq)
        h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
        pooled = torch.cat([h.mean(dim=-1)], dim=-1)
        return F.gelu(self.proj(torch.cat([pooled, cond], dim=-1)))


class MCLDNNBackbone(nn.Module):
    """Xu et al., IEEE WCL 2020: Multi-Channel Learning DNN."""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.conv_i = nn.Sequential(nn.Conv1d(1, 50, 7, stride=2, padding=3), nn.BatchNorm1d(50), nn.GELU())
        self.conv_q = nn.Sequential(nn.Conv1d(1, 50, 7, stride=2, padding=3), nn.BatchNorm1d(50), nn.GELU())
        self.conv_iq = nn.Sequential(nn.Conv2d(1, 50, (2, 7), stride=(1, 2), padding=(0, 3)), nn.BatchNorm2d(50), nn.GELU())
        self.conv1d_mix = nn.Sequential(
            nn.Conv1d(100, 100, 5, stride=2, padding=2),
            nn.BatchNorm1d(100),
            nn.GELU(),
            nn.Conv1d(100, 128, 5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(128, 128, num_layers=2, batch_first=True)
        self.proj = nn.Linear(128 + 4, feat_dim)
        self.feat_dim = feat_dim

    def forward(self, iq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        hi = self.conv_i(iq[:, 0:1, :])
        hq = self.conv_q(iq[:, 1:2, :])
        hiq = self.conv_iq(iq.unsqueeze(1)).squeeze(2)
        h_stack = torch.cat([0.5 * (hi + hq), hiq], dim=1)
        h = self.conv1d_mix(h_stack).transpose(1, 2)
        seq, _ = self.lstm(h)
        pooled = seq.mean(dim=1)
        return F.gelu(self.proj(torch.cat([pooled, cond], dim=-1)))


class PET_CGDNNBackbone(nn.Module):
    """Zhang et al., IEEE CommL 2021: Phase-Estimation-Transformation CNN-GRU."""

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.pet = nn.Sequential(
            nn.Conv1d(2, 32, 7, stride=4, padding=3),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(32 * 16, 64),
            nn.GELU(),
            nn.Linear(64, 2),
        )
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, (2, 8), stride=(1, 2), padding=(0, 3)),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, (1, 5), stride=(1, 2), padding=(0, 2)),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d((1, 4)),
        )
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True)
        self.proj = nn.Linear(128 + 4, feat_dim)
        self.feat_dim = feat_dim

    def forward(self, iq: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        ab = self.pet(iq)
        L = iq.shape[-1]
        t = torch.linspace(-1.0, 1.0, L, device=iq.device, dtype=iq.dtype).unsqueeze(0)
        theta = ab[:, 0:1] * math.pi * t + ab[:, 1:2] * math.pi
        c, s = torch.cos(theta), torch.sin(theta)
        i_rot = iq[:, 0] * c - iq[:, 1] * s
        q_rot = iq[:, 0] * s + iq[:, 1] * c
        iq_t = torch.stack([i_rot, q_rot], dim=1)
        h = self.cnn(iq_t.unsqueeze(1)).squeeze(2).transpose(1, 2)
        seq, _ = self.gru(h)
        pooled = seq.mean(dim=1)
        return F.gelu(self.proj(torch.cat([pooled, cond], dim=-1)))


def make_backbone(name: str, feat_dim: int = 256) -> nn.Module:
    if name == "ResNet18_1D":
        return ResNet18_1DBackbone(feat_dim)
    if name == "MCLDNN":
        return MCLDNNBackbone(feat_dim)
    if name == "PET_CGDNN":
        return PET_CGDNNBackbone(feat_dim)
    raise ValueError(f"Unknown arch: {name}")


class Task1HierHead(nn.Module):
    def __init__(self, arch: str, n_ord: int):
        super().__init__()
        self.bb = make_backbone(arch, 256)
        self.h_sch = nn.Linear(256, 4)
        self.h_fam = nn.Linear(256, 10)
        self.h_ord = nn.Linear(256, n_ord)

    def forward(self, iq, cond):
        f = self.bb(iq, cond)
        return self.h_sch(f), self.h_fam(f), self.h_ord(f)


class RegHead(nn.Module):
    def __init__(self, arch: str, out_dim: int):
        super().__init__()
        self.bb = make_backbone(arch, 256)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, out_dim))

    def forward(self, iq, cond):
        return self.head(self.bb(iq, cond))


class ClsHead(nn.Module):
    def __init__(self, arch: str, n_cls: int):
        super().__init__()
        self.bb = make_backbone(arch, 256)
        self.head = nn.Linear(256, n_cls)

    def forward(self, iq, cond):
        return self.head(self.bb(iq, cond))


# ==============================================================================
# Task 2 RF Fingerprinting SOTA (Shen et al. INFOCOM 2021 Spectrogram-CNN + CosFace)
# ==============================================================================
class CosFaceLayer(nn.Module):
    def __init__(self, in_dim: int, n_cls: int, scale: float = 18.0, margin: float = 0.20):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, in_dim) * 0.02)
        self.scale = scale
        self.margin = margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor = None) -> torch.Tensor:
        w_n = F.normalize(self.W, dim=-1)
        cos = emb @ w_n.t()
        if labels is None:
            return cos * self.scale
        oh = F.one_hot(labels, num_classes=cos.shape[1]).to(cos.dtype)
        return (cos - oh * self.margin) * self.scale


class SpectrogramCNNCosFace(nn.Module):
    """Shen et al. (INFOCOM 2021) STFT Channel-Independent Spectrogram ResNet + CosFace."""

    def __init__(self, n_cls: int, emb_dim: int = 128, scale: float = 18.0, margin: float = 0.20):
        super().__init__()
        self.register_buffer("hann", torch.hann_window(128), persistent=False)
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc = nn.Linear(256, emb_dim)
        self.head = CosFaceLayer(emb_dim, n_cls, scale=scale, margin=margin)

    def encode(self, iq: torch.Tensor) -> torch.Tensor:
        z = torch.complex(iq[:, 0], iq[:, 1])
        st = torch.stft(z, n_fft=128, hop_length=32, window=self.hann.to(iq.device), return_complex=True)
        mag = torch.log1p(torch.abs(torch.fft.fftshift(st, dim=1))).unsqueeze(1)
        return F.normalize(self.fc(self.net(mag)), dim=-1)

    def forward(self, iq: torch.Tensor, labels: torch.Tensor = None):
        emb = self.encode(iq)
        return self.head(emb, labels), emb


class ResNet1DCosFace(nn.Module):
    def __init__(self, n_cls: int, emb_dim: int = 128, scale: float = 18.0, margin: float = 0.20):
        super().__init__()
        self.bb = ResNet18_1DBackbone(feat_dim=256)
        self.fc = nn.Linear(256, emb_dim)
        self.head = CosFaceLayer(emb_dim, n_cls, scale=scale, margin=margin)

    def encode(self, iq: torch.Tensor) -> torch.Tensor:
        cond = torch.zeros((len(iq), 4), device=iq.device, dtype=iq.dtype)
        return F.normalize(self.fc(self.bb(iq, cond)), dim=-1)

    def forward(self, iq: torch.Tensor, labels: torch.Tensor = None):
        emb = self.encode(iq)
        return self.head(emb, labels), emb


class Zoom4Wrapper(nn.Module):
    """4-window temporal mean pooling wrapper on top of base 1-window RFF encoder."""

    def __init__(self, base: nn.Module, n_cls: int, emb_dim: int = 128):
        super().__init__()
        self.base = base
        self.head = CosFaceLayer(emb_dim, n_cls, scale=16.0, margin=0.18)

    def encode(self, iq4: torch.Tensor) -> torch.Tensor:
        b, s, c, l = iq4.shape
        embs = self.base.encode(iq4.reshape(b * s, c, l)).reshape(b, s, -1)
        return F.normalize(embs.mean(dim=1), dim=-1)

    def forward(self, iq4: torch.Tensor, labels: torch.Tensor = None):
        emb = self.encode(iq4)
        return self.head(emb, labels), emb


# ==============================================================================
# Training & Evaluation Loops
# ==============================================================================
def run_amc_param_t5(arch: str, out_dir: Path, dev: torch.device, smoke: bool) -> Dict:
    t0 = time.perf_counter()
    ep_t1 = 2 if smoke else 28
    ep_reg = 2 if smoke else 36
    ep_t5 = 2 if smoke else 30

    # 1. Task 1 (strictly fit on (role==0) & (held_out_order==0))
    with np.load(VP_DIR / "task1_hierarchy_panel.npz", allow_pickle=False) as d1:
        fit1 = np.flatnonzero((d1["role"] == 0) & (d1["held_out_order"] == 0))
        ev1 = np.flatnonzero(d1["role"] == 1)
        if smoke:
            fit1, ev1 = fit1[::40], ev1[::20]
        iq_tr = znorm_iq(d1["iq"][fit1])
        c_tr = norm_cond_4d(d1["fs_eff_hz"][fit1], d1["fs_known"][fit1], d1["clean_len"][fit1], d1["pre_rms"][fit1])
        sch_tr, fam_tr = d1["scheme_id"][fit1], d1["family_id"][fit1]
        ord_map = {v: i for i, v in enumerate(ORDER_BINS)}
        ord_tr = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][fit1]], dtype=np.int64)

        iq_ev = znorm_iq(d1["iq"][ev1])
        c_ev = norm_cond_4d(d1["fs_eff_hz"][ev1], d1["fs_known"][ev1], d1["clean_len"][ev1], d1["pre_rms"][ev1])
        ev_sch, ev_fam = d1["scheme_id"][ev1], d1["family_id"][ev1]
        ev_ord = np.array([ord_map.get(int(v), 0) for v in d1["order_val"][ev1]], dtype=np.int64)
        ev_snr, ev_held = d1["snr_db"][ev1], d1["held_out_order"][ev1]

    m1 = Task1HierHead(arch, len(ORDER_BINS)).to(dev)
    opt = torch.optim.AdamW(m1.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_t1)
    dl = DataLoader(TensorDataset(torch.from_numpy(iq_tr), torch.from_numpy(c_tr), torch.from_numpy(sch_tr), torch.from_numpy(fam_tr), torch.from_numpy(ord_tr)), batch_size=256, shuffle=True)
    m1.train()
    for _ in range(ep_t1):
        for bx, bc, bs, bf, bo in dl:
            bx, bc, bs, bf, bo = bx.to(dev), bc.to(dev), bs.to(dev), bf.to(dev), bo.to(dev)
            os_l, of_l, oo_l = m1(bx, bc)
            loss = F.cross_entropy(os_l, bs) + F.cross_entropy(of_l, bf) + F.cross_entropy(oo_l, bo)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch_lr.step()

    def _infer_t1(iq_a, c_a):
        m1.eval()
        ps, pf, po, pmax = [], [], [], []
        t_inf0 = time.perf_counter()
        with torch.no_grad():
            for i in range(0, len(iq_a), 256):
                bx = torch.from_numpy(iq_a[i : i + 256]).to(dev)
                bc = torch.from_numpy(c_a[i : i + 256]).to(dev)
                os_l, of_l, oo_l = m1(bx, bc)
                ps.append(os_l.argmax(1).cpu().numpy())
                pf.append(of_l.argmax(1).cpu().numpy())
                po_p = F.softmax(oo_l, dim=-1)
                pmax.append(po_p.max(1).values.cpu().numpy())
                po.append(oo_l.argmax(1).cpu().numpy())
        lat = round(1000.0 * (time.perf_counter() - t_inf0) / max(len(iq_a), 1), 3)
        return np.concatenate(ps), np.concatenate(pf), np.concatenate(po), np.concatenate(pmax), lat

    pr_sch, pr_fam, pr_ord, pr_omax, lat_t1 = _infer_t1(iq_ev, c_ev)
    # Softmax-confidence selective abstention baseline using exact Bayes threshold (0.6211)
    pr_defer = pr_omax < BAYES_THRESHOLD
    _, pr_fam_mm, _, _, _ = _infer_t1(np.roll(iq_ev, 7 if smoke else 317, axis=0), c_ev)
    t1_metrics, t1_curves = evaluate_task1_arrays(pr_sch, pr_fam, pr_ord, pr_defer, pr_fam_mm, ev_sch, ev_fam, ev_ord, ev_snr, ev_held)

    # 2. Task 3A (CSPB Parameters)
    with np.load(VP_DIR / "task3_4_param_recovery_panel.npz", allow_pickle=False) as p34:
        nc_tr = 512 if smoke else len(p34["cspb_fit_iq"])
        nc_ev = 128 if smoke else len(p34["cspb_eval_iq"])
        iq_c_tr = znorm_iq(p34["cspb_fit_iq"][:nc_tr])
        c_c_tr = norm_cond_4d(np.zeros(nc_tr), np.zeros(nc_tr), np.full(nc_tr, 32768.0), p34["cspb_fit_rms"][:nc_tr])
        y_c_tr = np.stack([p34["cspb_fit_sym_rate"][:nc_tr], p34["cspb_fit_cfo"][:nc_tr], p34["cspb_fit_rolloff"][:nc_tr], p34["cspb_fit_snr_db"][:nc_tr]], axis=1).astype(np.float32)
        rv_tr = p34["cspb_fit_rolloff_valid"][:nc_tr].astype(np.float32)

        iq_c_ev = znorm_iq(p34["cspb_eval_iq"][:nc_ev])
        c_c_ev = norm_cond_4d(np.zeros(nc_ev), np.zeros(nc_ev), np.full(nc_ev, 32768.0), p34["cspb_eval_rms"][:nc_ev])
        yt_sym, yt_cfo, yt_rol, rv_ev, yt_snr = (
            p34["cspb_eval_sym_rate"][:nc_ev],
            p34["cspb_eval_cfo"][:nc_ev],
            p34["cspb_eval_rolloff"][:nc_ev],
            p34["cspb_eval_rolloff_valid"][:nc_ev] == 1,
            p34["cspb_eval_snr_db"][:nc_ev],
        )

        nb_tr = 256 if smoke else len(p34["bridge_fit_cor_iq"])
        nb_ev = 128 if smoke else len(p34["bridge_eval_cor_iq"])
        cor_tr_raw = p34["bridge_fit_cor_iq"][:nb_tr]
        iq_b_tr = znorm_iq(cor_tr_raw)
        c_b_tr = norm_cond_4d(p34["bridge_fit_fs_hz"][:nb_tr], p34["bridge_fit_fs_known"][:nb_tr], p34["bridge_fit_len"][:nb_tr], p34["bridge_fit_rms"][:nb_tr])
        y_b_tr = np.stack([p34["bridge_fit_fc_norm"][:nb_tr], p34["bridge_fit_bw_norm"][:nb_tr]], axis=1).astype(np.float32)

        cor_ev_raw = p34["bridge_eval_cor_iq"][:nb_ev]
        ref_ev_raw = p34["bridge_eval_ref_iq"][:nb_ev]
        iq_b_ev = znorm_iq(cor_ev_raw)
        c_b_ev = norm_cond_4d(p34["bridge_eval_fs_hz"][:nb_ev], p34["bridge_eval_fs_known"][:nb_ev], p34["bridge_eval_len"][:nb_ev], p34["bridge_eval_rms"][:nb_ev])
        fs_b_ev = p34["bridge_eval_fs_hz"][:nb_ev]
        yt_fc, yt_bw = p34["bridge_eval_fc_norm"][:nb_ev], p34["bridge_eval_bw_norm"][:nb_ev]

    ym_c = y_c_tr.mean(0, keepdims=True)
    ys_c = np.maximum(y_c_tr.std(0, keepdims=True), 1e-6)
    yc_n = ((y_c_tr - ym_c) / ys_c).astype(np.float32)
    m3a = RegHead(arch, 4).to(dev)
    opt3a = torch.optim.AdamW(m3a.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch3a = torch.optim.lr_scheduler.CosineAnnealingLR(opt3a, T_max=ep_reg)
    dl3a = DataLoader(TensorDataset(torch.from_numpy(iq_c_tr), torch.from_numpy(c_c_tr), torch.from_numpy(yc_n), torch.from_numpy(rv_tr)), batch_size=128, shuffle=True)
    m3a.train()
    for _ in range(ep_reg):
        for bx, bc, by, brv in dl3a:
            bx, bc, by, brv = bx.to(dev), bc.to(dev), by.to(dev), brv.to(dev)
            pr = m3a(bx, bc)
            w = torch.ones_like(by)
            w[:, 2] = brv
            loss = (F.smooth_l1_loss(pr, by, reduction="none") * w).mean()
            opt3a.zero_grad()
            loss.backward()
            opt3a.step()
        sch3a.step()

    m3a.eval()
    t30 = time.perf_counter()
    preds_c = []
    with torch.no_grad():
        for i in range(0, len(iq_c_ev), 256):
            pr = m3a(torch.from_numpy(iq_c_ev[i : i + 256]).to(dev), torch.from_numpy(c_c_ev[i : i + 256]).to(dev)).cpu().numpy()
            preds_c.append(pr * ys_c + ym_c)
    lat_t3a = round(1000.0 * (time.perf_counter() - t30) / max(len(iq_c_ev), 1), 3)
    pc = np.concatenate(preds_c)
    sym_r2, sym_mae = r2_and_mae(yt_sym, pc[:, 0])
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, pc[:, 1])
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv_ev], pc[rv_ev, 2]) if np.any(rv_ev) else (0.0, 0.0)
    snr_r2, snr_mae = r2_and_mae(yt_snr, pc[:, 3])

    # 3. Task 3B + 4 (Off-Center Bridge)
    ym_b = y_b_tr.mean(0, keepdims=True)
    ys_b = np.maximum(y_b_tr.std(0, keepdims=True), 1e-6)
    yb_n = ((y_b_tr - ym_b) / ys_b).astype(np.float32)
    m3b = RegHead(arch, 2).to(dev)
    opt3b = torch.optim.AdamW(m3b.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch3b = torch.optim.lr_scheduler.CosineAnnealingLR(opt3b, T_max=ep_reg)
    dl3b = DataLoader(TensorDataset(torch.from_numpy(iq_b_tr), torch.from_numpy(c_b_tr), torch.from_numpy(yb_n)), batch_size=128, shuffle=True)
    m3b.train()
    for _ in range(ep_reg):
        for bx, bc, by in dl3b:
            loss = F.smooth_l1_loss(m3b(bx.to(dev), bc.to(dev)), by.to(dev))
            opt3b.zero_grad()
            loss.backward()
            opt3b.step()
        sch3b.step()

    m3b.eval()
    t40 = time.perf_counter()
    preds_b = []
    with torch.no_grad():
        for i in range(0, len(iq_b_ev), 256):
            pr = m3b(torch.from_numpy(iq_b_ev[i : i + 256]).to(dev), torch.from_numpy(c_b_ev[i : i + 256]).to(dev)).cpu().numpy()
            preds_b.append(pr * ys_b + ym_b)
    pb = np.concatenate(preds_b)
    fc_hat = np.clip(pb[:, 0], -0.25, 0.25)
    bw_hat = np.clip(pb[:, 1], 0.03, 0.46)
    s_hat = apply_group_derotation_filter(cor_ev_raw, fc_hat, bw_hat)
    lat_t4 = round(1000.0 * (time.perf_counter() - t40) / max(len(iq_b_ev), 1), 3)

    br_fc_r2, br_fc_mae = r2_and_mae(yt_fc, fc_hat)
    br_bw_r2, _ = r2_and_mae(yt_bw, bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - yt_fc) * fs_b_ev) / 1e3)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_ev_raw, ref_ev_raw, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat, ref_ev_raw, block_len=64)

    # 4. Task 5 (5-Way Identifiability & Coexistence)
    with np.load(VP_DIR / "task5_adjudication_panel.npz", allow_pickle=False) as d5:
        r0 = np.flatnonzero(d5["role"] == 0)
        r1 = np.flatnonzero(d5["role"] == 1)
        if smoke:
            r0, r1 = r0[::12], r1[::10]
        iq5_tr = znorm_iq(d5["iq"][r0])
        c5_tr = norm_cond_4d(d5["fs_eff_hz"][r0], d5["fs_known"][r0], d5["clean_len"][r0], d5["pre_rms"][r0])
        y5_tr = d5["label"][r0]
        iq5_ev = znorm_iq(d5["iq"][r1])
        c5_ev = norm_cond_4d(d5["fs_eff_hz"][r1], d5["fs_known"][r1], d5["clean_len"][r1], d5["pre_rms"][r1])
        y5_ev = d5["label"][r1]

    m5 = ClsHead(arch, 5).to(dev)
    opt5 = torch.optim.AdamW(m5.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch5 = torch.optim.lr_scheduler.CosineAnnealingLR(opt5, T_max=ep_t5)
    dl5 = DataLoader(TensorDataset(torch.from_numpy(iq5_tr), torch.from_numpy(c5_tr), torch.from_numpy(y5_tr)), batch_size=128, shuffle=True)
    m5.train()
    for _ in range(ep_t5):
        for bx, bc, by in dl5:
            loss = F.cross_entropy(m5(bx.to(dev), bc.to(dev)), by.to(dev))
            opt5.zero_grad()
            loss.backward()
            opt5.step()
        sch5.step()

    m5.eval()
    t50 = time.perf_counter()
    pr5_l = []
    with torch.no_grad():
        for i in range(0, len(iq5_ev), 256):
            pr5_l.append(m5(torch.from_numpy(iq5_ev[i : i + 256]).to(dev), torch.from_numpy(c5_ev[i : i + 256]).to(dev)).argmax(1).cpu().numpy())
    pr5 = np.concatenate(pr5_l)
    lat_t5 = round(1000.0 * (time.perf_counter() - t50) / max(len(iq5_ev), 1), 3)
    coll_sub = np.isin(y5_ev, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y5_ev[coll_sub] == 3).astype(np.int64), (pr5[coll_sub] == 3).astype(np.float64))

    n_params = round(sum(p.numel() for p in m1.parameters()) / 1e6, 2)
    res = {
        "model": arch,
        "trainable_params_millions": n_params,
        **t1_metrics,
        "T1_latency_ms_per_sample": lat_t1,
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_rolloff_MAE": round(rol_mae, 5),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_cspb_snr_MAE_db": round(snr_mae, 3),
        "T3_latency_ms_per_sample": lat_t3a,
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
        "T4_latency_ms_per_sample": lat_t4,
        "T5_adjudication_5way_acc_pct": safe_acc(pr5, y5_ev),
        "T5_adjudication_5way_macro_f1_pct": round(100.0 * macro_f1_score(y5_ev, pr5, 5), 2),
        "T5_real_collision_recall_pct": safe_acc(pr5, y5_ev, y5_ev == 3),
        "T5_thermal_noise_empty_recall_pct": safe_acc(pr5, y5_ev, y5_ev == 4),
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_real_collision_eer_pct": round(coll_eer, 2),
        "T5_clock_identifiability_acc_pct": safe_acc(pr5, y5_ev, np.isin(y5_ev, [0, 2])),
        "T5_latency_ms_per_sample": lat_t5,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / f"{arch}_curves.json", t1_curves)
    atomic_json(out_dir / f"{arch}_summary.json", res)
    print(f"[{arch}] COMPLETE in {res['wall_seconds']}s: {res}", flush=True)
    return res


def _train_rff(model: nn.Module, x_tr: np.ndarray, y_tr: np.ndarray, dev: torch.device, epochs: int, bs: int = 128) -> nn.Module:
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)), batch_size=bs, shuffle=True)
    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            bx, by = bx.to(dev), by.to(dev)
            logits, _ = model(bx, by)
            loss = F.cross_entropy(logits, by)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    return model


@torch.no_grad()
def _eval_rff(model: nn.Module, x: np.ndarray, dev: torch.device, bs: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    lgs, embs = [], []
    for i in range(0, len(x), bs):
        lg, em = model(torch.from_numpy(x[i : i + bs]).to(dev), None)
        lgs.append(lg.cpu().numpy())
        embs.append(em.cpu().numpy())
    return np.concatenate(lgs), np.concatenate(embs)


def run_rff_task2(arch: str, out_dir: Path, dev: torch.device, smoke: bool) -> Dict:
    t0 = time.perf_counter()
    ep = 3 if smoke else 36

    def _build_rff(n_cls: int):
        return SpectrogramCNNCosFace(n_cls) if arch == "SpectrogramCNN_CosFace" else ResNet1DCosFace(n_cls)

    # 1. LoRa 25-device & strictly isolated open-set Dev 21-25 (<20 fit, >=20 eval)
    with np.load(VP_DIR / "task2_lora_rff_panel.npz", allow_pickle=False) as dl:
        fon, fmd, y_lf = znorm_iq(dl["fit_iq_onset"]), znorm_iq(dl["fit_iq_mid"]), dl["fit_device"]
        eon, emd, y_le = znorm_iq(dl["eval_iq_onset"]), znorm_iq(dl["eval_iq_mid"]), dl["eval_device"]
        if smoke:
            fon, fmd, y_lf = fon[::8], fmd[::8], y_lf[::8]
            eon, emd, y_le = eon[::8], emd[::8], y_le[::8]

    m_lon = _train_rff(_build_rff(25), fon, y_lf, dev, ep)
    m_lmd = _train_rff(_build_rff(25), fmd, y_lf, dev, ep)
    lg_on, _ = _eval_rff(m_lon, eon, dev)
    lg_md, _ = _eval_rff(m_lmd, emd, dev)
    lg_fus = 0.6 * lg_on + 0.4 * lg_md
    lora_acc_on = safe_acc(lg_on.argmax(1), y_le)
    lora_acc_md = safe_acc(lg_md.argmax(1), y_le)
    lora_acc_fus = safe_acc(lg_fus.argmax(1), y_le)

    # Open-set strictly Dev 0..19 -> Dev 20..24
    m_of, m_oe = y_lf < 20, y_le >= 20
    m_lo_on = _train_rff(_build_rff(20), fon[m_of], y_lf[m_of], dev, ep)
    m_lo_md = _train_rff(_build_rff(20), fmd[m_of], y_lf[m_of], dev, ep)
    _, eu1 = _eval_rff(m_lo_on, eon[m_oe], dev)
    _, eu2 = _eval_rff(m_lo_md, emd[m_oe], dev)
    eu_l = (eu1 + eu2) / np.maximum(np.linalg.norm(eu1 + eu2, axis=1, keepdims=True), 1e-12)
    y_lp, sc_lp = sample_pairs(eu_l, y_le[m_oe], 4000, seed=20261255)
    lora_u_auc, lora_u_eer = binary_roc_auc_and_eer(y_lp, sc_lp)

    # 2. DroneRFb 1-Window (11 seen + unseen A1) & Zoom4 Burst
    with np.load(VP_DIR / "task2_dronerfb_rff_panel.npz", allow_pickle=False) as db1:
        b1f, y_b1f = znorm_iq(db1["fit_iq"]), db1["fit_label"]
        b1s, y_b1s = znorm_iq(db1["seen_eval_iq"]), db1["seen_eval_label"]
        b1a, s_b1a = znorm_iq(db1["unseen_a1_iq"]), db1["unseen_a1_session"]
        if smoke:
            b1f, y_b1f = b1f[::6], y_b1f[::6]
            b1s, y_b1s = b1s[::4], y_b1s[::4]
            b1a, s_b1a = b1a[::12], s_b1a[::12]

    m_b1 = _train_rff(_build_rff(11), b1f, y_b1f, dev, ep)
    lg_b1s, eb1_s = _eval_rff(m_b1, b1s, dev)
    _, eb1_a = _eval_rff(m_b1, b1a, dev)
    rfb1_acc = safe_acc(lg_b1s.argmax(1), y_b1s)
    rfb1_u_auc, rfb1_u_eer, rfb1_tw_auc, _ = eval_a1_open_set(eb1_a, s_b1a, eb1_s, y_b1s)

    with np.load(VP_DIR / "task2_dronerfb_zoom4_panel.npz", allow_pickle=False) as db4:
        def _zn4(x4):
            a = x4.astype(np.float32)
            rms = np.sqrt(np.mean(a[:, :, 0] ** 2 + a[:, :, 1] ** 2, axis=2, keepdims=True))[:, :, None, :]
            return (a / np.maximum(rms, 1e-6)).astype(np.float32)

        b4f, y_b4f = _zn4(db4["fit_iq4"]), db4["fit_label"]
        b4s, y_b4s = _zn4(db4["seen_eval_iq4"]), db4["seen_eval_label"]
        b4a, s_b4a = _zn4(db4["unseen_a1_iq4"]), db4["unseen_a1_session"]
        if smoke:
            b4f, y_b4f = b4f[::12], y_b4f[::12]
            b4s, y_b4s = b4s[::6], y_b4s[::6]
            b4a, s_b4a = b4a[::12], s_b4a[::12]

    m_b4 = _train_rff(Zoom4Wrapper(_build_rff(11), 11), b4f, y_b4f, dev, ep, bs=64)
    lg_b4s, eb4_s = _eval_rff(m_b4, b4s, dev, bs=64)
    _, eb4_a = _eval_rff(m_b4, b4a, dev, bs=64)
    rfb4_acc = safe_acc(lg_b4s.argmax(1), y_b4s)
    rfb4_u_auc, rfb4_u_eer, rfb4_tw_auc, _ = eval_a1_open_set(eb4_a, s_b4a, eb4_s, y_b4s)

    n_params = round(sum(p.numel() for p in m_b1.parameters()) / 1e6, 2)
    res = {
        "model": arch,
        "trainable_params_millions": n_params,
        "T2_lora_day5_onset_25dev_acc_pct": lora_acc_on,
        "T2_lora_day5_mid_25dev_acc_pct": lora_acc_md,
        "T2_lora_day5_fused_25dev_acc_pct": lora_acc_fus,
        "T2_lora_unseen_dev21_25_auroc": round(lora_u_auc, 4),
        "T2_lora_unseen_dev21_25_eer_pct": round(lora_u_eer, 2),
        "T2_dronerfb_11drone_seen_acc_pct": rfb1_acc,
        "T2_dronerfb_1win_unseen_A1_auroc": round(rfb1_u_auc, 4),
        "T2_dronerfb_1win_unseen_A1_vs_twinA2_auroc": round(rfb1_tw_auc, 4),
        "T2_dronerfb_zoom4_11drone_seen_acc_pct": rfb4_acc,
        "T2_dronerfb_unseen_A1_vs_fleet_auroc": round(rfb4_u_auc, 4),
        "T2_dronerfb_zoom4_unseen_A1_vs_fleet_eer_pct": round(rfb4_u_eer, 2),
        "T2_dronerfb_unseen_A1_vs_twinA2_auroc": round(rfb4_tw_auc, 4),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / f"{arch}_summary.json", res)
    print(f"[{arch}] COMPLETE in {res['wall_seconds']}s: {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["ResNet18_1D", "MCLDNN", "PET_CGDNN", "SpectrogramCNN_CosFace", "ResNet1D_CosFace"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    seed_all(args.seed)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.arch in ("SpectrogramCNN_CosFace", "ResNet1D_CosFace"):
        run_rff_task2(args.arch, out_dir, dev, args.smoke)
    else:
        run_amc_param_t5(args.arch, out_dir, dev, args.smoke)


if __name__ == "__main__":
    main()
