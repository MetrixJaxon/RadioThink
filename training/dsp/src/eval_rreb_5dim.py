"""Official Locked RREB v1 Five-Dimension (E1-E5) + Temporal-CNN (D-E) Frozen Evaluator.

Evaluates any list of frozen models (F0, v2_B_16384, v2_D_16384, v3_FINAL_53796, P0_42, C1_16384, C2_16384, C3_16384)
identically on node09 against locked RREB panels (panel_raw.npy, rml_authorized_raw.npy, amc_panel.npz):
  - E1: Token-to-IQ Ridge Readback NMSE (RML 4096-fit & 6-source shared 1024/src-fit -> 512/src-external)
  - E2: 24 Mathematical Attributes (12 frame + 12 local region) Ridge Score S
  - E3: Paired Signal Transformations (gain, phase, frequency, 16-region local_gain localization hit rate)
  - E4: Representation Geometry (common energy fraction, pooled effective rank, per-source effective rank)
  - E5-Linear: Exact RREB 30-epoch Linear(512, 24) on 352,168 fit -> 4,608 cal (all SNR, 0-30 dB, 10-30 dB)
  - E5-TempCNN: Exact Foundation v3 D-E 30-epoch Temporal CNN on full [128, 512] token sequences (+ time-shuffle check!)
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
from torch import nn
from torch.nn import functional as F
import torch.multiprocessing as mp

from verify_config import (
    F0_ENCODER_PT,
    HistoricalNativeP0Encoder,
    P0_42_PT_NODE09,
    P0_42_SCALE,
    RREB_CACHE_NODE09,
    RREB_MAN,
    SignalEncoderUnified,
    V2_B_16K_PT,
    V2_D_16K_PT,
    V3_FINAL_53K_PT,
    atomic_csv,
    atomic_json,
    encoder_tensor_sha256,
    sha256_file,
)

ATTR_NAMES = (
    "mean_power", "mean_magnitude", "magnitude_std",
    "phase_increment_cos", "phase_increment_sin",
    "lag4_real", "lag4_imag",
    "band_energy_nyquist_neg", "band_energy_neg", "band_energy_pos", "band_energy_nyquist_pos",
    "normalized_fourth_moment",
)
RIDGE_GRID = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0], dtype=np.float64)


def resolve_model_spec(run_dir: Path, model_tag: str) -> Dict:
    presets = {
        "F0": {"path": F0_ENCODER_PT, "kind": "unified", "cond_dim": 2},
        "v2_B_16384": {"path": V2_B_16K_PT, "kind": "unified", "cond_dim": 2},
        "v2_D_16384": {"path": V2_D_16K_PT, "kind": "unified", "cond_dim": 2},
        "v3_FINAL_53796": {"path": V3_FINAL_53K_PT, "kind": "unified", "cond_dim": 2},
        "P0_42": {"path": P0_42_PT_NODE09, "kind": "native_p0", "cond_dim": 0},
        "C1_16384": {"path": run_dir / "experiments/C1/checkpoints/step_00016384/encoder.pt", "kind": "unified", "cond_dim": 2},
        "C2_16384": {"path": run_dir / "experiments/C2/checkpoints/step_00016384/encoder.pt", "kind": "unified", "cond_dim": 2},
        "C3_16384": {"path": run_dir / "experiments/C3/checkpoints/step_00016384/encoder.pt", "kind": "unified", "cond_dim": 4},
    }
    if model_tag not in presets:
        raise ValueError(f"Unknown model tag: {model_tag}")
    spec = dict(presets[model_tag], tag=model_tag)
    if not Path(spec["path"]).is_file():
        raise FileNotFoundError(f"Checkpoint missing for {model_tag}: {spec['path']}")
    return spec


def load_frozen_encoder(spec: Dict, device: torch.device):
    if spec["kind"] == "native_p0":
        net = HistoricalNativeP0Encoder(scale=P0_42_SCALE)
        sd = torch.load(str(spec["path"]), map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=True)
    else:
        net = SignalEncoderUnified(cond_dim=spec["cond_dim"])
        sd = torch.load(str(spec["path"]), map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=True)
    net = net.requires_grad_(False).eval().to(device)
    sha_before = encoder_tensor_sha256(net)
    return net, sha_before


@torch.inference_mode()
def encode_batch_rreb(net, spec: Dict, raw_n1024_2: np.ndarray, scales_1d: np.ndarray, rates_1d: np.ndarray, device: torch.device, ref_override: np.ndarray = None) -> np.ndarray:
    if spec["kind"] == "native_p0":
        # Historical P0-42 divides raw by its internal input_scale (2.7489953) when already_scaled=False;
        # For non-RML sources in 6-source panel, feed fixed-scale normalized IQ with already_scaled=True!
        if ref_override is not None:
            a = ref_override
            iq_b2l = torch.from_numpy(np.ascontiguousarray(a)).to(device).transpose(1, 2)
            h = net.forward_iq_b2l(iq_b2l, already_scaled=True)
        else:
            a = (raw_n1024_2.astype(np.float64) / scales_1d.reshape(-1, 1, 1)).astype(np.float32)
            iq_b2l = torch.from_numpy(np.ascontiguousarray(a)).to(device).transpose(1, 2)
            h = net.forward_iq_b2l(iq_b2l, already_scaled=True)
        return h.detach().cpu().numpy()

    a = (raw_n1024_2.astype(np.float64) / scales_1d.reshape(-1, 1, 1)).astype(np.float32) if ref_override is None else ref_override
    iq_b2l = torch.from_numpy(np.ascontiguousarray(a)).to(device).transpose(1, 2)
    hz = torch.as_tensor(rates_1d, device=device, dtype=torch.float32)
    kn = torch.isfinite(hz) & (hz > 0)
    hz_clean = torch.where(kn, hz, torch.zeros_like(hz))
    out = net.encode_full(iq_b2l, hz_clean, kn, return_layers=(12,))
    return out["layers"][12].detach().cpu().numpy()


def complex_iq(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64[..., 0] + 1j * x64[..., 1]


def transformed_iq(x: np.ndarray, kind: str, values, regions) -> np.ndarray:
    z = complex_iq(x)
    v = np.asarray(values, dtype=np.float64).reshape(-1, 1)
    if kind == "gain":
        z = z * v
    elif kind == "phase":
        z = z * np.exp(1j * v)
    elif kind == "frequency":
        z = z * np.exp(2j * np.pi * v * np.arange(z.shape[1]))
    elif kind == "local_gain":
        z = z.copy()
        for k, r in enumerate(regions):
            z[k, 64 * r : 64 * r + 64] *= v[k, 0]
    elif kind != "identity":
        raise ValueError(kind)
    return np.stack((z.real, z.imag), -1).astype(np.float32)


def independent_attrs(iq: np.ndarray) -> np.ndarray:
    z = complex_iq(iq)
    a = np.abs(z)
    power = (a * a).mean(-1)
    valid = power > 1e-12
    inc = z[..., 1:] * np.conj(z[..., :-1])
    good = np.abs(inc) > 1e-12
    phase = np.where(good, np.exp(1j * np.angle(inc)), 0.0).sum(-1) / np.maximum(good.sum(-1), 1)
    phase = np.where(good.any(-1), phase, complex(np.nan, np.nan))
    lag = (z[..., 4:] * np.conj(z[..., :-4])).mean(-1) / np.where(valid, power, np.nan)
    f = np.fft.fftfreq(z.shape[-1])
    sp = np.abs(np.fft.fft(z, axis=-1)) ** 2
    sp_sum = np.where(valid, sp.sum(-1), np.nan)
    bands = [sp[..., (f >= s) & (f < s + 0.25)].sum(-1) / sp_sum for s in (-0.5, -0.25, 0.0, 0.25)]
    m4 = (a ** 4).mean(-1) / np.where(valid, power ** 2, np.nan)
    return np.stack((power, a.mean(-1), a.std(-1), phase.real, phase.imag, lag.real, lag.imag, *bands, m4), -1)


def relation_measurements(original: np.ndarray, changed: np.ndarray) -> Dict[str, np.ndarray]:
    z, w = complex_iq(original), complex_iq(changed)
    e = np.mean(np.abs(z) ** 2, -1)
    ew = np.mean(np.abs(w) ** 2, -1)
    c = w * z.conj()
    p = c.mean(-1)
    f = (c[:, 1:] * c[:, :-1].conj()).mean(-1)
    gain = np.sqrt(ew / np.where(e > 1e-12, e, np.nan))
    ang = np.where(np.abs(p) > 1e-12, np.angle(p), np.nan)
    hz = np.where(np.abs(f) > 1e-12, np.angle(f) / (2 * np.pi), np.nan)
    return dict(gain=gain, phase=ang, frequency=hz)


def parent_weights(rows: List[Dict]) -> np.ndarray:
    groups = collections.defaultdict(collections.Counter)
    for r in rows:
        groups[r["source"]][r["parent"]] += 1
    return np.array([1.0 / (len(groups) * len(groups[r["source"]]) * groups[r["source"]][r["parent"]]) for r in rows])


def _moments(x, y, idx, weights, columns):
    d = x.shape[-1]
    k = len(columns)
    total = 0.0
    sx = np.zeros(d)
    sy = np.zeros(k)
    g = np.zeros((d, d))
    b = np.zeros((d, k))
    sy2 = np.zeros(k)
    for start in range(0, len(idx), 64):
        ii = idx[start : start + 64]
        a = np.asarray(x[ii], dtype=np.float64).reshape(-1, d)
        v = np.asarray(y[ii][:, :, columns], dtype=np.float64).reshape(-1, k)
        weight = np.repeat(weights[start : start + 64] / x.shape[1], x.shape[1])
        ok = np.isfinite(v).all(1)
        if not ok.all():
            a, v, weight = a[ok], v[ok], weight[ok]
        if len(a) == 0:
            continue
        wa = a * weight[:, None]
        total += weight.sum()
        sx += wa.sum(0)
        sy += weight @ v
        sy2 += weight @ (v * v)
        g += wa.T @ a
        b += wa.T @ v
    return tuple(val / total for val in (sx, sy, g, b, sy2))


def ridge_solve(x, y, train, cal, wtrain, wcal, shared_lambda: bool = False):
    q = y.shape[-1]
    d = x.shape[-1]
    keys = {}
    for j in range(q):
        mk = (np.packbits(np.isfinite(y[train, :, j])).tobytes(), np.packbits(np.isfinite(y[cal, :, j])).tobytes())
        keys.setdefault(mk, []).append(j)
    res = dict(my=np.zeros(q), sy=np.zeros(q), lambdas=np.zeros(q), bias=np.zeros(q), coef=np.zeros((d, q)))
    for cols in keys.values():
        mx, my, g, b, y2 = _moments(x, y, train, wtrain, cols)
        cx, cy, cg, cb, cy2 = _moments(x, y, cal, wcal, cols)
        gc = (g - np.outer(mx, mx))
        gc = 0.5 * (gc + gc.T)
        sx = np.sqrt(np.maximum(gc.diagonal(), 0.0))
        use = sx > 1e-8
        res["my"][cols] = my
        res["sy"][cols] = np.sqrt(np.maximum(y2 - my * my, 0.0))
        if not use.any():
            res["lambdas"][cols] = RIDGE_GRID[-1]
            res["bias"][cols] = my
            continue
        gn = gc[np.ix_(use, use)] / np.outer(sx[use], sx[use])
        bn = (b - np.outer(mx, my))[use] / sx[use, None]
        cgn = (cg - np.outer(cx, mx) - np.outer(mx, cx) + np.outer(mx, mx))[np.ix_(use, use)] / np.outer(sx[use], sx[use])
        cbn = (cb - np.outer(cx, my) - np.outer(mx, cy) + np.outer(mx, my))[use] / sx[use, None]
        yy = cy2 - 2.0 * cy * my + my ** 2
        best = np.full(len(cols), np.inf)
        for lam in RIDGE_GRID[::-1]:
            reg = gn + np.eye(len(gn)) * lam
            W = cho_solve(cho_factor(reg, lower=True, check_finite=False), bn, check_finite=False)
            err = np.maximum(0.0, yy - 2.0 * (W * cbn).sum(0) + (W * (cgn @ W)).sum(0))
            if shared_lambda:
                err = np.full(len(cols), err.mean())
            imp = err < best
            for loc in np.flatnonzero(imp):
                j = cols[loc]
                best[loc] = err[loc]
                u = W[:, loc]
                coef = u / sx[use]
                res["coef"][use, j] = coef
                res["bias"][j] = my[loc] - mx[use] @ coef
                res["lambdas"][j] = lam
    return res


def ridge_predict(x, idx, params):
    outs = []
    for s0 in range(0, len(idx), 128):
        a = np.asarray(x[idx[s0 : s0 + 128]], dtype=np.float64)
        outs.append(a @ params["coef"] + params["bias"])
    return np.concatenate(outs, axis=0)


def compute_geometry_metrics(features_ntd: np.ndarray, ids: np.ndarray) -> Dict:
    v = np.asarray(features_ntd[ids], dtype=np.float64)  # [N, 128, 512]
    n, T, D = v.shape
    m = v.mean(axis=1)  # [N, 512]
    p = v.mean(axis=0)  # [128, 512]
    mu = m.mean(axis=0)
    etot = float(np.sum(v * v) / max(1, n * T))
    ecom = float(mu @ mu)
    esam = float(np.sum((m - mu) ** 2) / n)

    def eff_rank(mat2d):
        c = mat2d - mat2d.mean(axis=0, keepdims=True)
        cov = (c.T @ c) / max(1, len(c) - 1)
        eig = np.maximum(0.0, np.linalg.eigvalsh(cov))[::-1]
        s = float(eig.sum())
        if s <= 1e-16:
            return 0.0
        pr = eig[eig > 0] / s
        return float(np.exp(-np.sum(pr * np.log(pr))))

    pos_idx = np.linspace(0, T - 1, 16, dtype=int)
    samp_tok = v[:, pos_idx, :].reshape(-1, D)
    return {
        "common_fraction": ecom / max(etot, 1e-30),
        "sample_fraction": esam / max(etot, 1e-30),
        "pooled_effective_rank": eff_rank(m),
        "token_effective_rank": eff_rank(samp_tok),
    }


def _get_rreb_cache_dir(run_dir: Path) -> Path:
    if (RREB_CACHE_NODE09 / "rml_authorized_raw.npy").is_file() and (RREB_CACHE_NODE09 / "panel_raw.npy").is_file():
        return RREB_CACHE_NODE09
    fallback = run_dir / "cache/rreb_inputs"
    if (fallback / "rml_authorized_raw.npy").is_file() and (fallback / "panel_raw.npy").is_file():
        return fallback
    raise FileNotFoundError(f"RREB raw cache not found in {RREB_CACHE_NODE09} or {fallback}")


def _extract_rml_shard_worker(rank: int, spec: Dict, rreb_cache_s: str, shm_tokens_path: str, shm_pooled_path: str, rml_scale: float):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)

    net, sha_b = load_frozen_encoder(spec, device)
    raw_mm = np.load(Path(rreb_cache_s) / "rml_authorized_raw.npy", mmap_mode="r")
    n_tot = len(raw_mm)
    lo = (n_tot * rank) // 4
    hi = (n_tot * (rank + 1)) // 4

    tok_mm = np.lib.format.open_memmap(shm_tokens_path, mode="r+")
    pool_mm = np.lib.format.open_memmap(shm_pooled_path, mode="r+")

    bs = 128
    scales_b = np.full(bs, rml_scale, dtype=np.float64)
    rates_b = np.full(bs, np.nan, dtype=np.float32)
    for i in range(lo, hi, bs):
        j = min(hi, i + bs)
        m = j - i
        h = encode_batch_rreb(net, spec, raw_mm[i:j], scales_b[:m], rates_b[:m], device)
        tok_mm[i:j] = h
        pool_mm[i:j] = h.mean(axis=1, dtype=np.float64).astype(np.float32)

    tok_mm.flush()
    pool_mm.flush()
    assert encoder_tensor_sha256(net) == sha_b


class TemporalCNNHead_DE(nn.Module):
    """Exact Foundation v3 D-E Temporal CNN readout architecture (readout_original.py lines 19-23)."""
    def __init__(self, n_classes: int = 24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(512, 128, 1), nn.GELU(),
            nn.Conv1d(128, 128, 5, padding=2), nn.GELU(),
            nn.Conv1d(128, 128, 3, padding=1), nn.GELU(),
        )
        self.last = nn.Linear(256, n_classes)

    def forward(self, x_btd: torch.Tensor) -> torch.Tensor:
        h = self.conv(x_btd.transpose(1, 2))
        v, m = torch.var_mean(h, dim=2, unbiased=False)
        return self.last(torch.cat((m, (v + 1e-8).sqrt()), dim=1))


def run_e5_linear_and_tempcnn(shm_tokens_path: Path, shm_pooled_path: Path, device: torch.device) -> Dict:
    with np.load(RREB_MAN / "amc_panel.npz", allow_pickle=False) as z:
        ids = z["row_id"].copy()
        truth = z["truth"].astype(np.int64).copy()
        snr = z["snr"].astype(np.int32).copy()
        ntr = int(z["train_n"])

    pooled_np = np.load(shm_pooled_path, mmap_mode="r")
    tokens_mm = np.load(shm_tokens_path, mmap_mode="r")

    # 1) Exact RREB v1 E5 Linear(512, 24) on raw mean-pooled H12 (30 epochs, seed=20261201, batch=256, lr=1e-3, wd=0.01)
    x_pool = torch.from_numpy(np.array(pooled_np, copy=True)).to(device)
    y_all = torch.as_tensor(truth, device=device)

    torch.manual_seed(20261201)
    g_lin = torch.Generator().manual_seed(20261201)
    head_lin = nn.Linear(512, 24).to(device)
    opt_lin = torch.optim.AdamW(head_lin.parameters(), lr=1.0e-3, weight_decay=0.01)
    for _ep in range(1, 31):
        for idx in torch.randperm(ntr, generator=g_lin).split(256):
            jj = idx.to(device)
            loss = F.cross_entropy(head_lin(x_pool[jj]), y_all[jj])
            opt_lin.zero_grad(set_to_none=True)
            loss.backward()
            opt_lin.step()
    with torch.no_grad():
        logits_lin = head_lin(x_pool[ntr:]).cpu().numpy()
    pred_lin = logits_lin.argmax(axis=1)
    y_cal = truth[ntr:]
    snr_cal = snr[ntr:]

    # 2) Standardized Mean-Pool Linear (D-B from Foundation v3)
    mu_p = x_pool[:ntr].double().mean(dim=0).float()
    sd_p = torch.clamp(x_pool[:ntr].double().std(dim=0, unbiased=False).float(), min=1e-6)
    x_p_std = (x_pool - mu_p) / sd_p
    torch.manual_seed(20261201)
    g_db = torch.Generator().manual_seed(20261201)
    head_db = nn.Linear(512, 24).to(device)
    opt_db = torch.optim.AdamW(head_db.parameters(), lr=1.0e-3, weight_decay=0.01)
    for _ep in range(1, 31):
        for idx in torch.randperm(ntr, generator=g_db).split(256):
            jj = idx.to(device)
            loss = F.cross_entropy(head_db(x_p_std[jj]), y_all[jj])
            opt_db.zero_grad(set_to_none=True)
            loss.backward()
            opt_db.step()
    with torch.no_grad():
        pred_db = head_db(x_p_std[ntr:]).argmax(dim=1).cpu().numpy()
    del x_pool, x_p_std

    # 3) Exact Foundation v3 D-E Temporal CNN on full [128, 512] token sequence (30 epochs, seed=20261201)
    # Compute token mean & std over fit set via chunked FP64 pass
    sum_t = np.zeros(512, dtype=np.float64)
    sum_t2 = np.zeros(512, dtype=np.float64)
    cnt_t = 0
    for s0 in range(0, ntr, 2048):
        s1 = min(ntr, s0 + 2048)
        blk = np.asarray(tokens_mm[s0:s1], dtype=np.float32).reshape(-1, 512).astype(np.float64)
        sum_t += blk.sum(axis=0)
        sum_t2 += (blk * blk).sum(axis=0)
        cnt_t += len(blk)
    mean_t = sum_t / cnt_t
    std_t = np.sqrt(np.maximum(sum_t2 / cnt_t - mean_t ** 2, 0.0))
    floor_t = max(1e-8, 1e-6 * float(np.median(std_t[std_t > 0])))
    mu_gpu = torch.tensor(mean_t, device=device, dtype=torch.float32)
    sd_gpu = torch.tensor(np.maximum(std_t, floor_t), device=device, dtype=torch.float32)

    torch.manual_seed(20261201)
    g_cnn = torch.Generator().manual_seed(20261201)
    net_cnn = TemporalCNNHead_DE(24).to(device)
    opt_cnn = torch.optim.AdamW(net_cnn.parameters(), lr=1.0e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    n_slots = 12
    prefetch = 6
    pin_bufs = [torch.empty((256, 128, 512), dtype=torch.float32, pin_memory=True) for _ in range(n_slots)]
    pool_io = ThreadPoolExecutor(max_workers=prefetch)

    def _fill_slot(idx_arr, slot_id):
        n_b = len(idx_arr)
        pin_bufs[slot_id].numpy()[:n_b] = tokens_mm[idx_arr]
        return n_b

    for ep in range(1, 31):
        net_cnn.train()
        perm = torch.randperm(ntr, generator=g_cnn).numpy()
        blocks = [perm[i : i + 256] for i in range(0, ntr, 256)]
        evts = [None] * n_slots
        futs = {pf: pool_io.submit(_fill_slot, blocks[pf], pf % n_slots) for pf in range(min(prefetch, len(blocks)))}
        for bi, b_idx in enumerate(blocks):
            sl = bi % n_slots
            nb = futs.pop(bi).result()
            t_gpu = pin_bufs[sl][:nb].to(device, non_blocking=True)
            evts[sl] = torch.cuda.Event()
            evts[sl].record()
            nxt = bi + prefetch
            if nxt < len(blocks):
                nsl = nxt % n_slots
                if evts[nsl] is not None:
                    evts[nsl].synchronize()
                futs[nxt] = pool_io.submit(_fill_slot, blocks[nxt], nsl)
            xb = (t_gpu - mu_gpu) / sd_gpu
            yb = y_all[torch.as_tensor(b_idx, device=device)]
            loss = F.cross_entropy(net_cnn(xb), yb)
            opt_cnn.zero_grad(set_to_none=True)
            loss.backward()
            opt_cnn.step()
        for ev in evts:
            if ev is not None:
                ev.synchronize()
    pool_io.shutdown()

    net_cnn.eval()
    cal_tokens = torch.from_numpy(np.array(tokens_mm[ntr:], copy=True)).to(device)
    with torch.no_grad():
        cal_norm = (cal_tokens - mu_gpu) / sd_gpu
        logits_cnn = torch.cat([net_cnn(b) for b in cal_norm.split(256)], dim=0).cpu().numpy()
        # Time-shuffled counterfactual test
        rng_shuf = np.random.default_rng(20261299)
        shuf_order = torch.as_tensor(np.array([rng_shuf.permutation(128) for _ in range(len(cal_norm))]), device=device)
        cal_shuf = cal_norm[torch.arange(len(cal_norm), device=device)[:, None], shuf_order]
        logits_shuf = torch.cat([net_cnn(b) for b in cal_shuf.split(256)], dim=0).cpu().numpy()
    del cal_tokens, cal_norm, cal_shuf

    pred_cnn = logits_cnn.argmax(axis=1)
    pred_shuf = logits_shuf.argmax(axis=1)

    m_0_30 = snr_cal >= 0
    m_10_30 = snr_cal >= 10
    m_low = snr_cal < 0

    def acc_pct(pr, mask=None):
        if mask is None:
            return round(100.0 * float(np.mean(pr == y_cal)), 2)
        return round(100.0 * float(np.mean(pr[mask] == y_cal[mask])), 2)

    # Note: RREB locked E5 calibration panel (4,608 frames) is 24 classes x 16 SNRs (0..30 dB in 2 dB steps)!
    return {
        "cal_n": int(len(y_cal)),
        "snr_min_db": int(snr_cal.min()),
        "snr_max_db": int(snr_cal.max()),
        "E5_linear_0_30_pct": acc_pct(pred_lin, m_0_30),
        "E5_linear_10_30_pct": acc_pct(pred_lin, m_10_30),
        "E5_std_linear_0_30_pct": acc_pct(pred_db, m_0_30),
        "E5_tempcnn_0_30_pct": acc_pct(pred_cnn, m_0_30),
        "E5_tempcnn_10_30_pct": acc_pct(pred_cnn, m_10_30),
        "E5_tempcnn_time_shuffled_pct": acc_pct(pred_shuf, m_0_30),
        "E5_linear_pred": pred_lin,
        "E5_tempcnn_pred": pred_cnn,
        "y_cal": y_cal,
        "snr_cal": snr_cal,
    }


def evaluate_single_model(run_dir: Path, model_tag: str, shm_base: Path) -> Tuple[Dict, List[Dict]]:
    t0 = time.perf_counter()
    out_dir = run_dir / "eval_rreb" / model_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json = out_dir / "rreb_summary.json"
    if summary_json.is_file():
        print(f"[SKIP] RREB already completed for {model_tag}", flush=True)
        doc = json.loads(summary_json.read_text(encoding="utf-8"))
        return doc["headline"], doc["per_source_six"]

    spec = resolve_model_spec(run_dir, model_tag)
    print(f"\n=== [RREB E1-E5] Evaluating {model_tag} ({spec['path']}) ===", flush=True)

    lock = json.loads((RREB_MAN / "eval_protocol_lock.json").read_text(encoding="utf-8"))
    with gzip.open(RREB_MAN / "panel_manifest.csv.gz", "rt", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with gzip.open(RREB_MAN / "transform_manifest.csv.gz", "rt", encoding="utf-8-sig") as f:
        tx_rows = list(csv.DictReader(f))

    rreb_cache_dir = _get_rreb_cache_dir(run_dir)
    panel_raw = np.load(rreb_cache_dir / "panel_raw.npy", mmap_mode="r")
    scales_all = np.array([float(lock["scales"][r["source"]]) for r in rows], dtype=np.float64)
    rates_all = np.array([float(r["rate_hz"]) if r["rate_hz"] else np.nan for r in rows], dtype=np.float32)
    iq_ref = (panel_raw.astype(np.float64) / scales_all[:, None, None]).astype(np.float32)

    # Extract panel (15,872 frames) & transformed panel on GPU 0 in FP32
    device0 = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    net0, sha_before = load_frozen_encoder(spec, device0)

    n_pan = len(rows)
    h_panel = np.empty((n_pan, 128, 512), dtype=np.float32)
    for i in range(0, n_pan, 128):
        j = min(n_pan, i + 128)
        h_panel[i:j] = encode_batch_rreb(net0, spec, panel_raw[i:j], scales_all[i:j], rates_all[i:j], device0)

    n_tx = len(tx_rows)
    h_tx = np.empty((n_tx, 128, 512), dtype=np.float32)
    for i in range(0, n_tx, 128):
        j = min(n_tx, i + 128)
        sub_tx = tx_rows[i:j]
        orig_ix = np.array([int(r["panel_idx"]) for r in sub_tx])
        sc = scales_all[orig_ix]
        orig_ref = iq_ref[orig_ix]
        new_ref = np.empty_like(orig_ref)
        kinds = np.array([r["kind"] for r in sub_tx])
        for kd in np.unique(kinds):
            k_ix = np.flatnonzero(kinds == kd)
            new_ref[k_ix] = transformed_iq(
                orig_ref[k_ix], kd,
                [float(sub_tx[k]["value"]) for k in k_ix],
                [int(sub_tx[k]["region"]) for k in k_ix],
            )
        changed_raw = (new_ref.astype(np.float64) * sc[:, None, None]).astype(np.float32)
        unch = kinds == "identity"
        changed_raw[unch] = panel_raw[orig_ix[unch]]
        h_tx[i:j] = encode_batch_rreb(net0, spec, changed_raw, sc, rates_all[orig_ix], device0, ref_override=new_ref)

    assert encoder_tensor_sha256(net0) == sha_before
    del net0
    torch.cuda.empty_cache()

    # Precompute frame/region pooled features & mathematical truth targets
    frames_feat = h_panel.mean(axis=1, dtype=np.float64).astype(np.float32)[:, None, :]
    local_feat = h_panel.reshape(n_pan, 16, 8, 512).mean(axis=2, dtype=np.float64).astype(np.float32)
    y_iq = iq_ref.reshape(n_pan, 128, 16)
    y_frame = independent_attrs(iq_ref)[:, None, :]
    y_region = independent_attrs(iq_ref.reshape(-1, 64, 2)).reshape(n_pan, 16, 12)

    # --- RML Cohort (4,096 fit -> 1,024 cal) ---
    rml_tr = np.array([i for i, r in enumerate(rows) if r["cohort"] == "RML" and r["role"] == "fit"][:4096], dtype=int)
    rml_ca = np.array([i for i, r in enumerate(rows) if r["cohort"] == "RML" and r["role"] == "cal"], dtype=int)
    w_rtr = parent_weights([rows[i] for i in rml_tr])
    w_rca = parent_weights([rows[i] for i in rml_ca])

    p_iq_rml = ridge_solve(h_panel, y_iq, rml_tr, rml_ca, w_rtr, w_rca, shared_lambda=True)
    p_fr_rml = ridge_solve(frames_feat, y_frame, rml_tr, rml_ca, w_rtr, w_rca, shared_lambda=False)
    p_rg_rml = ridge_solve(local_feat, y_region, rml_tr, rml_ca, w_rtr, w_rca, shared_lambda=False)

    pred_iq_rml = ridge_predict(h_panel, rml_ca, p_iq_rml).reshape(-1, 1024, 2)
    true_iq_rml = iq_ref[rml_ca]
    e1_rml_nmse = float(np.sum((pred_iq_rml - true_iq_rml) ** 2) / np.sum(true_iq_rml.astype(np.float64) ** 2))

    S_24_rml = []
    for feat_m, tgt_m, par_m in ((frames_feat, y_frame, p_fr_rml), (local_feat, y_region, p_rg_rml)):
        pr_m = ridge_predict(feat_m, rml_ca, par_m)
        tr_m = tgt_m[rml_ca].reshape(-1, 12)
        pr_m = pr_m.reshape(-1, 12)
        for k_attr in range(12):
            ok = np.isfinite(tr_m[:, k_attr]) & np.isfinite(pr_m[:, k_attr])
            yv, pv = tr_m[ok, k_attr], pr_m[ok, k_attr]
            b_k = float(np.mean((yv - par_m["my"][k_attr]) ** 2))
            s_k = 1.0 - float(np.mean((pv - yv) ** 2)) / b_k if b_k > 1e-12 else np.nan
            S_24_rml.append(s_k)
    e2_rml_median_s = float(np.nanmedian(S_24_rml))

    # E3 Relational on RML cohort
    use_tx_rml = np.array([i for i, r in enumerate(tx_rows) if r["cohort"] == "RML"], dtype=int)
    orig_tx_rml = np.array([int(tx_rows[i]["panel_idx"]) for i in use_tx_rml], dtype=int)
    orig_l_pred = ridge_predict(local_feat, orig_tx_rml, p_rg_rml)[:, :, 0]
    orig_q_pred = ridge_predict(h_panel, orig_tx_rml, p_iq_rml).reshape(-1, 1024, 2)
    z_tx_rml = h_tx[use_tx_rml].astype(np.float64)
    chg_l_pred = (z_tx_rml.reshape(len(z_tx_rml), 16, 8, 512).mean(2).astype(np.float32).astype(np.float64) @ p_rg_rml["coef"] + p_rg_rml["bias"])[:, :, 0]
    chg_q_pred = (z_tx_rml @ p_iq_rml["coef"] + p_iq_rml["bias"]).reshape(-1, 1024, 2)
    rel_meas = relation_measurements(orig_q_pred, chg_q_pred)

    local_hits, gain_hits, phase_hits, freq_hits = [], [], [], []
    for j_loc, tx_i in enumerate(use_tx_rml):
        kd = tx_rows[tx_i]["kind"]
        val = float(tx_rows[tx_i]["value"])
        reg = int(tx_rows[tx_i]["region"])
        if kd == "local_gain":
            d_vec = chg_l_pred[j_loc] - orig_l_pred[j_loc]
            valid_d = float(np.max(np.abs(d_vec))) > 1e-10
            local_hits.append(float(valid_d and int(np.argmax(np.abs(d_vec))) == reg))
        elif kd == "gain":
            pr = rel_meas["gain"][j_loc]
            gain_hits.append(float(np.isfinite(pr) and abs(pr - val) / val <= 0.10))
        elif kd == "phase":
            pr = rel_meas["phase"][j_loc]
            err_deg = abs(np.angle(np.exp(1j * (pr - val)))) * 180.0 / math.pi if np.isfinite(pr) else 999.0
            phase_hits.append(float(err_deg <= 10.0))
        elif kd == "frequency":
            pr = rel_meas["frequency"][j_loc]
            err_f = abs((pr - val + 0.5) % 1.0 - 0.5) if np.isfinite(pr) else 999.0
            freq_hits.append(float(err_f <= 0.002))

    geom_rml = compute_geometry_metrics(h_panel, rml_ca)

    # --- Six-Source Shared Cohort (1,024/src fit -> 256/src cal -> 512/src external) ---
    six_tr = np.array([i for i, r in enumerate(rows) if r["cohort"] == "six" and r["role"] == "fit"], dtype=int)
    six_ca = np.array([i for i, r in enumerate(rows) if r["cohort"] == "six" and r["role"] == "cal"], dtype=int)
    six_ev = np.array([i for i, r in enumerate(rows) if r["cohort"] == "six" and r["role"] == "external"], dtype=int)
    w_str = parent_weights([rows[i] for i in six_tr])
    w_sca = parent_weights([rows[i] for i in six_ca])

    p_iq_six = ridge_solve(h_panel, y_iq, six_tr, six_ca, w_str, w_sca, shared_lambda=True)
    p_fr_six = ridge_solve(frames_feat, y_frame, six_tr, six_ca, w_str, w_sca, shared_lambda=False)
    p_rg_six = ridge_solve(local_feat, y_region, six_tr, six_ca, w_str, w_sca, shared_lambda=False)

    per_source_rows = []
    for src_name in ("radioml", "nist", "dronerfa", "dronerfb", "cspb2018r2", "lora_indoor"):
        ev_s = six_ev[[rows[i]["source"] == src_name for i in six_ev]]
        pr_q = ridge_predict(h_panel, ev_s, p_iq_six).reshape(-1, 1024, 2)
        tr_q = iq_ref[ev_s]
        nmse_s = float(np.sum((pr_q - tr_q) ** 2) / np.sum(tr_q.astype(np.float64) ** 2))
        s24_s = []
        for feat_m, tgt_m, par_m in ((frames_feat, y_frame, p_fr_six), (local_feat, y_region, p_rg_six)):
            pr_m = ridge_predict(feat_m, ev_s, par_m).reshape(-1, 12)
            tr_m = tgt_m[ev_s].reshape(-1, 12)
            for ka in range(12):
                ok = np.isfinite(tr_m[:, ka]) & np.isfinite(pr_m[:, ka])
                yv, pv = tr_m[ok, ka], pr_m[ok, ka]
                bk = float(np.mean((yv - par_m["my"][ka]) ** 2))
                s24_s.append(1.0 - float(np.mean((pv - yv) ** 2)) / bk if bk > 1e-12 else np.nan)
        gm_s = compute_geometry_metrics(h_panel, ev_s)
        per_source_rows.append({
            "model": model_tag,
            "source": src_name,
            "eval_windows": int(len(ev_s)),
            "E1_nmse": round(nmse_s, 5),
            "E2_median_S": round(float(np.nanmedian(s24_s)), 4),
            "E4_common_fraction_pct": round(100.0 * gm_s["common_fraction"], 2),
            "E4_pooled_eff_rank": round(gm_s["pooled_effective_rank"], 2),
            "E4_token_eff_rank": round(gm_s["token_effective_rank"], 2),
        })

    # --- E5 Full 356,776-Frame Extraction across 4 V100 GPUs + Linear & Temporal CNN Readouts ---
    shm_m = shm_base / f"e5_{model_tag}"
    shm_m.mkdir(mode=0o700, parents=True, exist_ok=True)
    tok_p = shm_m / "tokens.npy"
    pool_p = shm_m / "pooled.npy"
    try:
        n_rml_all = 356776
        mm_t = np.lib.format.open_memmap(str(tok_p), mode="w+", dtype=np.float32, shape=(n_rml_all, 128, 512))
        mm_p = np.lib.format.open_memmap(str(pool_p), mode="w+", dtype=np.float32, shape=(n_rml_all, 512))
        del mm_t, mm_p

        mp.spawn(
            _extract_rml_shard_worker,
            args=(spec, str(rreb_cache_dir), str(tok_p), str(pool_p), float(lock["scales"]["radioml"])),
            nprocs=4,
            join=True,
        )
        e5_res = run_e5_linear_and_tempcnn(tok_p, pool_p, device0)
    finally:
        shutil.rmtree(shm_m, ignore_errors=True)

    np.savez_compressed(
        out_dir / "e5_cal_predictions.npz",
        y_cal=e5_res.pop("y_cal"),
        snr_cal=e5_res.pop("snr_cal"),
        pred_linear=e5_res.pop("E5_linear_pred"),
        pred_tempcnn=e5_res.pop("E5_tempcnn_pred"),
    )

    six_macro_rank = float(np.mean([r["E4_pooled_eff_rank"] for r in per_source_rows]))
    six_macro_s = float(np.mean([r["E2_median_S"] for r in per_source_rows]))
    dronerfa_rank = next(r["E4_pooled_eff_rank"] for r in per_source_rows if r["source"] == "dronerfa")

    headline = {
        "model": model_tag,
        "E1_rml_nmse": round(e1_rml_nmse, 5),
        "E2_rml_24attr_median_S": round(e2_rml_median_s, 4),
        "E3_local_region_hit_pct": round(100.0 * float(np.mean(local_hits)), 2),
        "E3_gain_tol_hit_pct": round(100.0 * float(np.mean(gain_hits)), 2),
        "E3_phase_tol_hit_pct": round(100.0 * float(np.mean(phase_hits)), 2),
        "E3_freq_tol_hit_pct": round(100.0 * float(np.mean(freq_hits)), 2),
        "E4_rml_common_pct": round(100.0 * geom_rml["common_fraction"], 2),
        "E4_rml_pooled_eff_rank": round(geom_rml["pooled_effective_rank"], 2),
        "E4_rml_token_eff_rank": round(geom_rml["token_effective_rank"], 2),
        "E4_six_macro_eff_rank": round(six_macro_rank, 2),
        "E4_dronerfa_eff_rank": dronerfa_rank,
        "E2_six_macro_median_S": round(six_macro_s, 4),
        "E5_linear_0_30_pct": e5_res["E5_linear_0_30_pct"],
        "E5_linear_10_30_pct": e5_res["E5_linear_10_30_pct"],
        "E5_std_linear_0_30_pct": e5_res["E5_std_linear_0_30_pct"],
        "E5_tempcnn_0_30_pct": e5_res["E5_tempcnn_0_30_pct"],
        "E5_tempcnn_10_30_pct": e5_res["E5_tempcnn_10_30_pct"],
        "E5_tempcnn_time_shuffled_pct": e5_res["E5_tempcnn_time_shuffled_pct"],
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "encoder_tensor_sha256": sha_before,
    }
    atomic_json(summary_json, {"headline": headline, "per_source_six": per_source_rows})
    print(f"  -> [{model_tag}] DONE in {headline['wall_seconds']:.1f}s: {json.dumps(headline)}", flush=True)
    return headline, per_source_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()

    assert torch.cuda.is_available() and torch.cuda.device_count() == 4, "RREB 4-card extractor expects 4 GPUs on node09"
    run_dir = Path(args.run_dir).resolve()
    shm_base = Path("/dev/shm") / f"radiothink_rreb_eval_zxz_{run_dir.name}"
    shm_base.mkdir(mode=0o700, parents=True, exist_ok=True)

    headlines, six_rows = [], []
    try:
        for m in args.models:
            h, sr = evaluate_single_model(run_dir, m, shm_base)
            headlines.append(h)
            six_rows.extend(sr)
    finally:
        shutil.rmtree(shm_base, ignore_errors=True)

    # Refresh merged tables across all completed models in eval_rreb/
    all_h, all_s = [], []
    order = ("F0", "v2_B_16384", "v2_D_16384", "v3_FINAL_53796", "P0_42", "C1_16384", "C2_16384", "C3_16384")
    for m in order:
        sj = run_dir / "eval_rreb" / m / "rreb_summary.json"
        if sj.is_file():
            doc = json.loads(sj.read_text(encoding="utf-8"))
            all_h.append(doc["headline"])
            all_s.extend(doc["per_source_six"])
    atomic_csv(run_dir / "tables/rreb_5dim_headline_comparison.csv", all_h)
    atomic_csv(run_dir / "tables/rreb_six_source_breakdown.csv", all_s)


if __name__ == "__main__":
    main()
