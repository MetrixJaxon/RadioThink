"""Central configuration, 260-token academic foveation vocabulary, Parameter-Free Group De-Rotation,
Frozen SignalEncoderUnified, and DisentangledDualDomainProjector (81 = 65 Time-Equivariant +
8 Unitary Fourier-Coord + 8 Unitary Cyclic-Quantile-Phase Soft Tokens; ZERO external scipy scripts!)
for RadioThink-Fovea-GRPO v2 (Paper-Complete Experimental Suite on 5-Node 20xV100-32GB).
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
import torch
from torch import nn
from torch.nn import functional as F

# ==============================================================================
# 1. Read-Only Upstream Paths & Completed Baselines (Direct, Tool-SFT, Fovea-v1)
# ==============================================================================
SHARED_ROOT = Path("./workspace_data")
VERIFY_PREV_DIR = SHARED_ROOT / "RadioThink_DSP_Verify_v1/verify_20261211T171000Z"
BASE_FULL_RUN = SHARED_ROOT / "RadioThink_Full_v1/full_20261212T044000Z"
PREV_THINKING_RUN = SHARED_ROOT / "RadioThink_Full_v1/thinking_20261212T101500Z"
FOVEA_V1_RUN = SHARED_ROOT / "RadioThink_Full_v1/fovea_grpo_20261212T160000Z"

FROZEN_FULL_ENCODER_PT = BASE_FULL_RUN / "stage1_encoder/checkpoints/final/encoder.pt"
FROZEN_FULL_ENCODER_SHA256 = "1dceee2c4ee7d98bddbc1f1afae79e3357d3ca3fd8b1153a74b93dcb592bab95"
DIRECT_BEST_ADAPTER_PT = BASE_FULL_RUN / "stage3_rf_llm/checkpoints/best_adapter.pt"
THINKING_BEST_ADAPTER_PT = PREV_THINKING_RUN / "t2_thinking_llm/checkpoints/best_thinking_adapter.pt"
FOVEA_V1_BEST_SFT_PT = FOVEA_V1_RUN / "f1_fovea_sft/checkpoints/best_fovea_sft.pt"
ZOOM4_OP_PT = PREV_THINKING_RUN / "t1_operator_a_zoom/operator_a_multidepth_zoom4.pt"
ZOOM4_RFF_JSON = PREV_THINKING_RUN / "t1_operator_a_zoom/t1_rff_complete.json"

DIRECT_EVAL_SUMMARY_JSON = BASE_FULL_RUN / "eval_rf_llm/rf_llm_5tasks_summary.json"
TOOL_SFT_EVAL_SUMMARY_JSON = PREV_THINKING_RUN / "eval_thinking/thinking_5tasks_summary.json"
FOVEA_V1_SFT_SUMMARY_JSON = FOVEA_V1_RUN / "eval_fovea/Fovea_SFT_5tasks_summary.json"
FOVEA_V1_GRPO_SUMMARY_JSON = FOVEA_V1_RUN / "eval_fovea/Fovea_GRPO_5tasks_summary.json"

# 5-Node 20xV100-32GB Cluster Configuration (640 GB Total GPU VRAM)
CLUSTER_NODES = ("node06", "node02", "node08", "node09", "node10")
NODE_IP_MAP = {
    "node06": "127.0.0.1",
    "node02": "127.0.0.1",
    "node08": "127.0.0.1",
    "node09": "127.0.0.1",
    "node10": "127.0.0.1",
}
SHARED_PY311_BIN = "python3"
CUDA11_LIBS = "./env/cuda_libs"

NODE_RUNTIME_MAP = {
    "node06": {
        "rt": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/env",
        "base": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
        "py311_bin": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/env/py311/bin/python",
        "host_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node02": {
        "rt": "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/env",
        "base": "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/base",
        "py311_bin": "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/env/py311/bin/python",
        "host_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node08": {
        "rt": "./workspace_home/RadioThink_LM_Stage0A/runtime",
        "base": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
        "py311_bin": "./workspace_home/RadioThink_LM_Stage0A/runtime/py311/bin/python",
        "host_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node09": {
        "rt": "./workspace_home/RadioThink_LM_Stage0A/runtime",
        "base": "./workspace_home/merlin_reproduction_20261202_1545",
        "py311_bin": "./workspace_home/RadioThink_LM_Stage0A/runtime/py311/bin/python",
        "host_py": "/root/miniconda3/envs/sealgpu/bin/python",
    },
    "node10": {
        "rt": "/dev/shm/radiothink_rt_v3/env",
        "base": "/dev/shm/radiothink_rt_v3/base",
        "py311_bin": SHARED_PY311_BIN,
        "host_py": "/root/miniconda3/envs/whisper/bin/python",
    },
    "node01": {
        "rt": "/dev/shm/radiothink_rt_v3/env",
        "base": "/dev/shm/radiothink_rt_v3/base",
        "py311_bin": SHARED_PY311_BIN,
        "host_py": SHARED_PY311_BIN,
    },
    "node04": {
        "rt": "/dev/shm/radiothink_rt_v3/env",
        "base": "/dev/shm/radiothink_rt_v3/base",
        "py311_bin": SHARED_PY311_BIN,
        "host_py": SHARED_PY311_BIN,
    },
}

FORBIDDEN_PATH_TOKENS = (
    "dronerfb_dir/test",
    "twin_dronerf/test",
    "nist/uav",
    "nist_uav",
    "/c11/",
    "_c11_",
)


def assert_not_quarantined(path_s: str) -> None:
    low = str(path_s).replace("\\", "/").lower()
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok in low:
            raise RuntimeError(f"QUARANTINE VIOLATION: attempted access to {path_s}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(p: Path, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def atomic_csv(p: Path, rows) -> None:
    rows = list(rows)
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    fields = list(dict.fromkeys(k for r in rows for k in r.keys())) if rows else ["empty"]
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        if rows:
            w.writerows(rows)
    os.replace(tmp, p)


# ==============================================================================
# 2. Canonical Taxonomy & Pure Academic 260-Token Foveation Vocabulary
# ==============================================================================
SCHEME_NAMES = ("Single_Carrier", "OFDM_MultiCarrier", "CSS_ChirpSpread", "FHSS_FreqHopping")
FAMILY_NAMES = ("ASK_OOK", "PSK", "QAM", "APSK", "FSK_CPM", "AM", "FM", "OFDM_MC", "CSS_CHIRP", "FHSS_BURST")
ORDER_BINS = (0, 2, 4, 8, 16, 32, 64, 128, 256)
HELD_OUT_RML_NAMES = {"8ASK", "32PSK", "64APSK", "32QAM", "128QAM"}

ADJUDICATION_STATES = (
    "IDENTIFIABLE_CLEAN",
    "AMBIGUOUS_LOW_SNR_ORDER",
    "CLOCK_UNKNOWN_NORM_ONLY",
    "COCHANNEL_COLLISION",
    "THERMAL_NOISE_EMPTY",
)

# Disentangled Dual-Domain RF Soft-Token Layout: 65 Time + 8 Fourier + 8 Cyclic = 81 Tokens
NUM_TIME_SOFT_TOKENS = 65
NUM_FOURIER_SOFT_TOKENS = 8
NUM_CYCLIC_SOFT_TOKENS = 8
NUM_RF_SOFT_TOKENS = NUM_TIME_SOFT_TOKENS + NUM_FOURIER_SOFT_TOKENS + NUM_CYCLIC_SOFT_TOKENS  # 81

BASE_QWEN_VOCAB_SIZE = 151672
NUM_PHYS_BINS = 256
PHYS_BIN_TOKENS = tuple(f"<BIN_{i:03d}>" for i in range(NUM_PHYS_BINS))
FOVEA_CONTROL_TOKENS = ("<FOVEATE_SPEC>", "<FOVEATE_TIME>", "<ABSTAIN_ORDER>", "<DIRECT_STOP>")
ALL_FOVEA_SPECIAL_TOKENS = PHYS_BIN_TOKENS + FOVEA_CONTROL_TOKENS  # 260 tokens: IDs 151672..151931
BIN0_TOKEN_ID = BASE_QWEN_VOCAB_SIZE
EXTENDED_FOVEA_VOCAB_SIZE = BASE_QWEN_VOCAB_SIZE + len(ALL_FOVEA_SPECIAL_TOKENS)  # 151932

# Exact Information-Theoretic Bayes-Risk Payoff Constants (used identically in GRPO & Test Audit!)
BAYES_U_EXACT_ORDER = 1.00
BAYES_U_ABSTAIN_FAMILY = 0.64
BAYES_U_WRONG_ORDER = 0.05
BAYES_U_WRONG_FAMILY = -0.20
# Implied Bayes-optimal fine-order confidence threshold: (0.64 - 0.05) / (1.00 - 0.05) = 62.11%

PHYS_PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "fc_norm": (-0.25, 0.25),
    "bw_norm": (0.00, 0.50),
    "sym_rate": (0.00, 0.50),
    "cfo_fine": (-0.005, 0.005),
    "rolloff": (0.00, 1.00),
    "snr_db": (-20.0, 35.0),
    "rff_cos": (-0.40, 1.00),
    "rff_z": (-3.00, 5.00),
}


def phys_value_to_bin_idx(val: float, key: str) -> int:
    vmin, vmax = PHYS_PARAM_RANGES[key]
    u = (float(val) - vmin) / max(vmax - vmin, 1e-12)
    return int(np.clip(round(u * (NUM_PHYS_BINS - 1)), 0, NUM_PHYS_BINS - 1))


def phys_value_to_token(val: float, key: str) -> str:
    return PHYS_BIN_TOKENS[phys_value_to_bin_idx(val, key)]


def phys_bin_idx_to_value(idx: int, key: str) -> float:
    vmin, vmax = PHYS_PARAM_RANGES[key]
    k = int(np.clip(idx, 0, NUM_PHYS_BINS - 1))
    return float(vmin + (k / float(NUM_PHYS_BINS - 1)) * (vmax - vmin))


def phys_probs256_to_expectation(probs_256: np.ndarray, key: str) -> np.ndarray:
    vmin, vmax = PHYS_PARAM_RANGES[key]
    grid = np.linspace(vmin, vmax, NUM_PHYS_BINS, dtype=np.float64)
    p = np.asarray(probs_256, dtype=np.float64)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
    return (p @ grid).astype(np.float64)


# ==============================================================================
# 3. Parameter-Free U(1) Group De-Rotation & Bandwidth Foveation Operator
#    (Driven 100% by the Model's OWN Predicted (fc_hat, bw_hat) — ZERO external estimators!)
# ==============================================================================
_KAISER_TAP_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def apply_group_derotation_filter(
    corrupted_b2l: np.ndarray,
    fc_hat_norm: np.ndarray,
    bw_hat_norm: np.ndarray,
    n_taps: int = 129,
) -> np.ndarray:
    """Pure U(1) frequency-translation inverse + matched lowpass filtering parameterized solely by model predictions."""
    m = len(corrupted_b2l)
    L = corrupted_b2l.shape[2]
    n_ax = np.arange(L, dtype=np.float64)
    out = np.empty_like(corrupted_b2l, dtype=np.float32)
    half_d = (n_taps - 1) // 2

    for i in range(m):
        z_in = corrupted_b2l[i, 0].astype(np.float64) + 1j * corrupted_b2l[i, 1].astype(np.float64)
        z_derot = z_in * np.exp(-1j * 2.0 * math.pi * float(fc_hat_norm[i]) * n_ax)
        f_cut = float(np.clip(0.62 * float(bw_hat_norm[i]), 0.030, 0.450))
        q_cut = round(f_cut * 200.0) / 200.0
        ck = (n_taps, q_cut)
        if ck not in _KAISER_TAP_CACHE:
            _KAISER_TAP_CACHE[ck] = signal.firwin(n_taps, cutoff=q_cut, window=("kaiser", 5.653), fs=1.0).astype(np.float64)
        h_fir = _KAISER_TAP_CACHE[ck]
        z_pad = np.pad(z_derot, (half_d, half_d), mode="reflect")
        z_filt = signal.fftconvolve(z_pad, h_fir, mode="valid")[:L]
        rms = math.sqrt(float(np.mean(np.abs(z_filt) ** 2)))
        z_clean = z_filt / max(rms, 1e-12)
        out[i, 0] = z_clean.real.astype(np.float32)
        out[i, 1] = z_clean.imag.astype(np.float32)
    return out


# ==============================================================================
# 4. Frozen SignalEncoderUnified + DisentangledDualDomainProjector (81 Tokens)
# ==============================================================================
def _sinusoidal_positions(tokens: int, dim: int) -> torch.Tensor:
    index = torch.arange(tokens, dtype=torch.float32)[:, None]
    phase = index * torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)


def _reset_v1_layer(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv1d)):
        nn.init.xavier_uniform_(module.weight.view(module.weight.shape[0], -1))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class TransformerBlockDim(nn.Module):
    def __init__(self, dim: int = 512, n_heads: int = 8):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.n1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.n2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.n2(x))


def build_rate_pair_2d(fs_hz: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    good = known.bool() & torch.isfinite(fs_hz) & (fs_hz > 0)
    safe = torch.where(good, fs_hz, torch.ones_like(fs_hz) * 1.0e6)
    return torch.stack((torch.log10(safe / 1.0e6), good.to(torch.float32)), -1).float()


def build_phys_cond_4d(
    fs_hz: torch.Tensor,
    known: torch.Tensor,
    iq: torch.Tensor,
    burst_len: Optional[torch.Tensor] = None,
    log10_rms_override: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r2 = build_rate_pair_2d(fs_hz, known)
    if burst_len is None:
        len_feat = torch.zeros_like(r2[:, 0])
    else:
        safe_len = torch.clamp(burst_len.float(), min=1024.0, max=1048576.0)
        len_feat = torch.clamp(torch.log10(safe_len / 1024.0), 0.0, 3.0)
    if log10_rms_override is not None:
        rms_feat = torch.clamp(log10_rms_override.float(), -1.5, 1.5)
    else:
        pw = iq.float().square().sum(dim=1).mean(dim=1)
        rms = torch.sqrt(torch.clamp(pw, min=1e-12))
        rms_feat = torch.clamp(torch.log10(rms), -1.5, 1.5)
    return torch.cat((r2, len_feat[:, None], rms_feat[:, None]), dim=-1).float()


class SignalEncoderUnified(nn.Module):
    """Exact Stage-1 7-Source Pretrained 38.23M SignalEncoderUnified (kept 100% frozen)."""
    def __init__(self, cond_dim: int = 4):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(2, 128, 2, 2), nn.GELU(),
            nn.Conv1d(128, 256, 2, 2), nn.GELU(),
            nn.Conv1d(256, 512, 2, 2), nn.GELU(),
        )
        self.blocks = nn.ModuleList(TransformerBlockDim(512, 8) for _ in range(12))
        self.final = nn.LayerNorm(512)
        self.rate = nn.Sequential(nn.Linear(self.cond_dim, 128), nn.GELU(), nn.Linear(128, 512))
        self.register_buffer("pos", _sinusoidal_positions(512, 512), persistent=False)
        self.apply(_reset_v1_layer)

    def local_tokens(self, iq: torch.Tensor) -> torch.Tensor:
        return self.stem(iq).transpose(1, 2)

    def encode_full(
        self,
        iq: torch.Tensor,
        fs_hz: torch.Tensor,
        fs_known: torch.Tensor,
        return_layers=(0, 4, 12),
        burst_len: Optional[torch.Tensor] = None,
        log10_rms_override: Optional[torch.Tensor] = None,
    ):
        cond = build_phys_cond_4d(fs_hz, fs_known, iq, burst_len=burst_len, log10_rms_override=log10_rms_override)
        h = self.local_tokens(iq)
        _, n, _ = h.shape
        states = {0: h} if 0 in return_layers else {}
        c_tok = self.rate(cond.to(h.dtype))[:, None]
        x = torch.cat((c_tok, h + self.pos[:n].to(h.dtype)), dim=1)
        for idx, block in enumerate(self.blocks, 1):
            x = block(x)
            if idx == 12:
                x = self.final(x)
            if idx in return_layers:
                states[idx] = x[:, 1:]
        return dict(layers=states, rate_state=x[:, 0], cond_vec=cond)


class DisentangledDualDomainProjector(nn.Module):
    """Disentangled Time-Frequency-Cyclic Neural Bridge (81 RF Soft Tokens, ZERO external scipy scripts!).

    Resolves the Invariance-Equivariance Tension discovered in Fovea-v1:
      - Tokens  0..64 (65 tokens): Warm-started Time & Multi-Depth Equivariant stream (h_12 + (h_0 || h_4)).
      - Tokens 65..72 ( 8 tokens): Dedicated Unitary Fourier-Coordinate stream (128-bin full & Welch PSD +
                                   multi-temperature soft-attention spectral coordinate moments).
      - Tokens 73..80 ( 8 tokens): Dedicated Unitary Cyclic-Quantile-Phase stream (full 512-bin positive
                                   cyclic spectrum + shift-invariant PSD quantile curves + complex lag phase).
    Concatenating (Time || Fourier || Cyclic) instead of adding (Time + 0.08*Freq) eliminates coordinate aliasing!
    """
    def __init__(self, d_enc: int = 512, d_llm: int = 2560):
        super().__init__()
        # --- Stream A (Tokens 0..64): Time & Shallow-Deep Equivariant Branch (1-to-1 warm-start from Fovea-v1!) ---
        self.b1 = nn.Conv1d(d_enc, 128, kernel_size=1)
        self.b3 = nn.Conv1d(d_enc, 128, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(d_enc, 128, kernel_size=5, padding=2)
        self.b9 = nn.Conv1d(d_enc, 128, kernel_size=9, padding=4)
        self.norm_ms = nn.LayerNorm(512)
        self.downsample = nn.Sequential(nn.Conv1d(512, 1024, kernel_size=2, stride=2), nn.GELU())
        self.cond_gate = nn.Sequential(nn.Linear(d_enc, 1024), nn.GELU())
        self.global_tok = nn.Sequential(nn.Linear(d_enc * 3, 1024), nn.LayerNorm(1024), nn.GELU())
        self.out_mlp = nn.Sequential(
            nn.Linear(1024, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

        self.equiv_norm = nn.LayerNorm(d_enc * 2)
        self.equiv_conv = nn.Sequential(
            nn.Conv1d(d_enc * 2, 512, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(512, 1024, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.equiv_global = nn.Sequential(nn.Linear(d_enc * 4, 1024), nn.LayerNorm(1024), nn.GELU())
        self.equiv_gate = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        # --- Unitary Basis Buffers (zero parameters, exact orthogonal Fourier grids) ---
        self.register_buffer("hann1024", torch.hann_window(1024, periodic=True, dtype=torch.float32), persistent=False)
        self.register_buffer("hann256", torch.hann_window(256, periodic=True, dtype=torch.float32), persistent=False)
        self.register_buffer("f_coord128", torch.linspace(-0.49609375, 0.49609375, 128, dtype=torch.float32), persistent=False)

        # --- Stream B (Tokens 65..72): Dedicated Unitary Fourier-Coordinate Neural Branch (8 tokens) ---
        # Direct coordinate-preserving MLP over [psd128 || welch128 || soft_coord_moments_20] = 276 dims
        fourier_in_dim = 128 + 128 + 20
        self.fourier_mlp = nn.Sequential(
            nn.LayerNorm(fourier_in_dim),
            nn.Linear(fourier_in_dim, 768),
            nn.GELU(),
            nn.Linear(768, NUM_FOURIER_SOFT_TOKENS * d_enc),
        )
        self.fourier_conv = nn.Sequential(
            nn.Conv1d(5, 192, kernel_size=7, stride=4, padding=3),  # 128 -> 32
            nn.GELU(),
            nn.Conv1d(192, d_enc, kernel_size=5, stride=4, padding=2),  # 32 -> 8
            nn.GELU(),
        )
        self.fourier_attn = TransformerBlockDim(dim=d_enc, n_heads=8)
        self.fourier_out_mlp = nn.Sequential(
            nn.Linear(d_enc, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

        # --- Stream C (Tokens 73..80): Dedicated Unitary Cyclic-Quantile-Phase Neural Branch (8 tokens) ---
        # High-res 512-bin positive cyclic spectrum + 256-bin |z| cyclic + 64+64 shift-invariant PSD quantiles + 102 lag/moment features = 998 dims
        cyclic_in_dim = 512 + 256 + 64 + 64 + 102
        self.cyclic_mlp = nn.Sequential(
            nn.LayerNorm(cyclic_in_dim),
            nn.Linear(cyclic_in_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, NUM_CYCLIC_SOFT_TOKENS * d_enc),
        )
        self.cyclic_conv = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=9, stride=8, padding=4),  # 512 -> 64
            nn.GELU(),
            nn.Conv1d(128, d_enc, kernel_size=9, stride=8, padding=4),  # 64 -> 8
            nn.GELU(),
        )
        self.cyclic_attn = TransformerBlockDim(dim=d_enc, n_heads=8)
        self.cyclic_out_mlp = nn.Sequential(
            nn.Linear(d_enc, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

    def _compute_disentangled_unitary_tensors(self, iq_b2l: torch.Tensor, cond_b4: torch.Tensor):
        xf = iq_b2l.float()
        bsz = xf.shape[0]
        zr, zi = xf[:, 0], xf[:, 1]
        zc = torch.complex(zr, zi)  # [B, 1024]

        # 1. Full 1024-pt Hann Unitary Periodogram -> 128 frequency bins & 64 sorted quantiles
        w1024 = self.hann1024
        w1024_norm = float(w1024.square().sum().item())
        sp1024 = torch.fft.fftshift(torch.fft.fft(zc * w1024[None, :], dim=-1), dim=-1)
        p1024 = (sp1024.real.square() + sp1024.imag.square()) / max(w1024_norm, 1e-6)
        log_p1024 = 0.1 * torch.log10(torch.clamp(p1024, min=1e-7))
        psd128 = log_p1024.reshape(bsz, 128, 8).mean(dim=-1)
        p1024_sort, _ = torch.sort(log_p1024, dim=-1)
        psd_q64 = p1024_sort.reshape(bsz, 64, 16).mean(dim=-1)

        # 2. Smooth Multi-Segment 256-pt Hann Welch PSD (step=64 -> 13 segments) -> 128 bins & 64 sorted quantiles
        w256 = self.hann256
        w256_norm = float(w256.square().sum().item())
        segs256 = zc.unfold(1, 256, 64) * w256[None, None, :]  # [B, 13, 256]
        sp256 = torch.fft.fftshift(torch.fft.fft(segs256, dim=-1), dim=-1)
        pw256 = (sp256.real.square() + sp256.imag.square()).mean(dim=1) / max(w256_norm, 1e-6)
        log_pw256 = 0.1 * torch.log10(torch.clamp(pw256, min=1e-7))
        welch128 = log_pw256.reshape(bsz, 128, 2).mean(dim=-1)
        pw256_sort, _ = torch.sort(log_pw256, dim=-1)
        welch_q64 = pw256_sort.reshape(bsz, 64, 4).mean(dim=-1)

        # 3. Conjugate-Squared Spectrum z[n]^2 & Lag-1 Differential Spectrum z[n]*conj(z[n-1]) (128 bins each)
        z2_segs = (zc * zc).unfold(1, 256, 128) * w256[None, None, :]
        sp_z2 = torch.fft.fftshift(torch.fft.fft(z2_segs, dim=-1), dim=-1)
        conj128 = (0.1 * torch.log10(torch.clamp((sp_z2.real.square() + sp_z2.imag.square()).mean(dim=1) / max(w256_norm, 1e-6), min=1e-7))).reshape(bsz, 128, 2).mean(dim=-1)

        dz = F.pad(zc[:, 1:] * torch.conj(zc[:, :-1]), (1, 0))
        dz_segs = dz.unfold(1, 256, 128) * w256[None, None, :]
        sp_dz = torch.fft.fftshift(torch.fft.fft(dz_segs, dim=-1), dim=-1)
        dphi128 = (0.1 * torch.log10(torch.clamp((sp_dz.real.square() + sp_dz.imag.square()).mean(dim=1) / max(w256_norm, 1e-6), min=1e-7))).reshape(bsz, 128, 2).mean(dim=-1)

        # 4. Multi-Temperature Differentiable Soft-Attention Spectral Coordinate Moments (20 dims, ZERO peak-picking!)
        f_grid = self.f_coord128[None, :]  # [1, 128]
        # Subtract 25th-percentile noise floor smoothly before softmax temperature pooling
        floor_est = welch_q64[:, 16:17]
        p_above = F.relu(welch128 - floor_est)
        soft_moms = []
        for tau in (4.0, 12.0, 28.0, 60.0, 120.0):
            wt = F.softmax(tau * p_above, dim=-1)  # [B, 128]
            mu_f = (wt * f_grid).sum(dim=-1)
            df = f_grid - mu_f[:, None]
            var_f = (wt * df.square()).sum(dim=-1)
            std_f = torch.sqrt(torch.clamp(var_f, min=1e-8))
            skew_f = (wt * (df ** 3)).sum(dim=-1) / torch.clamp(std_f ** 3, min=1e-6)
            kurt_f = torch.clamp((wt * (df ** 4)).sum(dim=-1) / torch.clamp(var_f.square(), min=1e-8), 0.0, 12.0) / 12.0
            soft_moms.extend([mu_f, std_f, torch.clamp(skew_f, -3.0, 3.0) / 3.0, kurt_f])
        soft_coord_20 = torch.stack(soft_moms, dim=-1)  # [B, 20]

        f_ch = self.f_coord128[None, :].expand(bsz, -1)
        fourier_5x128 = torch.stack([psd128, welch128, conj128, dphi128, f_ch], dim=1)  # [B, 5, 128]
        fourier_flat = torch.cat([psd128, welch128, soft_coord_20], dim=-1)  # [B, 276]

        # 5. Full-Resolution Positive Cyclic Spectra (alpha in (0, 0.5], 512 bins for |z|^2 + 256 bins for |z|)
        env2 = zr.square() + zi.square()
        cyc2 = torch.fft.rfft((env2 - env2.mean(dim=-1, keepdim=True)) * w1024[None, :], n=1024, dim=-1)[:, 1:513]
        cyc2_512 = 0.1 * torch.log10(torch.clamp((cyc2.real.square() + cyc2.imag.square()) / 1024.0, min=1e-7))

        env1 = torch.sqrt(torch.clamp(env2, min=1e-8))
        cyc1 = torch.fft.rfft((env1 - env1.mean(dim=-1, keepdim=True)) * w1024[None, :], n=1024, dim=-1)[:, 1:257]
        cyc1_256 = 0.1 * torch.log10(torch.clamp((cyc1.real.square() + cyc1.imag.square()) / 1024.0, min=1e-7))

        # 6. Non-Data-Aided m-th Power Complex Lag Correlations & Higher-Order Moments (96 + 6 = 102 dims)
        zc_unit = zc / torch.clamp(env1, min=1e-4)
        phs_feats = []
        for m_pow in (1, 2, 4, 8):
            zm = zc_unit ** m_pow
            for lag in (1, 2, 4, 8, 16, 32, 64, 128):
                r_lag = (zm[:, lag:] * torch.conj(zm[:, :-lag])).mean(dim=-1)
                phs_feats.append(r_lag.real)
                phs_feats.append(r_lag.imag)
                phs_feats.append(torch.clamp(torch.angle(r_lag) / (2.0 * math.pi * m_pow * lag) * 150.0, -2.0, 2.0))

        lrms = torch.clamp(torch.log10(torch.clamp(cond_b4[:, 3].float(), min=1e-5)), -3.0, 1.0)
        fsk = cond_b4[:, 1].float()
        logn = torch.clamp(torch.log10(torch.clamp(cond_b4[:, 2].float(), min=1024.0) / 1024.0), 0.0, 3.0)
        e_mean = torch.clamp(env2.mean(dim=-1), min=1e-6)
        e_std = torch.clamp(env2.std(dim=-1) / e_mean, 0.0, 3.0)
        m20_abs2 = (zc * zc).mean(dim=-1).abs().square()
        m42 = env2.square().mean(dim=-1)
        c42_mom = torch.clamp((m42 - 2.0 * e_mean.square() - m20_abs2).abs() / e_mean.square(), 0.0, 2.5)
        p_norm = pw256 / torch.clamp(pw256.sum(dim=-1, keepdim=True), min=1e-9)
        spec_ent = -(p_norm * torch.log(torch.clamp(p_norm, min=1e-9))).sum(dim=-1) / math.log(256.0)
        glob_6 = torch.stack([lrms, fsk, logn, e_std, c42_mom, spec_ent], dim=-1)  # [B, 6]

        phs_102 = torch.cat([torch.stack(phs_feats, dim=-1), glob_6], dim=-1)  # [B, 102]
        cyclic_flat = torch.cat([cyc2_512, cyc1_256, psd_q64, welch_q64, phs_102], dim=-1)  # [B, 998]
        return fourier_5x128, fourier_flat, cyc2_512[:, None, :], cyclic_flat

    def forward(
        self,
        iq_b2l: torch.Tensor,
        cond_b4: torch.Tensor,
        h_0: torch.Tensor,
        h_4: torch.Tensor,
        h_12: torch.Tensor,
        rate_state: torch.Tensor,
    ) -> torch.Tensor:
        bsz = iq_b2l.shape[0]
        # 1. Time & Multi-Depth Equivariant Tokens (65 tokens: [0..64])
        ht = h_12.transpose(1, 2)
        ms = F.gelu(torch.cat([self.b1(ht), self.b3(ht), self.b5(ht), self.b9(ht)], dim=1))
        ms = self.norm_ms((ms + ht).transpose(1, 2)).transpose(1, 2)
        seq64_base = self.downsample(ms).transpose(1, 2) + self.cond_gate(rate_state)[:, None, :]
        v12, m12 = torch.var_mean(h_12, dim=1, unbiased=False)
        g_base = self.global_tok(torch.cat([m12, (v12 + 1e-8).sqrt(), rate_state], dim=-1))[:, None, :]
        all65_base = torch.cat([g_base, seq64_base], dim=1)  # [B, 65, 1024]

        h_eq = self.equiv_norm(torch.cat([h_0, h_4], dim=-1))
        seq64_eq = self.equiv_conv(h_eq.transpose(1, 2)).transpose(1, 2)
        veq, meq = torch.var_mean(h_eq, dim=1, unbiased=False)
        g_eq = self.equiv_global(torch.cat([meq, (veq + 1e-8).sqrt()], dim=-1))[:, None, :]
        all65_eq = torch.cat([g_eq, seq64_eq], dim=1)
        time65 = self.out_mlp(all65_base + torch.tanh(self.equiv_gate) * all65_eq)  # [B, 65, 2560]

        # 2. Disentangled Unitary Fourier-Coordinate Tokens (8 tokens: [65..72])
        fourier_5x128, fourier_flat, cyc_1x512, cyclic_flat = self._compute_disentangled_unitary_tensors(iq_b2l, cond_b4)
        f_tok = self.fourier_mlp(fourier_flat).view(bsz, NUM_FOURIER_SOFT_TOKENS, -1) + self.fourier_conv(fourier_5x128).transpose(1, 2)
        f_tok = self.fourier_attn(f_tok)
        fourier8 = self.fourier_out_mlp(f_tok)  # [B, 8, 2560]

        # 3. Disentangled Unitary Cyclic-Quantile-Phase Tokens (8 tokens: [73..80])
        c_tok = self.cyclic_mlp(cyclic_flat).view(bsz, NUM_CYCLIC_SOFT_TOKENS, -1) + self.cyclic_conv(cyc_1x512).transpose(1, 2)
        c_tok = self.cyclic_attn(c_tok)
        cyclic8 = self.cyclic_out_mlp(c_tok)  # [B, 8, 2560]

        return torch.cat([time65, fourier8, cyclic8], dim=1)  # [B, 81, 2560] FP32


# ==============================================================================
# 5. v3 Additions: Metadata-Invariance Policy, Hardware-Impairment Augmentation,
#    and Model-Steered Sub-Band Carrier Refinement
# ==============================================================================
V2_RUN = SHARED_ROOT / "RadioThink_Full_v1/fovea_grpo_v2_20261213T013000Z"
V2_BEST_SFT_PT = V2_RUN / "f1_fovea_sft/checkpoints/best_fovea_sft.pt"
V2_BEST_GRPO_PT = V2_RUN / "f2_bayes_grpo/checkpoints/best_fovea_grpo.pt"
B210_RUN = SHARED_ROOT / "RadioThink_Full_v1/usrp_b210_ota_20261215"

META_FS_SET_HZ = (0.5e6, 1.0e6, 2.0e6, 4.0e6, 5.0e6, 8.0e6, 10.0e6, 12.5e6, 15.36e6, 20.0e6,
                  25.0e6, 30.72e6, 40.0e6, 50.0e6, 61.44e6, 100.0e6)
META_LOG10_RMS_RANGE = (-2.6, 0.2)
META_LOG10_LEN_RANGE = (math.log10(1024.0), math.log10(262144.0))
# Neutral evaluation protocol (identical metadata for every class; only the clock flag keeps its definitional value)
NEUTRAL_META = {"fs_hz": 2.0e6, "clean_len": 4096.0, "rms": 0.05}


def format_phy_prompt(fs_hz: float, fsk: int, clen: int, rms: float, task_body: str) -> str:
    fs_s = f"{float(fs_hz) / 1e6:.4f}MHz" if (int(fsk) and float(fs_hz) > 0) else "UNKNOWN"
    return f"[PHY] fs={fs_s}; clk={int(fsk)}; N={int(clen)}; rms={float(rms):.4f}\n[TASK] {task_body}"


def task_body_of(prompt: str) -> str:
    return prompt.split("[TASK] ", 1)[1] if "[TASK] " in prompt else prompt


def randomize_meta(rng: np.random.Generator, clock_unknown: Optional[bool] = None) -> Tuple[float, int, int, float]:
    """Class-independent metadata draw. clock_unknown: True -> fsk=0, False -> fsk=1, None -> Bernoulli(0.5)."""
    if clock_unknown is None:
        clock_unknown = bool(rng.random() < 0.5)
    if clock_unknown:
        fs, fsk = 0.0, 0
    else:
        fs, fsk = float(META_FS_SET_HZ[int(rng.integers(0, len(META_FS_SET_HZ)))]), 1
    clen = int(round(10.0 ** rng.uniform(*META_LOG10_LEN_RANGE)))
    rms = float(10.0 ** rng.uniform(*META_LOG10_RMS_RANGE))
    return fs, fsk, clen, rms


def neutralize_cond(cond_b4: np.ndarray) -> np.ndarray:
    c = np.array(cond_b4, dtype=np.float32, copy=True)
    known = c[:, 1] > 0.5
    c[known, 0] = NEUTRAL_META["fs_hz"]
    c[~known, 0] = 0.0
    c[:, 2] = NEUTRAL_META["clean_len"]
    c[:, 3] = NEUTRAL_META["rms"]
    return c


def hw_augment_np(iq_2xl: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Label-preserving RF front-end impairment augmentation (PA AM/AM+AM/PM, IQ imbalance, DC, phase noise)."""
    z = iq_2xl[0].astype(np.float64) + 1j * iq_2xl[1].astype(np.float64)
    rms0 = math.sqrt(max(float(np.mean(np.abs(z) ** 2)), 1e-12))
    x = z / rms0
    L = x.shape[0]
    if rng.random() < 0.6:
        a = np.abs(x)
        p = rng.uniform(1.0, 3.0)
        asat = rng.uniform(0.9, 2.2)
        g = 1.0 / (1.0 + (a / asat) ** (2.0 * p)) ** (1.0 / (2.0 * p))
        r2 = (a / asat) ** 2
        phi = rng.uniform(0.0, 0.35) * r2 / (1.0 + r2)
        x = x * g * np.exp(1j * phi)
    if rng.random() < 0.6:
        eps = rng.uniform(-0.08, 0.08)
        th = math.radians(rng.uniform(-5.0, 5.0))
        i_c, q_c = x.real, x.imag
        x = (1.0 + eps) * i_c + 1j * (1.0 - eps) * (q_c * math.cos(th) + i_c * math.sin(th))
    if rng.random() < 0.5:
        x = x + complex(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05))
    if rng.random() < 0.5:
        x = x * np.exp(1j * np.cumsum(rng.normal(0.0, rng.uniform(0.0, 0.006), L)))
    x = x / max(math.sqrt(float(np.mean(np.abs(x) ** 2))), 1e-12) * rms0
    return np.stack([x.real, x.imag], 0).astype(np.float32)


def hw_augment_batch(iq_b2l: np.ndarray, flags: np.ndarray, rng: np.random.Generator, p: float = 0.5) -> np.ndarray:
    out = np.array(iq_b2l, dtype=np.float32, copy=True)
    for i in range(len(out)):
        if bool(flags[i]) and rng.random() < p:
            out[i] = hw_augment_np(out[i], rng)
    return out


def refine_fc_in_band(iq_2xl: np.ndarray, fc0: float, bw0: float, nfft: int = 8192, seg: int = 256) -> float:
    """Model-steered sub-band carrier refinement: the model's coarse (fc0, bw0) defines a search region; a
    band-energy matched detector on a zero-padded Welch periodogram plus a floor-removed in-band centroid
    returns the fine carrier estimate."""
    z = iq_2xl[0].astype(np.float64) + 1j * iq_2xl[1].astype(np.float64)
    L = z.shape[0]
    w = np.hanning(seg)
    acc = np.zeros(nfft)
    cnt = 0
    for st in range(0, L - seg + 1, seg // 2):
        acc += np.abs(np.fft.fft(z[st:st + seg] * w, n=nfft)) ** 2
        cnt += 1
    psd = np.fft.fftshift(acc / max(cnt, 1))
    f = np.fft.fftshift(np.fft.fftfreq(nfft))
    df = 1.0 / nfft
    bw_eff = float(np.clip(bw0, 0.02, 0.48))
    half_w = max(1, int(round(0.5 * bw_eff / df)))
    cs = np.concatenate([[0.0], np.cumsum(psd)])
    rad = max(0.02, 0.75 * bw_eff)
    k_lo = max(int(np.searchsorted(f, fc0 - rad)), half_w)
    k_hi = min(int(np.searchsorted(f, fc0 + rad)), nfft - half_w - 1)
    if k_hi <= k_lo:
        return float(fc0)
    ks = np.arange(k_lo, k_hi + 1)
    energy = cs[ks + half_w + 1] - cs[ks - half_w]
    k_best = int(ks[np.argmax(energy)])
    sl = slice(k_best - half_w, k_best + half_w + 1)
    wts = np.clip(psd[sl] - np.percentile(psd, 20), 0.0, None)
    if wts.sum() <= 0:
        return float(f[k_best])
    return float(np.clip(np.sum(wts * f[sl]) / np.sum(wts), -0.25, 0.25))


def refine_fc_batch(iq_b2l: np.ndarray, fc0: np.ndarray, bw0: np.ndarray) -> np.ndarray:
    return np.array([refine_fc_in_band(iq_b2l[i], float(fc0[i]), float(bw0[i])) for i in range(len(fc0))], dtype=np.float64)


def encoder_tensor_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode("utf-8"))
        arr = np.ascontiguousarray(v.detach().cpu().numpy())
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()
