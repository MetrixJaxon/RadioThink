"""Central configuration, node runtime maps, 256-bin physical quantizer,
deterministic NCO+Kaiser DSP operator, and unified physics-conditioned SignalEncoder
for RadioThink_Full_v1 (16xV100-32GB Multi-Node Single-Loss Full Training System).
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
# 1. Read-Only Upstream Paths & Quarantine Guard
# ==============================================================================
SHARED_ROOT = Path("./workspace_data")
CLEAN_ROOT = SHARED_ROOT / "RadioThink_DSP_Clean_v1"
UNIFIED_CLEAN_PARQUET = CLEAN_ROOT / "unified_corpus_v1_20261211T160000Z/catalog/unified_7source_clean_bursts.parquet"

VERIFY_PREV_DIR = SHARED_ROOT / "RadioThink_DSP_Verify_v1/verify_20261211T171000Z"
PREV_NOISE_BANK = VERIFY_PREV_DIR / "cache/clean_noise_bank.npy"
PREV_VAL_PANELS = VERIFY_PREV_DIR / "val_panels"
PREV_RREB_INPUTS = VERIFY_PREV_DIR / "cache/rreb_inputs"

CORPUS_V1_ROOT = SHARED_ROOT / "RadioThink_Corpus_v1"
CORPUS_V2_ROOT = SHARED_ROOT / "RadioThink_Corpus_v2"
CORPUS_V1_REC = CORPUS_V1_ROOT / "manifests/recordings.parquet"
CORPUS_V1_CAPTION_HOLDOUT = CORPUS_V1_ROOT / "manifests/caption_holdout.json"
CORPUS_V2_META = CORPUS_V2_ROOT / "manifests/research_metadata.parquet"
CSPB_TRUTH_TXT = SHARED_ROOT / "CSPB.ML.2018R2/signal_record_C_2023.txt"

FOUNDATION_V1_ROOT = SHARED_ROOT / "RadioThink_Foundation_v1/pilot_20261207_1224"
RREB_MAN = FOUNDATION_V1_ROOT / "evaluation/RREB_v1/rreb_20261207_2216/manifests"
F0_ENCODER_PT = FOUNDATION_V1_ROOT / "checkpoints/seed42_unupdated/encoder.pt"
F0_FILE_SHA256 = "b3a76a8a4a6e42779b188e841eed23d82005dec5d68084abc1f5359b7a98dfef"
F0_TENSOR_SHA256 = "23f97448061bec2a843323de0257ed08b7add69c44c76dc0ebd3f46ea369c07b"

# 4-Node 16xV100-32GB Cluster Topology (Never touch node03!)
CLUSTER_NODES = ("node06", "node02", "node08", "node09")
NODE_IP_MAP = {
    "node06": "127.0.0.1",
    "node02": "127.0.0.1",
    "node08": "127.0.0.1",
    "node09": "127.0.0.1",
}
NODE_RUNTIME_MAP = {
    "node06": {
        "rt": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/env",
        "base": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
        "sealgpu_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node02": {
        "rt": "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/env",
        "base": "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/base",
        "sealgpu_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node08": {
        "rt": "./workspace_home/RadioThink_LM_Stage0A/runtime",
        "base": "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
        "sealgpu_py": "/usr/local/anaconda3/envs/sealgpu/bin/python",
    },
    "node09": {
        "rt": "./workspace_home/RadioThink_LM_Stage0A/runtime",
        "base": "./workspace_home/merlin_reproduction_20261202_1545",
        "sealgpu_py": "/root/miniconda3/envs/sealgpu/bin/python",
    },
}
CUDA11_LIBS = "./env/cuda_libs"

CLEAN_SOURCES_7 = (
    "radioml",
    "nist",
    "dronerfa",
    "dronerfb",
    "cspb2018r2",
    "lora_indoor",
    "powder_pcp",
)
SRC_TO_IDX = {s: i for i, s in enumerate(CLEAN_SOURCES_7)}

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
# 2. Canonical 3-Level Modulation Hierarchy & 5-State Identifiability Taxonomy
#    (100% matched to locked val_panels/task1_hierarchy_panel.npz & task5_adjudication_panel.npz!)
# ==============================================================================
SCHEME_NAMES = ("Single_Carrier", "OFDM_MultiCarrier", "CSS_ChirpSpread", "FHSS_FreqHopping")
FAMILY_NAMES = ("ASK_OOK", "PSK", "QAM", "APSK", "FSK_CPM", "AM", "FM", "OFDM_MC", "CSS_CHIRP", "FHSS_BURST")
ORDER_BINS = (0, 2, 4, 8, 16, 32, 64, 128, 256)
HELD_OUT_RML_NAMES = {"8ASK", "32PSK", "64APSK", "32QAM", "128QAM"}

RML24_CANONICAL = (
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM", "128QAM",
    "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM", "GMSK", "OQPSK",
)

# Map each RadioML class name -> (scheme_id, family_id, order_val)
def rml_name_to_hierarchy(cname: str) -> Tuple[int, int, int]:
    if cname == "OOK":
        return 0, 0, 2
    if "ASK" in cname:
        return 0, 0, int(cname.replace("ASK", ""))
    if cname == "BPSK":
        return 0, 1, 2
    if cname in ("QPSK", "OQPSK"):
        return 0, 1, 4
    if "PSK" in cname and "APSK" not in cname:
        return 0, 1, int(cname.replace("PSK", ""))
    if "QAM" in cname:
        return 0, 2, int(cname.replace("QAM", ""))
    if "APSK" in cname:
        return 0, 3, int(cname.replace("APSK", ""))
    if cname == "GMSK":
        return 0, 4, 2
    if cname.startswith("AM-"):
        return 0, 5, 0
    if cname == "FM":
        return 0, 6, 0
    raise ValueError(f"Unknown RadioML class: {cname}")

CSPB_MOD_MAP = {
    "bpsk": (0, 1, 2, "BPSK"),
    "qpsk": (0, 1, 4, "QPSK"),
    "dqpsk": (0, 1, 4, "DQPSK"),
    "8psk": (0, 1, 8, "8PSK"),
    "msk": (0, 4, 2, "MSK"),
    "16qam": (0, 2, 16, "16QAM"),
    "64qam": (0, 2, 64, "64QAM"),
    "256qam": (0, 2, 256, "256QAM"),
}

ADJUDICATION_STATES = (
    "IDENTIFIABLE_CLEAN",
    "AMBIGUOUS_LOW_SNR_ORDER",
    "CLOCK_UNKNOWN_NORM_ONLY",
    "COCHANNEL_COLLISION",
    "THERMAL_NOISE_EMPTY",
)


# ==============================================================================
# 3. Dedicated 256-Bin Physical Quantizer (<BIN_000> .. <BIN_255>)
#    Enables 100% Single Cross-Entropy RF-LLM Training with Sub-Bin Expectation!
# ==============================================================================
BASE_QWEN_VOCAB_SIZE = 151672
NUM_PHYS_BINS = 256
PHYS_BIN_TOKENS = tuple(f"<BIN_{i:03d}>" for i in range(NUM_PHYS_BINS))
EXTRA_ACTION_TOKENS = ("<CALL_DSP>", "<CALL_RFF>")
ALL_NEW_SPECIAL_TOKENS = PHYS_BIN_TOKENS + EXTRA_ACTION_TOKENS  # 258 tokens: IDs 151672..151929
BIN0_TOKEN_ID = BASE_QWEN_VOCAB_SIZE
CALL_DSP_TOKEN_ID = BASE_QWEN_VOCAB_SIZE + 256
CALL_RFF_TOKEN_ID = BASE_QWEN_VOCAB_SIZE + 257
EXTENDED_VOCAB_SIZE = BASE_QWEN_VOCAB_SIZE + len(ALL_NEW_SPECIAL_TOKENS)  # 151930

PHYS_PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "fc_norm": (-0.25, 0.25),      # step = 0.00196 cycles/sample
    "bw_norm": (0.00, 0.50),       # step = 0.00196 cycles/sample
    "sym_rate": (0.00, 0.50),      # step = 0.00196 symbols/sample
    "cfo_fine": (-0.005, 0.005),   # step = 0.000039 cycles/sample (CSPB ultra-fine CFO!)
    "rolloff": (0.00, 1.00),       # step = 0.00392
    "snr_db": (-20.0, 35.0),       # step = 0.2157 dB
    "rff_cos": (-0.20, 1.00),      # step = 0.00471 cosine similarity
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
    """Sub-bin continuous expectation decoding over softmax(logits_256): sum_k p_k * v_k."""
    vmin, vmax = PHYS_PARAM_RANGES[key]
    grid = np.linspace(vmin, vmax, NUM_PHYS_BINS, dtype=np.float64)
    p = np.asarray(probs_256, dtype=np.float64)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-12)
    return (p @ grid).astype(np.float64)


# ==============================================================================
# 4. Built-in Zero-Parameter Deterministic DSP Waveform Recovery Operator
# ==============================================================================
_KAISER_TAP_CACHE: Dict[Tuple[int, float], np.ndarray] = {}


def deterministic_dsp_recovery_operator(
    corrupted_b2l: np.ndarray,
    fc_hat_norm: np.ndarray,
    bw_hat_norm: np.ndarray,
    n_taps: int = 129,
) -> np.ndarray:
    """Built-in Zero-Parameter Physical Operator B:
    NCO Complex De-Rotation exp(-j 2pi fc_hat n) + 129-Tap Odd Linear-Phase Kaiser FIR (60 dB stopband).
    """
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
# 5. Stage II Physics-Conditioned SignalEncoderUnified (38.23M Params)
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


class TransformerBlock512(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = nn.LayerNorm(512)
        self.qkv = nn.Linear(512, 1536)
        self.out = nn.Linear(512, 512)
        self.n2 = nn.LayerNorm(512)
        self.ff = nn.Sequential(nn.Linear(512, 2048), nn.GELU(), nn.Linear(2048, 512))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(b, t, 3, 8, 64).permute(2, 0, 3, 1, 4).unbind()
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
    def __init__(self, cond_dim: int = 4):
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(2, 128, 2, 2), nn.GELU(),
            nn.Conv1d(128, 256, 2, 2), nn.GELU(),
            nn.Conv1d(256, 512, 2, 2), nn.GELU(),
        )
        self.blocks = nn.ModuleList(TransformerBlock512() for _ in range(12))
        self.final = nn.LayerNorm(512)
        self.rate = nn.Sequential(nn.Linear(self.cond_dim, 128), nn.GELU(), nn.Linear(128, 512))
        self.register_buffer("pos", _sinusoidal_positions(512, 512), persistent=False)
        self.apply(_reset_v1_layer)

    def load_from_f0_state_dict(self, f0_sd: Dict[str, torch.Tensor]) -> None:
        if self.cond_dim == 2:
            self.load_state_dict(f0_sd, strict=True)
            return
        adapted = dict(f0_sd)
        w2 = f0_sd["rate.0.weight"]
        w4 = torch.zeros((128, self.cond_dim), dtype=w2.dtype)
        w4[:, :2] = w2
        adapted["rate.0.weight"] = w4
        self.load_state_dict(adapted, strict=True)

    def local_tokens(self, iq: torch.Tensor) -> torch.Tensor:
        return self.stem(iq).transpose(1, 2)

    def forward_with_cond(self, iq: torch.Tensor, cond_vec: torch.Tensor, return_layers=(12,)) -> Dict[int, torch.Tensor]:
        h = self.local_tokens(iq)
        n = h.shape[1]
        states = {0: h} if 0 in return_layers else {}
        c_tok = self.rate(cond_vec.to(h.dtype))[:, None]
        x = torch.cat((c_tok, h + self.pos[:n].to(h.dtype)), dim=1)
        for idx, block in enumerate(self.blocks, 1):
            x = block(x)
            if idx == 12:
                x = self.final(x)
            if idx in return_layers:
                states[idx] = x[:, 1:]
        return states

    def encode_full(
        self,
        iq: torch.Tensor,
        fs_hz: torch.Tensor,
        fs_known: torch.Tensor,
        return_layers=(12,),
        burst_len: Optional[torch.Tensor] = None,
        log10_rms_override: Optional[torch.Tensor] = None,
    ):
        if self.cond_dim == 2:
            cond = build_rate_pair_2d(fs_hz, fs_known)
        else:
            cond = build_phys_cond_4d(fs_hz, fs_known, iq, burst_len=burst_len, log10_rms_override=log10_rms_override)
        h = self.local_tokens(iq)
        b, n, _ = h.shape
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


def encoder_tensor_sha256(module: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode("utf-8"))
        arr = np.ascontiguousarray(v.detach().cpu().numpy())
        h.update(memoryview(arr).cast("B"))
    return h.hexdigest()
