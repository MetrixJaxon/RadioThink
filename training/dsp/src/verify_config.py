"""Central configuration, read-only path guards, SHA-256 helpers, and unified encoder definitions
for RadioThink_DSP_Verify_v1 offline controlled verification experiment.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Read-only upstream paths (STRICTLY NEVER MODIFIED)
SHARED_ROOT = Path("./workspace_data")
CORPUS_V1_ROOT = SHARED_ROOT / "RadioThink_Corpus_v1"
CORPUS_V2_ROOT = SHARED_ROOT / "RadioThink_Corpus_v2"
CORPUS_V1_REC = CORPUS_V1_ROOT / "manifests/recordings.parquet"
CORPUS_V1_CAPTION_HOLDOUT = CORPUS_V1_ROOT / "manifests/caption_holdout.json"
CORPUS_V2_INC_REC = CORPUS_V2_ROOT / "manifests/increment_recordings_audited.parquet"
CORPUS_V2_META = CORPUS_V2_ROOT / "manifests/research_metadata.parquet"
CSPB_TRUTH_TXT = SHARED_ROOT / "CSPB.ML.2018R2/signal_record_C_2023.txt"
CSPB_TRUTH_SHA256 = "b87a57c7d9bbc1da3959439dc3b83924dcc188b83469d37b6c7a2508fe1d1e2a"

CLEAN_ROOT = SHARED_ROOT / "RadioThink_DSP_Clean_v1"
UNIFIED_CLEAN_PARQUET = CLEAN_ROOT / "unified_corpus_v1_20261211T160000Z/catalog/unified_7source_clean_bursts.parquet"

FOUNDATION_V1_ROOT = SHARED_ROOT / "RadioThink_Foundation_v1/pilot_20261207_1224"
RREB_ROOT = FOUNDATION_V1_ROOT / "evaluation/RREB_v1/rreb_20261207_2216"
RREB_MAN = RREB_ROOT / "manifests"
RREB_CACHE_NODE09 = Path("./workspace_home/RadioThink_RREB_cache/rreb_20261207_2216")

FOUNDATION_V2_ROOT = SHARED_ROOT / "RadioThink_Foundation_v2/controlled_20261208_0004"
FOUNDATION_V3_EVAL_ROOT = SHARED_ROOT / "RadioThink_Foundation_v3/f0_formal_epoch_20261208_1040/final_eval_20261208T142916Z"

# Historical baseline encoder checkpoints (READ-ONLY)
F0_ENCODER_PT = FOUNDATION_V1_ROOT / "checkpoints/seed42_unupdated/encoder.pt"
F0_FILE_SHA256 = "b3a76a8a4a6e42779b188e841eed23d82005dec5d68084abc1f5359b7a98dfef"
F0_TENSOR_SHA256 = "23f97448061bec2a843323de0257ed08b7add69c44c76dc0ebd3f46ea369c07b"

V2_B_16K_PT = FOUNDATION_V2_ROOT / "experiments/B/checkpoints/step_00016384/encoder.pt"
V2_B_16K_FILE_SHA = "1b114404b1894a466ebd97e84043fd38017166251797f2155984b92cbfadd04b"

V2_D_16K_PT = FOUNDATION_V2_ROOT / "experiments/D/checkpoints/step_00016384/encoder.pt"
V2_D_16K_FILE_SHA = "fac7c9d2f497e078d3a7b5ed9cb43391a192e11a1a51b9549d63390f9e7a2a16"

V3_FINAL_53K_PT = FOUNDATION_V3_EVAL_ROOT / "archive/step_00053796/encoder.pt"
V3_FINAL_53K_FILE_SHA = "38fe2232d15b5af0bf97e730fee3611ee4bfa445ce57f28017394de912ccb388"

P0_42_PT_NODE09 = Path("./workspace_home/RadioThink_P_v1/20261201_2330/exports/seed_42/P0/student/encoder.pt")
P0_42_FILE_SHA = "f5105ee225353ec1a1499d90df37a006a21eb4ad0dab504e7d1bb89688a8e26c"
P0_42_SCALE = 2.748995304107666

# 7 clean datasets in fixed canonical order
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

# Released fixed source-level complex RMS scales (used ONLY when evaluating raw RREB panels)
RREB_FIXED_SCALES = {
    "radioml": 2.7519489414972105,
    "nist": 1785.473629550506,
    "dronerfa": 0.0082519889724501,
    "dronerfb": 0.012504089263372884,
    "cspb2018r2": 1.4143094994400054,
    "lora_indoor": 0.04063983009608143,
}

# Quarantined paths substring guard
FORBIDDEN_PATH_TOKENS = (
    "dronerfb_dir/test",
    "twin_dronerf/test",
    "nist/uav",
    "nist_uav",
    "/c11/",
    "_c11_",
)


def assert_not_quarantined(path_s: str) -> None:
    low = str(path_s).replace("\\", "/")
    for tok in FORBIDDEN_PATH_TOKENS:
        if tok.lower() in low.lower():
            raise RuntimeError(f"QUARANTINE VIOLATION: attempted access to forbidden path {path_s}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    arr = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(arr).cast("B")).hexdigest()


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
# Exact Foundation v1/v2 SignalEncoder + Module-1 4D Physical Condition Extension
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
    """Module-1 4D physical metadata vector:
    [log10(fs_eff / 1e6) if known else 0, fs_known (0/1), log10(N_burst / 1024), clip(log10(rms), -1.5, 1.5)]
    """
    r2 = build_rate_pair_2d(fs_hz, known)
    if burst_len is None:
        len_feat = torch.zeros_like(r2[:, 0])
    else:
        safe_len = torch.clamp(burst_len.float(), min=1024.0, max=1048576.0)
        len_feat = torch.clamp(torch.log10(safe_len / 1024.0), 0.0, 3.0)
    if log10_rms_override is not None:
        rms_feat = torch.clamp(log10_rms_override.float(), -1.5, 1.5)
    else:
        # Compute window complex RMS directly from input [B, 2, L]
        pw = iq.float().square().sum(dim=1).mean(dim=1)
        rms = torch.sqrt(torch.clamp(pw, min=1e-12))
        rms_feat = torch.clamp(torch.log10(rms), -1.5, 1.5)
    return torch.cat((r2, len_feat[:, None], rms_feat[:, None]), dim=-1).float()


class SignalEncoderUnified(nn.Module):
    """Exact Foundation v1/v2/v3 SignalEncoder (cond_dim=2, 38,225,152 params)
    or Module-1 PhysCond SignalEncoder (cond_dim=4, 38,225,408 params).
    """
    def __init__(self, cond_dim: int = 2):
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
        w2 = f0_sd["rate.0.weight"]  # [128, 2]
        w4 = torch.zeros((128, self.cond_dim), dtype=w2.dtype)
        w4[:, :2] = w2
        adapted["rate.0.weight"] = w4
        self.load_state_dict(adapted, strict=True)

    def local_tokens(self, iq: torch.Tensor) -> torch.Tensor:
        if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] not in (1024, 2048, 4096):
            raise ValueError(f"Expected [B, 2, 1024/2048/4096], got {tuple(iq.shape)}")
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
        sample_valid_mask=None,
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
        valid = torch.ones(b, dtype=torch.bool, device=iq.device) if sample_valid_mask is None else sample_valid_mask.bool()
        starts = torch.arange(0, iq.shape[-1], 8, device=iq.device)
        return dict(
            layers=states,
            rate_state=x[:, 0],
            valid_position_mask=valid[:, None].expand(-1, n),
            patch_start=starts,
            patch_stop=starts + 8,
            fs_hz=fs_hz,
            fs_known=fs_known,
        )


class HistoricalNativeP0Encoder(nn.Module):
    """Exact historical single-source RadioML P0-42 encoder (no rate token, fixed input_scale buffer)."""
    def __init__(self, scale: float = P0_42_SCALE):
        super().__init__()
        self.register_buffer("input_scale", torch.tensor(float(scale), dtype=torch.float32))
        self.stem = nn.Sequential(
            nn.Conv1d(2, 128, 2, 2), nn.GELU(),
            nn.Conv1d(128, 256, 2, 2), nn.GELU(),
            nn.Conv1d(256, 512, 2, 2), nn.GELU(),
        )
        pos = torch.arange(128)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, 512, 2) / 512)[None, :]
        self.register_buffer("position", torch.stack((pos.sin(), pos.cos()), dim=-1).flatten(1))
        self.blocks = nn.ModuleList(TransformerBlock512() for _ in range(12))
        self.final = nn.LayerNorm(512)

    def forward_iq_b2l(self, iq_b2l: torch.Tensor, already_scaled: bool = True) -> torch.Tensor:
        # iq_b2l: [B, 2, 1024]. If already_scaled (unit-RMS or RML/2.75), do not divide by 2.75 a second time!
        z = iq_b2l.float() if already_scaled else (iq_b2l.float() / self.input_scale)
        u = self.stem(z).transpose(1, 2)
        x = u + self.position.to(u.dtype)
        for blk in self.blocks:
            x = blk(x)
        return self.final(x)


def encoder_tensor_sha256(module: nn.Module) -> str:
    """Use official training.engine.stream_key if on PYTHONPATH, else deterministic state_dict digest."""
    try:
        from training.engine import stream_key
        return stream_key(module)
    except Exception:
        h = hashlib.sha256()
        for k, v in module.state_dict().items():
            h.update(k.encode("utf-8"))
            arr = np.ascontiguousarray(v.detach().cpu().numpy())
            h.update(memoryview(arr).cast("B"))
        return h.hexdigest()
