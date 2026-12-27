"""Unified RadioThink multi-scale models, probing policy heads, and open-loop RF baselines."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dsp import (
    SUBBAND_CENTERS,
    as_iq_batch,
    extract_wideband_anchors,
    normalize_unit_rms,
    probe_subband_channelizer,
    recover_target_waveform,
)
from .encoder import MultiDomainProjector, SignalEncoderUnified

SCHEME_NAMES = ("Single_Carrier", "OFDM_MultiCarrier", "CSS_ChirpSpread", "FHSS_FreqHopping")
FAMILY_NAMES = ("ASK_OOK", "PSK", "QAM", "APSK", "FSK_CPM", "AM", "FM", "OFDM_MC", "CSS_CHIRP", "FHSS_BURST")
ALL_ORDERS = (0, 2, 4, 8, 16, 32, 64, 128, 256)
INTENT_KEYS = (
    "linear amplitude",
    "constant envelope",
    "low symbol",
    "high symbol",
    "opposite frequency",
    "same frequency",
)

BASE_QWEN_VOCAB_SIZE = 151672
PHYS_BIN_TOKENS = tuple(f"<BIN_{i:03d}>" for i in range(256))
CONTROL_TOKENS = ("<FOVEATE_SPEC>", "<FOVEATE_TIME>", "<ABSTAIN_ORDER>", "<DIRECT_STOP>")
ALL_EXTENDED_SPECIAL_TOKENS = PHYS_BIN_TOKENS + CONTROL_TOKENS

QWEN_HF_REPO_MAP = {
    "0.6b": "Qwen/Qwen3-0.6B",
    "qwen3_0p6b": "Qwen/Qwen3-0.6B",
    "1.7b": "Qwen/Qwen3-1.7B",
    "qwen3_1p7b": "Qwen/Qwen3-1.7B",
    "4b": "Qwen/Qwen3-4B",
    "qwen3_4b": "Qwen/Qwen3-4B",
}


class FP32LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 24, alpha: float = 36.0, dropout: float = 0.02):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        dev = base.weight.device
        self.a = nn.Linear(base.in_features, r, bias=False, device=dev, dtype=torch.float32)
        self.b = nn.Linear(r, base.out_features, bias=False, device=dev, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.a.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.b.weight)
        self.scaling = float(alpha) / float(r)
        self.drop_p = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.base(x)
        x_in = F.dropout(x, p=self.drop_p, training=True) if (self.drop_p > 0.0 and self.training) else x
        u = F.linear(x_in, self.a.weight.to(x.dtype))
        return w + F.linear(u, self.b.weight.to(x.dtype)) * self.scaling


class SFTAnchoredGRPO0(nn.Module):
    def __init__(self, mlp0: nn.Module):
        super().__init__()
        self.mlp0 = mlp0

    def forward(self, h0: torch.Tensor, lp0: torch.Tensor, g0: torch.Tensor) -> torch.Tensor:
        feat0 = torch.cat([h0, lp0.exp(), g0[:, None]], dim=-1)
        prior5 = torch.cat([lp0, torch.full((len(h0), 1), -2.4, device=h0.device, dtype=h0.dtype)], dim=-1)
        return self.mlp0(feat0) + prior5


class SFTAnchoredGRPO1(nn.Module):
    def __init__(self, mlp1: nn.Module, d_dim: int):
        super().__init__()
        self.mlp1 = mlp1
        self.d_dim = d_dim

    def forward(self, feat: torch.Tensor, sft_logits: Optional[torch.Tensor] = None) -> torch.Tensor:
        pr0 = feat[:, self.d_dim : self.d_dim + 4].clamp(1e-4, 1.0)
        vp = feat[:, self.d_dim + 4 : self.d_dim + 5].clamp(1e-4, 1.0 - 1e-4)
        v_logit = torch.log(vp / (1.0 - vp))
        prior5 = torch.cat([1.25 * v_logit, torch.log(pr0)], dim=-1)
        return self.mlp1(feat) + prior5


def _slice_past_kv(past_kv, indices: torch.Tensor):
    from transformers.cache_utils import DynamicCache

    if isinstance(past_kv, DynamicCache):
        cache = DynamicCache()
        if hasattr(past_kv, "layers"):
            for layer_idx, layer in enumerate(past_kv.layers):
                cache.update(layer.keys.index_select(0, indices), layer.values.index_select(0, indices), layer_idx)
        else:
            for layer_idx in range(len(past_kv.key_cache)):
                cache.update(
                    past_kv.key_cache[layer_idx].index_select(0, indices),
                    past_kv.value_cache[layer_idx].index_select(0, indices),
                    layer_idx,
                )
        return cache
    return tuple((k.index_select(0, indices), v.index_select(0, indices)) for k, v in past_kv)


def make_grpo_step_feat(
    h1_t: torch.Tensor,
    pr0_t: torch.Tensor,
    vp_cur_t: torch.Tensor,
    vp_seen_t: torch.Tensor,
    zn_dg_t: torch.Tensor,
    k_cur_t: torch.Tensor,
    vis_mask_t: torch.Tensor,
) -> torch.Tensor:
    k_oh = F.one_hot(k_cur_t, num_classes=4).float()
    return torch.cat([h1_t, pr0_t, vp_cur_t[:, None], vp_seen_t, zn_dg_t, k_oh, vis_mask_t], dim=-1)


class RadioThinkUnifiedModel(nn.Module):
    def __init__(
        self,
        scale_name: str,
        encoder_pt: Path,
        tokenizer_dir: Path,
        stats_npz: Path,
        device: torch.device,
        compact_config_json: Optional[Path] = None,
        base_model_dir: Optional[Path] = None,
    ):
        super().__init__()
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        norm_scale = scale_name.lower().strip()
        if norm_scale == "compact_mt_4l":
            norm_scale = "compact_mt"
        self.scale_name = norm_scale
        self.branch_mask = (1.0, 1.0, 1.0)

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_dir), use_fast=False, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(ALL_EXTENDED_SPECIAL_TOKENS)})

        self.pad_id = int(self.tokenizer.pad_token_id)
        self.im_start_id = int(self.tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.im_end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.think_end_id = int(self.tokenizer.convert_tokens_to_ids("</think>"))
        self.em_id = int(self.tokenizer.convert_tokens_to_ids("<EM>"))
        self.iq_start_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_START>"))
        self.iq_end_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_END>"))

        self.encoder = SignalEncoderUnified(cond_dim=4)
        enc_sd = torch.load(str(encoder_pt), map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.encoder.requires_grad_(False).eval().to(device, dtype=torch.float32)

        if self.scale_name == "compact_mt":
            if compact_config_json is None or not Path(compact_config_json).is_file():
                raise FileNotFoundError("compact_config_json is required for Compact-MT initialization.")
            c = AutoConfig.from_pretrained(str(compact_config_json), local_files_only=True)
            c.hidden_size = 256
            c.intermediate_size = 1024
            c.num_hidden_layers = 4
            c.num_attention_heads = 4
            c.num_key_value_heads = 2
            c.head_dim = 64
            c.vocab_size = BASE_QWEN_VOCAB_SIZE
            c.tie_word_embeddings = False
            self.qwen = AutoModelForCausalLM.from_config(c, torch_dtype=torch.float32, attn_implementation="sdpa")
            self.qwen.config.use_cache = False
            self.qwen.to(device, dtype=torch.float32)
            self.qwen.requires_grad_(False)
            self.qwen.model.layers.requires_grad_(True)
            self.qwen.model.norm.requires_grad_(True)
            self.qwen.lm_head = FP32LoRALinear(self.qwen.lm_head, r=16, alpha=32.0, dropout=0.04)
            self.d = 256
        elif self.scale_name in QWEN_HF_REPO_MAP:
            repo_or_path = str(base_model_dir) if base_model_dir is not None else QWEN_HF_REPO_MAP[self.scale_name]
            q_dtype = torch.float16 if device.type == "cuda" else torch.float32
            q_loaded = AutoModelForCausalLM.from_pretrained(
                repo_or_path, torch_dtype=q_dtype, attn_implementation="sdpa"
            )
            d_dim = int(q_loaded.config.hidden_size)
            emb_w = q_loaded.model.embed_tokens.weight.data[:BASE_QWEN_VOCAB_SIZE].clone()
            lm_w = q_loaded.lm_head.weight.data[:BASE_QWEN_VOCAB_SIZE].clone()
            g_sp = torch.Generator(device="cpu").manual_seed(20261225)
            r_mean = emb_w[:151643].float().mean(dim=0)
            r_rms = float(emb_w[:151643].float().pow(2).mean().sqrt().item())
            sp3 = (r_mean[None, :].cpu() + 0.4 * r_rms * torch.randn(3, d_dim, generator=g_sp)).to(dtype=q_dtype)
            emb_w[151669:151672].copy_(sp3)
            q_loaded.model.embed_tokens = nn.Embedding(BASE_QWEN_VOCAB_SIZE, d_dim, dtype=q_dtype)
            q_loaded.model.embed_tokens.weight.data.copy_(emb_w)
            q_loaded.lm_head = nn.Linear(d_dim, BASE_QWEN_VOCAB_SIZE, bias=False, dtype=q_dtype)
            q_loaded.lm_head.weight.data.copy_(lm_w)
            q_loaded.config.vocab_size = BASE_QWEN_VOCAB_SIZE
            q_loaded.config.tie_word_embeddings = False
            q_loaded.config.use_cache = False
            q_loaded.requires_grad_(False)
            q_loaded.to(device, dtype=q_dtype)
            for layer in q_loaded.model.layers:
                for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    setattr(layer.self_attn, k, FP32LoRALinear(getattr(layer.self_attn, k), r=24, alpha=36.0, dropout=0.02))
                for k in ("gate_proj", "up_proj", "down_proj"):
                    setattr(layer.mlp, k, FP32LoRALinear(getattr(layer.mlp, k), r=24, alpha=36.0, dropout=0.02))
            self.qwen = q_loaded
            self.d = d_dim
        else:
            raise ValueError(f"Unsupported model scale: {scale_name}")

        with torch.no_grad():
            self.emb_rms = float(self.qwen.model.embed_tokens.weight.float().pow(2).mean().sqrt().item())

        self.projector = MultiDomainProjector(d_enc=512, d_llm=self.d).to(device, dtype=torch.float32)
        n_ext = len(ALL_EXTENDED_SPECIAL_TOKENS)
        self.ext_embed = nn.Parameter(torch.zeros((n_ext, self.d), device=device, dtype=torch.float32))
        self.ext_lm_head = nn.Parameter(torch.zeros((n_ext, self.d), device=device, dtype=torch.float32))

        st = np.load(stats_npz, allow_pickle=False)
        self.register_buffer("wf_mu", torch.tensor(st["wf_mu"], dtype=torch.float32, device=device))
        self.register_buffer("wf_std", torch.tensor(np.maximum(st["wf_std"], 1e-5), dtype=torch.float32, device=device))
        self.register_buffer("dg_mu", torch.tensor(st["dg_mu"], dtype=torch.float32, device=device))
        self.register_buffer("dg_std", torch.tensor(np.maximum(st["dg_std"], 1e-5), dtype=torch.float32, device=device))
        self.register_buffer("cf_mu", torch.tensor(st["cf_mu"], dtype=torch.float32, device=device))
        self.register_buffer("cf_std", torch.tensor(np.maximum(st["cf_std"], 1e-5), dtype=torch.float32, device=device))
        self.register_buffer("p4_med", torch.tensor(st["p4_med"], dtype=torch.float32, device=device))
        self.register_buffer("scale4", torch.tensor(st["scale4"], dtype=torch.float32, device=device))
        self.register_buffer("sub_centers", torch.tensor(SUBBAND_CENTERS, dtype=torch.float32, device=device))

        self.slot_emb = nn.Embedding(4, self.d).to(device)
        self.cand_mlp = nn.Sequential(nn.Linear(5, 256), nn.GELU(), nn.Linear(256, self.d), nn.LayerNorm(self.d)).to(device)
        self.diag_mlp = nn.Sequential(nn.Linear(20, 256), nn.GELU(), nn.Linear(256, 2 * self.d)).to(device)
        self.diag_ln = nn.LayerNorm(self.d).to(device)
        self.probe_tag_emb = nn.Embedding(4, self.d).to(device)

        self.norm0 = nn.LayerNorm(self.d).to(device)
        self.slot0_head = nn.Linear(self.d, 4).to(device)
        self.slot0_pair_mlp = nn.Sequential(nn.Linear(self.d + 5, 256), nn.GELU(), nn.Linear(256, 1)).to(device)
        self.gain0_head = nn.Linear(self.d, 1).to(device)
        self.p4_0_head = nn.Linear(self.d, 4).to(device)
        self.fcbw0_head = nn.Linear(self.d, 2).to(device)

        self.norm1 = nn.LayerNorm(self.d).to(device)
        self.verify_head = nn.Sequential(nn.Linear(self.d + 20, 256), nn.GELU(), nn.Linear(256, 1)).to(device)
        self.act1_sft_head = nn.Sequential(nn.Linear(self.d + 20, 256), nn.GELU(), nn.Linear(256, 5)).to(device)
        self.cand16_head = nn.Sequential(nn.Linear(self.d + 20, 256), nn.GELU(), nn.Linear(256, 16)).to(device)
        self.cand16_pair_mlp = nn.Sequential(nn.Linear(self.d + 20 + 12, 256), nn.GELU(), nn.Linear(256, 1)).to(device)
        self.df1_head = nn.Sequential(nn.Linear(self.d + 36, 256), nn.GELU(), nn.Linear(256, 1)).to(device)
        self.p4_1_head = nn.Sequential(nn.Linear(self.d + 20, 256), nn.GELU(), nn.Linear(256, 4)).to(device)
        self.bw1_head = nn.Sequential(nn.Linear(self.d + 20, 256), nn.GELU(), nn.Linear(256, 1)).to(device)

        raw_mlp0 = nn.Sequential(nn.Linear(self.d + 5, 512), nn.GELU(), nn.Linear(512, 5)).to(device)
        self.grpo_mlp0 = SFTAnchoredGRPO0(raw_mlp0).to(device)
        raw_mlp1 = nn.Sequential(nn.Linear(self.d + 37, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 5)).to(device)
        self.grpo_mlp1 = SFTAnchoredGRPO1(raw_mlp1, self.d).to(device)

        sys_hdr = (
            "<|im_start|>system\nYou are RadioThink, a physics-grounded RF signal foundation model. "
            "First reason inside <think>...</think> to deduce jammer sideband and target criterion, "
            "then inspect and output JSON.<|im_end|>\n<|im_start|>user\n"
        )
        self.hdr_before_iq = self.tokenizer.encode(sys_hdr, add_special_tokens=False) + [self.iq_start_id]
        self.assistant_turn_ids = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        self.obs_hdr_ids = self.tokenizer.encode("\n<|im_start|>user\n[SUBBAND_PROBE] ", add_special_tokens=False)
        self.obs_end_ids = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    def load_unified_checkpoint(self, ckpt_pt: Path, device: torch.device) -> None:
        ck = torch.load(str(ckpt_pt), map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "trainable" not in ck:
            raise ValueError(f"Unrecognized checkpoint dictionary in {ckpt_pt}")
        own = dict(self.named_parameters())
        missing = [k for k in ck["trainable"] if k not in own]
        if missing:
            raise KeyError(f"Unexpected parameter keys in checkpoint: {missing[:5]}")
        with torch.no_grad():
            for k, v in ck["trainable"].items():
                own[k].copy_(v.to(device=device, dtype=own[k].dtype))
            if "frozen_trunk" in ck:
                ft = ck["frozen_trunk"]
                self.qwen.model.embed_tokens.weight.copy_(ft["embed_tokens"].to(device=device, dtype=self.qwen.model.embed_tokens.weight.dtype))
                self.qwen.lm_head.base.weight.copy_(ft["lm_head_base"].to(device=device, dtype=self.qwen.lm_head.base.weight.dtype))
                self.emb_rms = float(ft["emb_rms"])
        self.grpo_mlp0.mlp0.load_state_dict({k: v.to(device) for k, v in ck["grpo_mlp0"].items()}, strict=True)
        self.grpo_mlp1.mlp1.load_state_dict({k: v.to(device) for k, v in ck["grpo_mlp1"].items()}, strict=True)
        self.eval()

    def export_checkpoint_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "trainable": {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad and not k.startswith("grpo_mlp")},
            "grpo_mlp0": {k: v.detach().cpu() for k, v in self.grpo_mlp0.mlp0.state_dict().items()},
            "grpo_mlp1": {k: v.detach().cpu() for k, v in self.grpo_mlp1.mlp1.state_dict().items()},
        }
        if self.scale_name == "compact_mt":
            payload["frozen_trunk"] = {
                "embed_tokens": self.qwen.model.embed_tokens.weight.detach().cpu(),
                "lm_head_base": self.qwen.lm_head.base.weight.detach().cpu(),
                "emb_rms": float(self.emb_rms),
            }
        return payload

    def trunk_dtype(self) -> torch.dtype:
        return self.qwen.model.embed_tokens.weight.dtype

    def embed_mixed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_ext = input_ids >= BASE_QWEN_VOCAB_SIZE
        base_ids = torch.where(is_ext, torch.zeros_like(input_ids), input_ids)
        emb_base = self.qwen.model.embed_tokens(base_ids)
        ext_idx = torch.clamp(input_ids - BASE_QWEN_VOCAB_SIZE, min=0, max=len(self.ext_embed) - 1)
        emb_ext = self.ext_embed[ext_idx].to(emb_base.dtype)
        return torch.where(is_ext[:, :, None], emb_ext, emb_base)

    def encode_rf_soft_tokens(self, iq_b: torch.Tensor, cond_b: torch.Tensor) -> torch.Tensor:
        if iq_b.ndim != 3 or iq_b.shape[1] != 2 or iq_b.shape[2] != 1024:
            raise ValueError(f"Expected I/Q tensor of shape (B, 2, 1024), got {tuple(iq_b.shape)}")
        with torch.autocast(iq_b.device.type, enabled=False):
            with torch.no_grad():
                self.encoder.eval()
                fs_hz = cond_b[:, 0]
                fs_kn = cond_b[:, 1] > 0.5
                clen = cond_b[:, 2]
                lrms = torch.log10(torch.clamp(cond_b[:, 3], min=1e-5))
                enc_out = self.encoder.encode_full(
                    iq_b.float(), fs_hz.float(), fs_kn, return_layers=(0, 4, 12),
                    burst_len=clen.float(), log10_rms_override=lrms.float(),
                )
            toks = self.projector(
                iq_b.float(), cond_b.float(),
                enc_out["layers"][0], enc_out["layers"][4], enc_out["layers"][12],
                enc_out["rate_state"],
            )
        mt, mf, mc = self.branch_mask
        if (mt, mf, mc) != (1.0, 1.0, 1.0):
            toks = toks.clone()
            if mt != 1.0:
                toks[:, :65] *= mt
            if mf != 1.0:
                toks[:, 65:73] *= mf
            if mc != 1.0:
                toks[:, 73:81] *= mc
        return toks.to(self.trunk_dtype())

    def encode_cand_anchors(self, wf_b: torch.Tensor, mask_anchors: float = 1.0) -> torch.Tensor:
        zn = (wf_b - self.wf_mu[None, None, :]) / self.wf_std[None, None, :]
        slots = torch.arange(4, device=wf_b.device)[None, :].expand(len(wf_b), -1)
        tok = (self.cand_mlp(zn) * (1.2 * self.emb_rms) + self.slot_emb(slots)) * mask_anchors
        return tok.to(self.trunk_dtype())

    def encode_zoom_diag(self, dg_b: torch.Tensor, k_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zn = (dg_b - self.dg_mu[None, :]) / self.dg_std[None, :]
        raw = self.diag_mlp(zn).view(len(dg_b), 2, self.d)
        tok2 = self.diag_ln(raw) * (1.2 * self.emb_rms)
        tag1 = self.probe_tag_emb(k_idx).unsqueeze(1)
        return tag1.to(self.trunk_dtype()), tok2.to(self.trunk_dtype())

    def score_slot0(self, h0_vec: torch.Tensor, wf_b: torch.Tensor) -> torch.Tensor:
        zn = (wf_b.float() - self.wf_mu[None, None, :]) / self.wf_std[None, None, :]
        pair_in = torch.cat([h0_vec[:, None, :].expand(-1, 4, -1), zn], dim=-1)
        return self.slot0_head(h0_vec) + self.slot0_pair_mlp(pair_in).squeeze(-1)

    def score_verify_and_readouts(
        self,
        h1_vec: torch.Tensor,
        zdg_vec: torch.Tensor,
        zc16_vec: torch.Tensor,
        k_idx: torch.Tensor,
        zcf16_vec: Optional[torch.Tensor] = None,
    ):
        zn_dg = (zdg_vec.float() - self.dg_mu[None, :]) / self.dg_std[None, :]
        inp = torch.cat([h1_vec, zn_dg], dim=-1)
        v_logit = self.verify_head(inp).squeeze(-1)
        act1_logit = self.act1_sft_head(inp)
        cand16_raw = self.cand16_head(inp)
        if zcf16_vec is not None:
            zn_cf = (zcf16_vec.float() - self.cf_mu[None, None, :]) / self.cf_std[None, None, :]
            p16_in = torch.cat([inp[:, None, :].expand(-1, 16, -1), zn_cf], dim=-1)
            cand16_raw = cand16_raw + self.cand16_pair_mlp(p16_in).squeeze(-1)
        zc16_rel = ((zc16_vec.float() - self.sub_centers[k_idx][:, None]) * 60.0).clamp(-2.0, 2.0)
        df1_out = 0.0022 * torch.tanh(self.df1_head(torch.cat([inp, zc16_rel], dim=-1)).squeeze(-1))
        p4_out = self.p4_med[None, :] + self.p4_1_head(inp) * self.scale4[None, :]
        bw_out = (zdg_vec.float()[:, 1] + 0.045 * torch.tanh(self.bw1_head(inp).squeeze(-1))).clamp(0.038, 0.168)
        return v_logit, act1_logit, cand16_raw, df1_out, p4_out, bw_out, zn_dg

    def build_turn0_embeds(
        self,
        obs_iq_b: torch.Tensor,
        wf_b: torch.Tensor,
        prompt_strs: Sequence[str],
        mask_anchors: float = 1.0,
        teacher_think_strs: Optional[Sequence[str]] = None,
    ):
        bsz = len(obs_iq_b)
        td = self.trunk_dtype()
        dev_b = obs_iq_b.device
        cond = obs_iq_b.new_tensor([0.0, 0.0, 1024.0, 1.0]).expand(bsz, -1)
        rf_w = self.encode_rf_soft_tokens(obs_iq_b, cond).to(td)
        c_tok = self.encode_cand_anchors(wf_b, mask_anchors=mask_anchors)

        base_lists = [
            self.hdr_before_iq + ([self.em_id] * 81) + [self.iq_end_id] + ([self.pad_id] * 4)
            + self.tokenizer.encode("\n" + str(ps), add_special_tokens=False) + self.assistant_turn_ids
            for ps in prompt_strs
        ]
        if teacher_think_strs is None:
            full_lists = base_lists
            think_lists = [[] for _ in range(bsz)]
        else:
            think_lists = [self.tokenizer.encode(str(ts), add_special_tokens=False) for ts in teacher_think_strs]
            full_lists = [b + t for b, t in zip(base_lists, think_lists)]

        max_l = max(len(s) for s in full_lists)
        ids_lp = np.full((bsz, max_l), self.pad_id, dtype=np.int64)
        att_lp = np.zeros((bsz, max_l), dtype=bool)
        rf_cols = np.zeros(bsz, dtype=np.int64)
        cand_cols = np.zeros(bsz, dtype=np.int64)
        th_pmask = np.zeros((bsz, max_l), dtype=bool)
        th_tgts: List[int] = []
        for i, s in enumerate(full_lists):
            st = max_l - len(s)
            ids_lp[i, st:] = s
            att_lp[i, st:] = True
            rf_cols[i] = st + len(self.hdr_before_iq)
            cand_cols[i] = rf_cols[i] + 82
            if teacher_think_strs is not None and len(think_lists[i]) > 0:
                lt = len(think_lists[i])
                th_pmask[i, max_l - lt - 1 : max_l - 1] = True
                th_tgts.extend(think_lists[i])

        ids_t = torch.as_tensor(ids_lp, dtype=torch.long, device=dev_b)
        att_t = torch.as_tensor(att_lp, dtype=torch.bool, device=dev_b)
        emb = self.embed_mixed_tokens(ids_t).to(td).clone()

        rows81 = torch.arange(bsz, device=dev_b)[:, None].expand(-1, 81)
        off81 = torch.arange(81, device=dev_b)[None, :]
        rf_c_t = torch.as_tensor(rf_cols, dtype=torch.long, device=dev_b)
        emb[rows81, rf_c_t[:, None] + off81] = rf_w

        rows4 = torch.arange(bsz, device=dev_b)[:, None].expand(-1, 4)
        off4 = torch.arange(4, device=dev_b)[None, :]
        cd_c_t = torch.as_tensor(cand_cols, dtype=torch.long, device=dev_b)
        emb[rows4, cd_c_t[:, None] + off4] = c_tok
        if teacher_think_strs is None:
            return emb, att_t
        return (
            emb,
            att_t,
            torch.as_tensor(th_tgts, dtype=torch.long, device=dev_b),
            torch.as_tensor(th_pmask, dtype=torch.bool, device=dev_b),
        )

    def run_causal(self, emb: torch.Tensor, att: torch.Tensor, use_cache: bool = False):
        pos = att.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = self.qwen.model(inputs_embeds=emb, attention_mask=att, position_ids=pos, use_cache=use_cache)
        return (out.last_hidden_state, out.past_key_values) if use_cache else out.last_hidden_state

    @torch.no_grad()
    def decode_think_and_h0(
        self,
        emb0_p: torch.Tensor,
        att0_p: torch.Tensor,
        max_think: int = 16,
        skip_think: bool = False,
        return_kv: bool = False,
    ):
        bsz, l0, d_dim = emb0_p.shape
        td = self.trunk_dtype()
        dev_b = emb0_p.device
        if skip_think:
            if return_kv:
                h_post, kv0 = self.run_causal(emb0_p, att0_p, use_cache=True)
                return emb0_p, att0_p, self.norm0(h_post[:, -1].float()), np.full(bsz, -1, dtype=np.int64), [""] * bsz, kv0
            h_post = self.run_causal(emb0_p, att0_p)
            return emb0_p, att0_p, self.norm0(h_post[:, -1].float()), np.full(bsz, -1, dtype=np.int64), [""] * bsz

        pos = att0_p.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = self.qwen.model(inputs_embeds=emb0_p, attention_mask=att0_p, position_ids=pos, use_cache=True)
        past_kv = out.past_key_values
        h_cur = out.last_hidden_state[:, -1:, :]
        cur_att = att0_p
        cur_pos = pos[:, -1:]
        finished = torch.zeros(bsz, dtype=torch.bool, device=dev_b)
        gen_ids: List[List[int]] = [[] for _ in range(bsz)]

        for _ in range(max_think):
            lb = self.qwen.lm_head(h_cur[:, 0]).float()
            le = F.linear(h_cur[:, 0].float(), self.ext_lm_head)
            nxt = torch.cat([lb, le], dim=-1).argmax(dim=-1)
            for i, tid in enumerate(nxt.tolist()):
                if not bool(finished[i]):
                    gen_ids[i].append(tid)
                    if tid in (self.think_end_id, self.im_end_id):
                        finished[i] = True
            if bool(finished.all()):
                break
            nxt_emb = self.embed_mixed_tokens(nxt[:, None]).to(td)
            cur_att = torch.cat([cur_att, torch.ones((bsz, 1), dtype=torch.bool, device=dev_b)], dim=1)
            cur_pos = cur_pos + 1
            out = self.qwen.model(inputs_embeds=nxt_emb, attention_mask=cur_att, position_ids=cur_pos, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            h_cur = out.last_hidden_state

        max_lt = max(len(g) for g in gen_ids)
        l_new = l0 + max_lt
        pad_vec = self.embed_mixed_tokens(torch.tensor([[self.pad_id]], dtype=torch.long, device=dev_b)).to(td)[0, 0]
        new_emb = pad_vec.view(1, 1, d_dim).expand(bsz, l_new, d_dim).clone()
        new_att = torch.zeros((bsz, l_new), dtype=bool, device=dev_b)
        pred_intents = np.full(bsz, -1, dtype=np.int64)
        think_texts: List[str] = []

        for i, g in enumerate(gen_ids):
            valid_e = emb0_p[i][att0_p[i]]
            th_e = self.embed_mixed_tokens(torch.tensor([g], dtype=torch.long, device=dev_b)).to(td)[0]
            cat_e = torch.cat([valid_e, th_e], dim=0)
            lc = cat_e.size(0)
            new_emb[i, l_new - lc :] = cat_e
            new_att[i, l_new - lc :] = True
            raw_t = self.tokenizer.decode(g, skip_special_tokens=False)
            think_texts.append(raw_t)
            low_t = raw_t.lower()
            for ci, ckey in enumerate(INTENT_KEYS):
                if ckey in low_t:
                    pred_intents[i] = ci

        if return_kv:
            h_post, kv0 = self.run_causal(new_emb, new_att, use_cache=True)
            h0 = self.norm0(h_post[:, -1].float())
            return new_emb, new_att, h0, pred_intents, think_texts, kv0
        h_post = self.run_causal(new_emb, new_att)
        h0 = self.norm0(h_post[:, -1].float())
        return new_emb, new_att, h0, pred_intents, think_texts

    def build_zoom_obs_embeds(self, zoom_iq_k: torch.Tensor, zoom_dg_k: torch.Tensor, k_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = len(zoom_iq_k)
        td = self.trunk_dtype()
        dev_b = zoom_iq_k.device
        cond = zoom_iq_k.new_tensor([0.0, 0.0, 1024.0, 1.0]).expand(bsz, -1)
        rf_z = self.encode_rf_soft_tokens(zoom_iq_k, cond).to(td)
        tag1, dg2 = self.encode_zoom_diag(zoom_dg_k, k_idx)

        hdr_t = self.embed_mixed_tokens(torch.tensor([self.obs_hdr_ids], dtype=torch.long, device=dev_b)).to(td).expand(bsz, -1, -1)
        end_t = self.embed_mixed_tokens(torch.tensor([self.obs_end_ids], dtype=torch.long, device=dev_b)).to(td).expand(bsz, -1, -1)
        obs_seq = torch.cat([hdr_t, tag1, rf_z, dg2, end_t], dim=1)
        obs_att = torch.ones((bsz, obs_seq.size(1)), dtype=torch.bool, device=dev_b)
        return obs_seq, obs_att

    def append_zoom_embeds(self, emb0: torch.Tensor, att0: torch.Tensor, zoom_iq_k: torch.Tensor, zoom_dg_k: torch.Tensor, k_idx: torch.Tensor):
        obs_seq, obs_att = self.build_zoom_obs_embeds(zoom_iq_k, zoom_dg_k, k_idx)
        return torch.cat([emb0, obs_seq], dim=1), torch.cat([att0, obs_att], dim=1)

    @torch.no_grad()
    def probe_with_cached_prefix(
        self,
        kv0,
        emb0_sub: torch.Tensor,
        att0_sub: torch.Tensor,
        zoom_iq_k: torch.Tensor,
        zoom_dg_k: torch.Tensor,
        k_idx: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ):
        obs_seq, obs_att = self.build_zoom_obs_embeds(zoom_iq_k, zoom_dg_k, k_idx)
        kv_sub = _slice_past_kv(kv0, indices) if indices is not None else _slice_past_kv(kv0, torch.arange(len(zoom_iq_k), device=zoom_iq_k.device))
        att_full = torch.cat([att0_sub, obs_att], dim=1)
        pos_base = att0_sub.long().sum(dim=1, keepdim=True)
        pos_obs = pos_base + torch.arange(obs_seq.size(1), device=obs_seq.device, dtype=torch.long)[None, :]
        out_k = self.qwen.model(
            inputs_embeds=obs_seq,
            attention_mask=att_full,
            position_ids=pos_obs,
            past_key_values=kv_sub,
            use_cache=False,
        )
        hk = self.norm1(out_k.last_hidden_state[:, -1].float())
        return torch.cat([emb0_sub, obs_seq], dim=1), att_full, hk

    @torch.no_grad()
    def decode_json_from_context(self, ctx_emb: torch.Tensor, ctx_att: torch.Tensor, max_new: int = 32) -> List[dict]:
        bsz = ctx_emb.size(0)
        td = self.trunk_dtype()
        dev_b = ctx_emb.device
        pos = ctx_att.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = self.qwen.model(inputs_embeds=ctx_emb, attention_mask=ctx_att, position_ids=pos, use_cache=True)
        past_kv = out.past_key_values
        h_cur = out.last_hidden_state[:, -1:, :]
        cur_att = ctx_att
        cur_pos = pos[:, -1:]
        finished = torch.zeros(bsz, dtype=torch.bool, device=dev_b)
        gen_ids: List[List[int]] = [[] for _ in range(bsz)]

        for _ in range(max_new):
            lb = self.qwen.lm_head(h_cur[:, 0]).float()
            le = F.linear(h_cur[:, 0].float(), self.ext_lm_head)
            nxt = torch.cat([lb, le], dim=-1).argmax(dim=-1)
            for i, tid in enumerate(nxt.tolist()):
                if not bool(finished[i]):
                    if tid == self.im_end_id:
                        finished[i] = True
                    else:
                        gen_ids[i].append(tid)
            if bool(finished.all()):
                break
            nxt_emb = self.embed_mixed_tokens(nxt[:, None]).to(td)
            cur_att = torch.cat([cur_att, torch.ones((bsz, 1), dtype=torch.bool, device=dev_b)], dim=1)
            cur_pos = cur_pos + 1
            out = self.qwen.model(inputs_embeds=nxt_emb, attention_mask=cur_att, position_ids=cur_pos, past_key_values=past_kv, use_cache=True)
            past_kv = out.past_key_values
            h_cur = out.last_hidden_state

        parsed: List[dict] = []
        for g in gen_ids:
            txt = self.tokenizer.decode(g, skip_special_tokens=True).strip()
            try:
                s_i, e_i = txt.find("{"), txt.rfind("}")
                obj = json.loads(txt[s_i : e_i + 1]) if (s_i >= 0 and e_i > s_i) else {}
            except Exception:
                obj = {}
            parsed.append(obj)
        return parsed

    @torch.no_grad()
    def infer_raw_waveforms(
        self,
        raw_iq: np.ndarray,
        prompts: Sequence[str],
        policy: str = "grpo",
        skip_think: bool = False,
    ) -> Dict[str, object]:
        self.eval()
        raw_valid = as_iq_batch(raw_iq)
        pw = np.mean(raw_valid[:, 0].astype(np.float64) ** 2 + raw_valid[:, 1].astype(np.float64) ** 2, axis=1)
        iq_norm = raw_valid if np.all(np.abs(np.sqrt(np.maximum(pw, 1e-12)) - 1.0) < 2.5e-3) else normalize_unit_rms(raw_valid)
        n_scenes = len(iq_norm)
        if len(prompts) != n_scenes:
            raise ValueError(f"Number of prompts ({len(prompts)}) must match batch size ({n_scenes})")

        dev = next(self.parameters()).device
        use_amp = (dev.type == "cuda") and (self.scale_name != "compact_mt")

        wide_cands = np.zeros((n_scenes, 4), dtype=np.float32)
        wide_feats = np.zeros((n_scenes, 4, 5), dtype=np.float32)
        x_complex = iq_norm[:, 0].astype(np.complex128) + 1j * iq_norm[:, 1].astype(np.complex128)
        for i in range(n_scenes):
            wide_cands[i], wide_feats[i] = extract_wideband_anchors(x_complex[i])

        iq_t = torch.as_tensor(iq_norm, dtype=torch.float32, device=dev)
        wf_t = torch.as_tensor(wide_feats, dtype=torch.float32, device=dev)

        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            ep, ap = self.build_turn0_embeds(iq_t, wf_t, prompts)
            emb0, att0, h0, int_pred, think_texts, kv0 = self.decode_think_and_h0(
                ep, ap, skip_think=skip_think, return_kv=True
            )
            lp0 = F.log_softmax(self.score_slot0(h0, wf_t).float(), dim=-1)
            pr0_np = lp0.exp().cpu().numpy()
            g0_t = self.gain0_head(h0).float().squeeze(-1)
            grpo0_np = self.grpo_mlp0(h0, lp0, g0_t).float().cpu().numpy()

            p4_0 = (self.p4_med[None, :] + self.p4_0_head(h0).float() * self.scale4[None, :]).cpu().numpy()
            fb0 = self.fcbw0_head(h0).float()
            df0 = (0.030 * torch.tanh(fb0[:, 0])).cpu().numpy()
            bw0 = (0.042 + 0.115 * torch.sigmoid(fb0[:, 1])).cpu().numpy()
            k1_top = pr0_np.argmax(axis=1)
            fc0 = wide_cands[np.arange(n_scenes), k1_top] + df0

            k_final = k1_top.copy()
            fc_final = fc0.copy()
            bw_final = bw0.copy()
            p4_final = p4_0.copy()
            probes_used = np.zeros(n_scenes, dtype=np.int64)
            final_ctx_embs = [emb0[i][att0[i]] for i in range(n_scenes)]

            def run_subband_probe_step(scene_indices: np.ndarray, slot_indices: np.ndarray):
                b_sub = len(scene_indices)
                ziq_b = np.empty((b_sub, 2, 1024), dtype=np.float32)
                zdg_b = np.empty((b_sub, 20), dtype=np.float32)
                zc16_b = np.empty((b_sub, 16), dtype=np.float32)
                zcf16_b = np.empty((b_sub, 16, 12), dtype=np.float32)
                for loc_j, (si, kk) in enumerate(zip(scene_indices, slot_indices)):
                    ziq_b[loc_j], zdg_b[loc_j], zc16_b[loc_j], zcf16_b[loc_j] = probe_subband_channelizer(x_complex[int(si)], int(kk))
                ziq_t = torch.as_tensor(ziq_b, dtype=torch.float32, device=dev)
                zdg_t = torch.as_tensor(zdg_b, dtype=torch.float32, device=dev)
                zc16_t = torch.as_tensor(zc16_b, dtype=torch.float32, device=dev)
                zcf16_t = torch.as_tensor(zcf16_b, dtype=torch.float32, device=dev)
                kt = torch.as_tensor(slot_indices, dtype=torch.long, device=dev)
                ix_t = torch.as_tensor(scene_indices, dtype=torch.long, device=dev)
                et, at, ht = self.probe_with_cached_prefix(
                    kv0, emb0[ix_t], att0[ix_t], ziq_t, zdg_t, kt, indices=ix_t
                )
                vl, al, c16r, df1t, p4k, bwk, zn_dg = self.score_verify_and_readouts(ht, zdg_t, zc16_t, kt, zcf16_t)
                q16 = c16r.float().argmax(dim=-1).cpu().numpy()
                fc1k = zc16_b[np.arange(b_sub), q16] + df1t.float().cpu().numpy()
                return et, at, ht, torch.sigmoid(vl.float()), al.float(), zn_dg.float(), fc1k, bwk.float().cpu().numpy(), p4k.float().cpu().numpy()

            pol = policy.lower().strip()
            if pol == "open_loop":
                pass
            elif pol == "sup_gain_1step":
                all_ix = np.arange(n_scenes, dtype=np.int64)
                probes_used[:] = 1
                et, at, _, _, _, _, fc1k, bwk, p4k = run_subband_probe_step(all_ix, k1_top)
                fc_final, bw_final, p4_final = fc1k, bwk, p4k
                for i in range(n_scenes):
                    final_ctx_embs[i] = et[i][at[i]]
            elif pol == "exhaustive":
                probes_used[:] = 4
                best_vp = np.full(n_scenes, -1.0, dtype=np.float32)
                all_ix = np.arange(n_scenes, dtype=np.int64)
                for kk in range(4):
                    slots_k = np.full(n_scenes, kk, dtype=np.int64)
                    et, at, _, vpt, _, _, fc1k, bwk, p4k = run_subband_probe_step(all_ix, slots_k)
                    vpk = vpt.cpu().numpy()
                    for i in range(n_scenes):
                        if vpk[i] > best_vp[i]:
                            best_vp[i] = vpk[i]
                            k_final[i] = kk
                            fc_final[i] = fc1k[i]
                            bw_final[i] = bwk[i]
                            p4_final[i] = p4k[i]
                            final_ctx_embs[i] = et[i][at[i]]
            elif pol in ("grpo", "sft_bc_3step", "verif_cascade"):
                if pol == "grpo":
                    a0 = grpo0_np.argmax(axis=1)
                    active = np.flatnonzero(a0 < 4)
                    cur_k = np.minimum(a0[active], 3)
                elif pol == "verif_cascade":
                    ent0 = -np.sum(pr0_np * np.log(np.clip(pr0_np, 1e-8, 1.0)), axis=1)
                    nb = int(round(0.75 * n_scenes))
                    do_p1 = np.zeros(n_scenes, dtype=bool)
                    if nb > 0:
                        do_p1[np.argsort(-ent0)[:nb]] = True
                    active = np.flatnonzero(do_p1)
                    cur_k = k1_top[active].copy()
                else:
                    active = np.arange(n_scenes, dtype=np.int64)
                    cur_k = k1_top.copy()

                vis_m = np.zeros((n_scenes, 4), dtype=np.float32)
                vp_grpo_seen = np.full((n_scenes, 4), 0.5, dtype=np.float32)
                for step_t in range(1, 4):
                    if len(active) == 0:
                        break
                    probes_used[active] = step_t
                    vis_m[active, cur_k] = 1.0
                    et, at, ht, vpt, act1_t, zn_dg, fc1k, bwk, p4k = run_subband_probe_step(active, cur_k)
                    vpt_np = vpt.cpu().numpy()
                    vp_grpo_seen[active, cur_k] = vpt_np
                    for loc_j, si in enumerate(active):
                        k_final[si] = cur_k[loc_j]
                        fc_final[si] = fc1k[loc_j]
                        bw_final[si] = bwk[loc_j]
                        p4_final[si] = p4k[loc_j]
                        final_ctx_embs[int(si)] = et[loc_j][at[loc_j]]
                    if step_t == 3:
                        break

                    if pol == "grpo":
                        fg = make_grpo_step_feat(
                            ht,
                            torch.as_tensor(pr0_np[active], dtype=torch.float32, device=dev),
                            vpt,
                            torch.as_tensor(vp_grpo_seen[active], dtype=torch.float32, device=dev),
                            zn_dg,
                            torch.as_tensor(cur_k, dtype=torch.long, device=dev),
                            torch.as_tensor(vis_m[active], dtype=torch.float32, device=dev),
                        )
                        al = self.grpo_mlp1(fg, act1_t).float().cpu().numpy()
                        al[:, 1:][vis_m[active] > 0.5] = -1e9
                        asel = np.argmax(al, axis=1)
                        do_piv = asel >= 1
                        nxt_k = np.where(do_piv, asel - 1, cur_k)
                    elif pol == "sft_bc_3step":
                        al = act1_t.cpu().numpy().copy()
                        al[:, 1:][vis_m[active] > 0.5] = -1e9
                        asel = np.argmax(al, axis=1)
                        do_piv = asel >= 1
                        nxt_k = np.where(do_piv, asel - 1, cur_k)
                    else:
                        do_piv = vpt_np < 0.71
                        p_unv = np.where(vis_m[active] > 0.5, -1.0, pr0_np[active])
                        nxt_k = np.where(do_piv, np.argmax(p_unv, axis=1), cur_k)

                    active = active[do_piv]
                    cur_k = nxt_k[do_piv]
            else:
                raise ValueError(f"Unknown probing policy: {policy}")

            td = self.trunk_dtype()
            pad_vec = self.embed_mixed_tokens(torch.tensor([[self.pad_id]], dtype=torch.long, device=dev)).to(td)[0, 0]
            max_ctx = max(e.size(0) for e in final_ctx_embs)
            pack_e = pad_vec.view(1, 1, self.d).expand(n_scenes, max_ctx, self.d).clone()
            pack_a = torch.zeros((n_scenes, max_ctx), dtype=torch.bool, device=dev)
            for i, e in enumerate(final_ctx_embs):
                le = e.size(0)
                pack_e[i, max_ctx - le :] = e
                pack_a[i, max_ctx - le :] = True
            json_objs = self.decode_json_from_context(pack_e, pack_a, max_new=32)

        recovered_waveforms = recover_target_waveform(iq_norm, fc_final, bw_final)
        return {
            "pred_slot": k_final,
            "probes_used": probes_used,
            "fc_hat": fc_final,
            "bw_hat": bw_final,
            "params4_hat": p4_final,
            "think_texts": think_texts,
            "pred_intent_id": int_pred,
            "modulation_json": json_objs,
            "recovered_iq": np.stack([recovered_waveforms.real, recovered_waveforms.imag], axis=1).astype(np.float32),
        }


class FiLMBlock1D(nn.Module):
    def __init__(self, c_in: int, c_out: int, d_cond: int, k: int = 7, pool: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.bn = nn.BatchNorm1d(c_out)
        self.film = nn.Linear(d_cond, 2 * c_out)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.bn(self.conv(x))
        g, b = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        return self.pool(F.gelu(h * (1.0 + g) + b))


class ConditionedFiLMMCLDNN(nn.Module):
    def __init__(self, vocab_size: int, n_sch: int = 4, n_fam: int = 10, n_ord: int = 9):
        super().__init__()
        self.txt_emb = nn.Embedding(vocab_size, 128, padding_idx=0)
        self.txt_gru = nn.GRU(128, 128, batch_first=True, bidirectional=True)
        d_c = 256
        self.i_conv = nn.Conv1d(1, 32, 7, padding=3)
        self.q_conv = nn.Conv1d(1, 32, 7, padding=3)
        self.iq_conv = nn.Conv1d(2, 64, 7, padding=3)
        self.b1 = FiLMBlock1D(128, 128, d_c, k=7, pool=4)
        self.b2 = FiLMBlock1D(128, 192, d_c, k=5, pool=4)
        self.b3 = FiLMBlock1D(192, 256, d_c, k=5, pool=2)
        self.lstm = nn.LSTM(256, 192, num_layers=2, batch_first=True, bidirectional=True)
        self.wf_mlp = nn.Sequential(nn.Linear(20, 128), nn.GELU(), nn.Linear(128, 128))
        self.trunk = nn.Sequential(nn.Linear(384 + d_c + 128, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(0.1))
        self.head_slot = nn.Linear(384, 4)
        self.head_sch = nn.Linear(384, n_sch)
        self.head_fam = nn.Linear(384, n_fam)
        self.head_ord = nn.Linear(384, n_ord)
        self.head_p4 = nn.Linear(384, 4)
        self.head_fcbw = nn.Linear(384, 2)

    def forward(self, iq: torch.Tensor, wf: torch.Tensor, tok_ids: torch.Tensor):
        if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] != 1024:
            raise ValueError(f"Expected I/Q tensor of shape (B, 2, 1024), got {tuple(iq.shape)}")
        _, h_n = self.txt_gru(self.txt_emb(tok_ids))
        cond = torch.cat([h_n[0], h_n[1]], dim=-1)
        x = torch.cat([F.gelu(self.i_conv(iq[:, 0:1])), F.gelu(self.q_conv(iq[:, 1:2])), F.gelu(self.iq_conv(iq))], dim=1)
        x = self.b3(self.b2(self.b1(x, cond), cond), cond)
        seq, _ = self.lstm(x.transpose(1, 2))
        h = self.trunk(torch.cat([seq.mean(dim=1), cond, self.wf_mlp(wf.reshape(len(iq), -1))], dim=-1))
        return self.head_slot(h), self.head_sch(h), self.head_fam(h), self.head_ord(h), self.head_p4(h), self.head_fcbw(h)


class ConditionedSignalTransformer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 256, n_sch: int = 4, n_fam: int = 10, n_ord: int = 9):
        super().__init__()
        self.patch_proj = nn.Conv1d(2, d_model, kernel_size=16, stride=16)
        self.fft_proj = nn.Conv1d(2, d_model, kernel_size=16, stride=16)
        self.cand_proj = nn.Linear(5, d_model)
        self.pos_rf = nn.Parameter(torch.randn(1, 132, d_model) * 0.02)
        self.txt_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_txt = nn.Parameter(torch.randn(1, 96, d_model) * 0.02)
        self.cls_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=1024, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=6)
        self.norm = nn.LayerNorm(d_model)
        self.head_slot = nn.Linear(d_model, 4)
        self.head_sch = nn.Linear(d_model, n_sch)
        self.head_fam = nn.Linear(d_model, n_fam)
        self.head_ord = nn.Linear(d_model, n_ord)
        self.head_p4 = nn.Linear(d_model, 4)
        self.head_fcbw = nn.Linear(d_model, 2)

    def forward(self, iq: torch.Tensor, wf: torch.Tensor, tok_ids: torch.Tensor):
        if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] != 1024:
            raise ValueError(f"Expected I/Q tensor of shape (B, 2, 1024), got {tuple(iq.shape)}")
        b = len(iq)
        t_tok = self.patch_proj(iq).transpose(1, 2)
        zf = torch.fft.fftshift(torch.fft.fft(torch.complex(iq[:, 0], iq[:, 1]), norm="ortho"), dim=-1)
        f_tok = self.fft_proj(torch.stack([zf.real, zf.imag], dim=1)).transpose(1, 2)
        rf_seq = torch.cat([t_tok, f_tok, self.cand_proj(wf)], dim=1) + self.pos_rf
        l_t = min(tok_ids.shape[1], 96)
        tx_seq = self.txt_emb(tok_ids[:, :l_t]) + self.pos_txt[:, :l_t]
        h = self.norm(self.tr(torch.cat([self.cls_tok.expand(b, -1, -1), rf_seq, tx_seq], dim=1))[:, 0])
        return self.head_slot(h), self.head_sch(h), self.head_fam(h), self.head_ord(h), self.head_p4(h), self.head_fcbw(h)


def encode_specialist_prompts(prompts: Sequence[str], word_vocab: Dict[str, int], max_len: int = 72) -> np.ndarray:
    arr = np.zeros((len(prompts), max_len), dtype=np.int64)
    for i, s in enumerate(prompts):
        toks = [word_vocab.get(w, 1) for w in re.findall(r"[A-Za-z0-9_<>+-]+", str(s).lower())][:max_len]
        arr[i, : len(toks)] = toks
    return arr
