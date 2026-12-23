"""Phase F1 v2 (20xV100-32GB 5-Node DDP): Disentangled Pure-Neural Active Foveation SFT (Mechanism 1).

Architecture:
  - Frozen Stage-1 SignalEncoderUnified (38.23M, FP32, 0 updates, SHA-256 verified)
  - Trainable DisentangledDualDomainProjector (81 = 65 Time-Equivariant + 8 Unitary Fourier + 8 Unitary Cyclic tokens)
  - Frozen Base Qwen3-4B-Instruct-2507 (FP16, SDPA) + Trainable FP32 LoRA (r=32, alpha=64)
  - Extended 260-token Vocabulary (<BIN_000..255>, <FOVEATE_SPEC>, <FOVEATE_TIME>, <ABSTAIN_ORDER>, <DIRECT_STOP>)
  - 100% Pure Single Loss: Masked Autoregressive Causal Cross-Entropy (ZERO external scipy scripts!).
"""
import argparse
import datetime
import json
import math
import os
import re
import socket
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import no_init_weights

from fovea_v2_config import (
    ALL_FOVEA_SPECIAL_TOKENS,
    BASE_QWEN_VOCAB_SIZE,
    BIN0_TOKEN_ID,
    DIRECT_BEST_ADAPTER_PT,
    DisentangledDualDomainProjector,
    EXTENDED_FOVEA_VOCAB_SIZE,
    FOVEA_V1_BEST_SFT_PT,
    FROZEN_FULL_ENCODER_PT,
    FROZEN_FULL_ENCODER_SHA256,
    NODE_RUNTIME_MAP,
    NUM_PHYS_BINS,
    NUM_RF_SOFT_TOKENS,
    SignalEncoderUnified,
    THINKING_BEST_ADAPTER_PT,
    apply_group_derotation_filter,
    atomic_csv,
    atomic_json,
    encoder_tensor_sha256,
    hw_augment_batch,
    phys_bin_idx_to_value,
    phys_probs256_to_expectation,
    refine_fc_in_band,
    V2_BEST_SFT_PT,
)

_FC0_RE = re.compile(r"fc0=<BIN_(\d{3})>")
_BW0_RE = re.compile(r"bw0=<BIN_(\d{3})>")


def get_local_qwen_weights_dir() -> Path:
    host = socket.gethostname().split(".")[0]
    if host in NODE_RUNTIME_MAP:
        p = Path(NODE_RUNTIME_MAP[host]["base"]) / "weights"
        if (p / "merlin/pytorch_model.bin").is_file():
            return p
    for info in NODE_RUNTIME_MAP.values():
        p = Path(info["base"]) / "weights"
        if (p / "merlin/pytorch_model.bin").is_file():
            return p
    raise FileNotFoundError(f"Qwen3-4B weights directory not found on host={host}")


class FP32LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0, dropout: float = 0.05):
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
        out_base = self.base(x)
        xf = F.dropout(x.float(), p=self.drop_p, training=self.training)
        delta = self.b(self.a(xf)) * self.scaling
        return out_base + delta.to(out_base.dtype)


class RadioThinkFoveaV2LLM(nn.Module):
    """Single-Backbone Disentangled Dual-Domain Active Foveation RF Foundation Model (81 RF Soft Tokens)."""
    def __init__(self, encoder_pt: Path, device: torch.device, lora_r: int = 32, lora_alpha: float = 64.0):
        super().__init__()
        w_dir = get_local_qwen_weights_dir()
        self.tokenizer = AutoTokenizer.from_pretrained(w_dir / "merlin", use_fast=False, local_files_only=True, trust_remote_code=False)
        assert len(self.tokenizer) == BASE_QWEN_VOCAB_SIZE
        n_add = self.tokenizer.add_special_tokens({"additional_special_tokens": list(ALL_FOVEA_SPECIAL_TOKENS)})
        assert n_add == len(ALL_FOVEA_SPECIAL_TOKENS) and len(self.tokenizer) == EXTENDED_FOVEA_VOCAB_SIZE

        self.pad_id = int(self.tokenizer.pad_token_id)
        self.im_start_id = int(self.tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.im_end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.em_id = int(self.tokenizer.convert_tokens_to_ids("<EM>"))
        self.iq_start_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_START>"))
        self.iq_end_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_END>"))

        # 1. Frozen Stage-1 SignalEncoderUnified
        self.encoder = SignalEncoderUnified(cond_dim=4)
        enc_sd = torch.load(str(encoder_pt), map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.encoder.requires_grad_(False).eval().to(device, dtype=torch.float32)
        self.encoder_sha256 = encoder_tensor_sha256(self.encoder)

        # 2. Frozen Base Qwen3-4B-Instruct-2507 (FP16, SDPA)
        cfg = AutoConfig.from_pretrained(w_dir / "Qwen3-4B-Instruct-2507", local_files_only=True)
        cfg.vocab_size = BASE_QWEN_VOCAB_SIZE
        raw_w = torch.load(w_dir / "merlin/pytorch_model.bin", mmap=True, weights_only=True, map_location="cpu")
        lm_sd = {k[len("lm.model."):]: v for k, v in raw_w.items() if k.startswith("lm.model.")}
        with no_init_weights():
            self.qwen = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16, attn_implementation="sdpa")
        self.qwen.load_state_dict(lm_sd, strict=True, assign=True)
        del raw_w, lm_sd
        self.qwen.requires_grad_(False)
        self.qwen.config.use_cache = False
        self.qwen.to(device, dtype=torch.float16)

        # 3. FP32 LoRA across all 36 Qwen layers
        for layer in self.qwen.model.layers:
            for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, k, FP32LoRALinear(getattr(layer.self_attn, k), r=lora_r, alpha=lora_alpha))
            for k in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, k, FP32LoRALinear(getattr(layer.mlp, k), r=lora_r, alpha=lora_alpha))

        # 4. Disentangled Dual-Domain Projector (81 = 65 Time + 8 Fourier + 8 Cyclic Soft Tokens)
        self.projector = DisentangledDualDomainProjector(d_enc=512, d_llm=cfg.hidden_size).to(device, dtype=torch.float32)
        with torch.no_grad():
            self.projector.fourier_out_mlp[-1].weight.mul_(0.35)
            self.projector.cyclic_out_mlp[-1].weight.mul_(0.35)

        # 5. Extended 260-token Physical & Foveation Embeddings ([260, 2560])
        n_ext = len(ALL_FOVEA_SPECIAL_TOKENS)
        digit_ids = [self.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        with torch.no_grad():
            base_digit_mean = self.qwen.model.embed_tokens.weight[digit_ids].float().mean(dim=0)
        g_ext = torch.Generator(device="cpu").manual_seed(20261410)
        init_emb = base_digit_mean[None, :].cpu() + 0.015 * torch.randn(n_ext, cfg.hidden_size, generator=g_ext)
        self.ext_embed = nn.Parameter(init_emb.to(device=device, dtype=torch.float32))
        self.ext_lm_head = nn.Parameter(init_emb.clone().to(device=device, dtype=torch.float32))

        sys_hdr = "<|im_start|>system\nYou are RadioThink, a physics-grounded RF signal foundation model.<|im_end|>\n<|im_start|>user\n"
        self.hdr_before_iq = self.tokenizer.encode(sys_hdr, add_special_tokens=False) + [self.iq_start_id]
        self.iq_block_ids = [self.em_id] * NUM_RF_SOFT_TOKENS + [self.iq_end_id]
        self.assistant_turn_ids = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)
        self.user_obs_prefix_ids = self.tokenizer.encode("\n<|im_start|>user\n", add_special_tokens=False)
        # v3: model-steered sub-band carrier refinement inside the <FOVEATE_SPEC> closed loop
        self.use_subband_refine = True
        self.last_fovea_params: List[Optional[Tuple[float, float, float]]] = []

    def load_warmstart_from_previous(self, prev_adapter_pt: Path) -> int:
        sd = torch.load(str(prev_adapter_pt), map_location="cpu", weights_only=True)
        own = dict(self.named_parameters())
        copied = 0
        with torch.no_grad():
            for k, v in sd.items():
                if k in own and own[k].shape == v.shape:
                    own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                    copied += 1
                elif k in ("ext_embed", "ext_lm_head") and v.shape[0] >= NUM_PHYS_BINS:
                    own[k][:NUM_PHYS_BINS].copy_(v[:NUM_PHYS_BINS].to(device=own[k].device, dtype=own[k].dtype))
                    act_src = v[NUM_PHYS_BINS:].mean(dim=0, keepdim=True) if v.shape[0] > NUM_PHYS_BINS else v[:NUM_PHYS_BINS].mean(dim=0, keepdim=True)
                    own[k][NUM_PHYS_BINS:].copy_(act_src.expand(own[k].shape[0] - NUM_PHYS_BINS, -1).to(device=own[k].device, dtype=own[k].dtype))
                    copied += 1
        return copied

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: Dict[str, torch.Tensor], strict_trainable: bool = True) -> None:
        own = dict(self.named_parameters())
        for k, v in sd.items():
            if k not in own:
                if strict_trainable:
                    raise KeyError(f"Unexpected parameter key: {k}")
                continue
            with torch.no_grad():
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    def build_prompt1_ids(self, prompt_text: str) -> List[int]:
        p_ids = self.tokenizer.encode("\n" + prompt_text, add_special_tokens=False)
        return self.hdr_before_iq + self.iq_block_ids + p_ids + self.assistant_turn_ids

    def build_obs_ids(self, obs_text: str) -> Tuple[List[int], int]:
        if "<IQ_2_SLOT>" in obs_text:
            before_s, after_s = obs_text.split("<IQ_2_SLOT>", 1)
            b_ids = self.tokenizer.encode(before_s, add_special_tokens=False)
            a_ids = self.tokenizer.encode(after_s, add_special_tokens=False)
            em2_in_obs = len(self.user_obs_prefix_ids) + len(b_ids)
            full_obs = self.user_obs_prefix_ids + b_ids + ([self.em_id] * NUM_RF_SOFT_TOKENS) + a_ids + self.assistant_turn_ids
            return full_obs, em2_in_obs
        o_ids = self.tokenizer.encode(obs_text, add_special_tokens=False)
        return self.user_obs_prefix_ids + o_ids + self.assistant_turn_ids, -1

    def encode_trajectory_record(self, rec: Dict) -> Tuple[List[int], List[int], int, int]:
        p1_ids = self.build_prompt1_ids(rec["prompt"])
        em1_rel = len(self.hdr_before_iq)
        a1_ids = self.tokenizer.encode(rec["turn1_ans"], add_special_tokens=False) + [self.im_end_id]
        full_ids = p1_ids + a1_ids
        sup_mask = ([0] * len(p1_ids)) + ([1] * len(a1_ids))
        em2_rel = -1

        t2_txt = rec.get("turn2_ans", "")
        if t2_txt:
            obs_ids, em2_in_obs = self.build_obs_ids(rec["obs_text"])
            if em2_in_obs >= 0:
                em2_rel = len(full_ids) + em2_in_obs
            a2_ids = self.tokenizer.encode(t2_txt, add_special_tokens=False) + [self.im_end_id]
            full_ids = full_ids + obs_ids + a2_ids
            sup_mask = sup_mask + ([0] * len(obs_ids)) + ([1] * len(a2_ids))
        return full_ids, sup_mask, em1_rel, em2_rel

    def embed_mixed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_ext = input_ids >= BASE_QWEN_VOCAB_SIZE
        base_ids = torch.where(is_ext, torch.zeros_like(input_ids), input_ids)
        emb_base = self.qwen.model.embed_tokens(base_ids)
        ext_idx = torch.clamp(input_ids - BASE_QWEN_VOCAB_SIZE, min=0, max=len(self.ext_embed) - 1)
        emb_ext = self.ext_embed[ext_idx].to(emb_base.dtype) + (0.0 * self.ext_embed.sum()).to(emb_base.dtype)
        return torch.where(is_ext[:, :, None], emb_ext, emb_base)

    def encode_rf_soft_tokens(self, iq_b2l: torch.Tensor, cond_b4: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                self.encoder.eval()
                fs_hz = cond_b4[:, 0]
                fs_kn = cond_b4[:, 1] > 0.5
                clen = cond_b4[:, 2]
                lrms = torch.log10(torch.clamp(cond_b4[:, 3], min=1e-5))
                enc_out = self.encoder.encode_full(
                    iq_b2l.float(), fs_hz.float(), fs_kn, return_layers=(0, 4, 12),
                    burst_len=clen.float(), log10_rms_override=lrms.float(),
                )
                h0 = enc_out["layers"][0]
                h4 = enc_out["layers"][4]
                h12 = enc_out["layers"][12]
                rstate = enc_out["rate_state"]
            z_rf = self.projector(iq_b2l.float(), cond_b4.float(), h0, h4, h12, rstate)
        return z_rf.to(torch.float16)

    def _forward_backbone_hidden(
        self,
        iq1_b2l: torch.Tensor,
        cond1_b4: torch.Tensor,
        iq2_b2l: torch.Tensor,
        cond2_b4: torch.Tensor,
        has_iq2: torch.Tensor,
        full_ids_lp: torch.Tensor,
        attn_mask_lp: torch.Tensor,
        em1_cols: torch.Tensor,
        em2_cols: torch.Tensor,
    ) -> torch.Tensor:
        bsz = full_ids_lp.shape[0]
        dev = full_ids_lp.device
        emb = self.embed_mixed_tokens(full_ids_lp).clone()

        z_rf1 = self.encode_rf_soft_tokens(iq1_b2l, cond1_b4)
        offsets = torch.arange(NUM_RF_SOFT_TOKENS, device=dev)[None, :]
        rows_all = torch.arange(bsz, device=dev)[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
        emb[rows_all, em1_cols[:, None] + offsets] = z_rf1

        if bool(has_iq2.any()):
            r2_ix = torch.nonzero(has_iq2, as_tuple=False).flatten()
            z_rf2 = self.encode_rf_soft_tokens(iq2_b2l[r2_ix], cond2_b4[r2_ix])
            rows_2 = r2_ix[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
            emb[rows_2, em2_cols[r2_ix, None] + offsets] = z_rf2

        pos_ids = attn_mask_lp.long().cumsum(dim=1).sub(1).clamp_min(0)
        return self.qwen.model(
            inputs_embeds=emb,
            attention_mask=attn_mask_lp,
            position_ids=pos_ids,
            use_cache=False,
        ).last_hidden_state

    def compute_supervised_token_logprobs(
        self,
        iq1_b2l: torch.Tensor,
        cond1_b4: torch.Tensor,
        iq2_b2l: torch.Tensor,
        cond2_b4: torch.Tensor,
        has_iq2: torch.Tensor,
        full_ids_lp: torch.Tensor,
        attn_mask_lp: torch.Tensor,
        sup_mask_lp: torch.Tensor,
        em1_cols: torch.Tensor,
        em2_cols: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_last = self._forward_backbone_hidden(
            iq1_b2l, cond1_b4, iq2_b2l, cond2_b4, has_iq2, full_ids_lp, attn_mask_lp, em1_cols, em2_cols
        )
        pred_mask = sup_mask_lp[:, 1:]
        bsz, lm1 = pred_mask.shape
        owner_grid = torch.arange(bsz, device=full_ids_lp.device)[:, None].expand(bsz, lm1)
        owner_sup = owner_grid[pred_mask]
        h_sup = h_last[:, :-1, :][pred_mask]
        y_sup = full_ids_lp[:, 1:][pred_mask]

        logits_base = self.qwen.lm_head(h_sup).float()
        logits_ext = F.linear(h_sup.float(), self.ext_lm_head)
        logits_all = torch.cat([logits_base, logits_ext], dim=-1)
        log_probs_all = F.log_softmax(logits_all, dim=-1)
        sel_logp = log_probs_all.gather(dim=-1, index=y_sup[:, None]).squeeze(-1)
        return sel_logp, owner_sup, pred_mask

    def forward(
        self,
        iq1_b2l: torch.Tensor,
        cond1_b4: torch.Tensor,
        iq2_b2l: torch.Tensor,
        cond2_b4: torch.Tensor,
        has_iq2: torch.Tensor,
        full_ids_lp: torch.Tensor,
        attn_mask_lp: torch.Tensor,
        sup_mask_lp: torch.Tensor,
        em1_cols: torch.Tensor,
        em2_cols: torch.Tensor,
        grpo_advantages: Optional[torch.Tensor] = None,
        ref_sup_logprobs: Optional[torch.Tensor] = None,
        kl_beta: float = 0.03,
    ) -> Tuple[torch.Tensor, int, float]:
        if grpo_advantages is None:
            h_last = self._forward_backbone_hidden(
                iq1_b2l, cond1_b4, iq2_b2l, cond2_b4, has_iq2, full_ids_lp, attn_mask_lp, em1_cols, em2_cols
            )
            pred_mask = sup_mask_lp[:, 1:]
            h_sup = h_last[:, :-1, :][pred_mask]
            y_sup = full_ids_lp[:, 1:][pred_mask]
            logits_base = self.qwen.lm_head(h_sup).float()
            logits_ext = F.linear(h_sup.float(), self.ext_lm_head)
            logits_all = torch.cat([logits_base, logits_ext], dim=-1)
            loss_sum = F.cross_entropy(logits_all, y_sup, reduction="sum")
            return loss_sum, int(y_sup.numel()), 0.0

        sel_logp, owner_sup, _ = self.compute_supervised_token_logprobs(
            iq1_b2l, cond1_b4, iq2_b2l, cond2_b4, has_iq2, full_ids_lp, attn_mask_lp, sup_mask_lp, em1_cols, em2_cols
        )
        adv_tok = grpo_advantages[owner_sup].float()
        ratio = torch.exp(sel_logp - sel_logp.detach())
        pg_loss = -(adv_tok * ratio)

        log_diff = torch.clamp(ref_sup_logprobs.float() - sel_logp, min=-8.0, max=8.0)
        kl_tok = torch.exp(log_diff) - log_diff - 1.0
        total_tok_loss = (pg_loss + float(kl_beta) * kl_tok).sum()
        mean_kl = float(kl_tok.detach().mean().item()) if kl_tok.numel() > 0 else 0.0
        return total_tok_loss, int(sel_logp.numel()), mean_kl

    @torch.inference_mode()
    def _generate_from_prefix_seqs(
        self,
        seq_lists: List[List[int]],
        em1_rels: List[int],
        z_rf1: torch.Tensor,
        em2_rels: Optional[List[int]] = None,
        z_rf2_opt: Optional[torch.Tensor] = None,
        has_iq2_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        temperature: float = 0.88,
    ) -> Tuple[List[str], List[List[int]], List[List[Tuple[int, np.ndarray]]]]:
        self.eval()
        dev = z_rf1.device
        bsz = len(seq_lists)
        max_p = max(len(s) for s in seq_lists)

        ids_lp = torch.full((bsz, max_p), self.pad_id, device=dev, dtype=torch.long)
        mask_lp = torch.zeros((bsz, max_p), device=dev, dtype=torch.bool)
        em1_cols = torch.zeros(bsz, device=dev, dtype=torch.long)
        em2_cols = torch.zeros(bsz, device=dev, dtype=torch.long)

        for b, seq in enumerate(seq_lists):
            pad_n = max_p - len(seq)
            ids_lp[b, pad_n:] = torch.tensor(seq, device=dev, dtype=torch.long)
            mask_lp[b, pad_n:] = True
            em1_cols[b] = pad_n + int(em1_rels[b])
            if em2_rels is not None and em2_rels[b] >= 0:
                em2_cols[b] = pad_n + int(em2_rels[b])

        emb = self.embed_mixed_tokens(ids_lp).clone()
        offsets = torch.arange(NUM_RF_SOFT_TOKENS, device=dev)[None, :]
        rows_all = torch.arange(bsz, device=dev)[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
        emb[rows_all, em1_cols[:, None] + offsets] = z_rf1

        if z_rf2_opt is not None and has_iq2_mask is not None and bool(has_iq2_mask.any()):
            r2_ix = torch.nonzero(has_iq2_mask, as_tuple=False).flatten()
            rows_2 = r2_ix[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
            emb[rows_2, em2_cols[r2_ix, None] + offsets] = z_rf2_opt[r2_ix]

        pos_ids = mask_lp.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = self.qwen.model(inputs_embeds=emb, attention_mask=mask_lp, position_ids=pos_ids, use_cache=True)
        past_kv = out.past_key_values
        h_step = out.last_hidden_state[:, -1, :]

        finished = torch.zeros(bsz, device=dev, dtype=torch.bool)
        gen_tokens: List[List[int]] = [[] for _ in range(bsz)]
        bin_captures: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(bsz)]
        cur_mask = mask_lp
        cur_pos = pos_ids[:, -1:]

        for _step in range(max_new_tokens):
            logits_b = self.qwen.lm_head(h_step).float()
            logits_e = F.linear(h_step.float(), self.ext_lm_head)
            logits_full = torch.cat([logits_b, logits_e], dim=-1)

            if do_sample:
                probs = F.softmax(logits_full / max(temperature, 1e-3), dim=-1)
                topk_v, topk_i = torch.topk(probs, k=32, dim=-1)
                topk_v = topk_v / torch.clamp(topk_v.sum(dim=-1, keepdim=True), min=1e-9)
                sampled_rel = torch.multinomial(topk_v, num_samples=1).squeeze(-1)
                next_tok = topk_i.gather(dim=-1, index=sampled_rel[:, None]).squeeze(-1)
            else:
                next_tok = logits_full.argmax(dim=-1)

            is_bin = (~finished) & (next_tok >= BIN0_TOKEN_ID) & (next_tok < BIN0_TOKEN_ID + NUM_PHYS_BINS)
            if bool(is_bin.any()):
                bin_probs = F.softmax(logits_e[:, :NUM_PHYS_BINS], dim=-1).detach().cpu().numpy()
                nt_cpu = next_tok.detach().cpu().numpy()
                for b in torch.nonzero(is_bin, as_tuple=False).flatten().tolist():
                    bin_captures[b].append((int(nt_cpu[b] - BIN0_TOKEN_ID), bin_probs[b]))

            nt_list = next_tok.detach().cpu().tolist()
            for b in range(bsz):
                if not bool(finished[b]):
                    if nt_list[b] == self.im_end_id:
                        finished[b] = True
                    else:
                        gen_tokens[b].append(int(nt_list[b]))

            if bool(finished.all()):
                break

            next_emb = self.embed_mixed_tokens(next_tok[:, None])
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), device=dev, dtype=torch.bool)], dim=1)
            cur_pos = cur_pos + 1
            out_s = self.qwen.model(
                inputs_embeds=next_emb,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out_s.past_key_values
            h_step = out_s.last_hidden_state[:, -1, :]

        decoded = [self.tokenizer.decode(toks, skip_special_tokens=False) for toks in gen_tokens]
        return decoded, gen_tokens, bin_captures

    def _extract_turn1_self_fovea_params(
        self,
        t1_txt: str,
        t1_cap: List[Tuple[int, np.ndarray]],
        use_sampled_bin: bool = False,
    ) -> Tuple[float, float]:
        fc0_hat, bw0_hat = 0.0, 0.22
        if len(t1_cap) >= 1:
            if use_sampled_bin:
                fc0_hat = phys_bin_idx_to_value(t1_cap[0][0], "fc_norm")
            else:
                fc0_hat = float(phys_probs256_to_expectation(t1_cap[0][1], "fc_norm"))
        else:
            m_fc = _FC0_RE.search(t1_txt)
            if m_fc:
                fc0_hat = phys_bin_idx_to_value(int(m_fc.group(1)), "fc_norm")
        if len(t1_cap) >= 2:
            if use_sampled_bin:
                bw0_hat = phys_bin_idx_to_value(t1_cap[1][0], "bw_norm")
            else:
                bw0_hat = float(phys_probs256_to_expectation(t1_cap[1][1], "bw_norm"))
        else:
            m_bw = _BW0_RE.search(t1_txt)
            if m_bw:
                bw0_hat = phys_bin_idx_to_value(int(m_bw.group(1)), "bw_norm")
        return float(np.clip(fc0_hat, -0.245, 0.245)), float(np.clip(bw0_hat, 0.035, 0.46))

    @torch.inference_mode()
    def generate_foveated_closed_loop(
        self,
        iq1_b2l: torch.Tensor,
        cond1_b4: torch.Tensor,
        prompts: List[str],
        live_fovea_obs: Optional[List[str]] = None,
        max_turn1_tokens: int = 72,
        max_turn2_tokens: int = 60,
        do_sample: bool = False,
        temperature: float = 0.88,
        return_rollout_traces: bool = False,
        return_turn1_caps: bool = False,
    ):
        self.eval()
        dev = iq1_b2l.device
        bsz = len(prompts)
        p1_lists = [self.build_prompt1_ids(p) for p in prompts]
        em1_rels = [len(self.hdr_before_iq)] * bsz
        z_rf1 = self.encode_rf_soft_tokens(iq1_b2l, cond1_b4)

        t1_texts, t1_toks, t1_caps = self._generate_from_prefix_seqs(
            p1_lists, em1_rels, z_rf1, max_new_tokens=max_turn1_tokens, do_sample=do_sample, temperature=temperature
        )

        final_texts: List[str] = [""] * bsz
        final_caps: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(bsz)]
        action_tags: List[str] = ["DIRECT_STOP"] * bsz

        idx_2turn: List[int] = []
        for b, txt in enumerate(t1_texts):
            if "<FOVEATE_SPEC>" in txt:
                action_tags[b] = "FOVEATE_SPEC"
                idx_2turn.append(b)
            elif "<FOVEATE_TIME>" in txt:
                action_tags[b] = "FOVEATE_TIME"
                idx_2turn.append(b)
            else:
                if "<ABSTAIN_ORDER>" in txt:
                    action_tags[b] = "ABSTAIN_ORDER"
                if "</think>" in txt:
                    th_p, rest_p = txt.split("</think>", 1)
                    n_sk = th_p.count("<BIN_")
                    final_texts[b] = rest_p.strip()
                    final_caps[b] = t1_caps[b][n_sk:]
                else:
                    final_texts[b] = txt
                    final_caps[b] = t1_caps[b]

        iq1_np = iq1_b2l.detach().cpu().numpy()
        iq2_all_np = np.zeros_like(iq1_np, dtype=np.float32)
        has_iq2_all = np.zeros(bsz, dtype=bool)
        t2_toks_map: Dict[int, Tuple[List[int], List[int], int]] = {}
        self.last_fovea_params = [None] * bsz

        if idx_2turn:
            m2 = len(idx_2turn)
            seq2_lists: List[List[int]] = []
            em1_sub: List[int] = []
            em2_sub: List[int] = []
            iq2_np_sub = np.zeros((m2, 2, iq1_np.shape[2]), dtype=np.float32)
            has_iq2_sub = np.zeros(m2, dtype=bool)

            for k_sub, b in enumerate(idx_2turn):
                act = action_tags[b]
                if act == "FOVEATE_SPEC":
                    fc0_h, bw0_h = self._extract_turn1_self_fovea_params(t1_texts[b], t1_caps[b], use_sampled_bin=do_sample)
                    fc_ref = refine_fc_in_band(iq1_np[b], fc0_h, bw0_h) if self.use_subband_refine else fc0_h
                    self.last_fovea_params[b] = (float(fc0_h), float(bw0_h), float(fc_ref))
                    s_hat_0 = apply_group_derotation_filter(
                        iq1_np[b : b + 1].astype(np.float32),
                        np.array([fc_ref], dtype=np.float64),
                        np.array([bw0_h], dtype=np.float64),
                    )[0]
                    iq2_np_sub[k_sub] = s_hat_0
                    has_iq2_sub[k_sub] = True
                    iq2_all_np[b] = s_hat_0
                    has_iq2_all[b] = True
                    obs_s = "[FOVEA_SPEC] <IQ_START><IQ_2_SLOT><IQ_END>"
                else:
                    if live_fovea_obs is not None and b < len(live_fovea_obs) and live_fovea_obs[b]:
                        obs_s = live_fovea_obs[b]
                    else:
                        obs_s = "[FOVEA_TIME] full_cos=<BIN_128>; z_margin=<BIN_096>"

                prefix_t1 = p1_lists[b] + t1_toks[b] + [self.im_end_id]
                obs_ids, em2_in_obs = self.build_obs_ids(obs_s)
                seq2_lists.append(prefix_t1 + obs_ids)
                em1_sub.append(len(self.hdr_before_iq))
                em2_rel_b = (len(prefix_t1) + em2_in_obs) if em2_in_obs >= 0 else -1
                em2_sub.append(em2_rel_b)
                t2_toks_map[b] = (obs_ids, [], em2_rel_b)

            idx_t = torch.tensor(idx_2turn, device=dev, dtype=torch.long)
            z_rf1_sub = z_rf1[idx_t]
            has_iq2_t = torch.from_numpy(has_iq2_sub).to(dev)
            z_rf2_sub = None
            if bool(has_iq2_t.any()):
                z_rf2_sub = torch.zeros((m2, NUM_RF_SOFT_TOKENS, z_rf1.shape[-1]), device=dev, dtype=z_rf1.dtype)
                dsp_ix = torch.nonzero(has_iq2_t, as_tuple=False).flatten()
                iq2_gpu = torch.from_numpy(iq2_np_sub).to(dev)[dsp_ix]
                cond2_gpu = cond1_b4[idx_t][dsp_ix]
                z_rf2_sub[dsp_ix] = self.encode_rf_soft_tokens(iq2_gpu, cond2_gpu)

            t2_texts, t2_toks, t2_caps = self._generate_from_prefix_seqs(
                seq2_lists,
                em1_sub,
                z_rf1_sub,
                em2_rels=em2_sub,
                z_rf2_opt=z_rf2_sub,
                has_iq2_mask=has_iq2_t,
                max_new_tokens=max_turn2_tokens,
                do_sample=do_sample,
                temperature=temperature,
            )

            for k_sub, b in enumerate(idx_2turn):
                final_texts[b] = t2_texts[k_sub]
                final_caps[b] = t2_caps[k_sub]
                obs_ids_b, _, em2_rel_b = t2_toks_map[b]
                t2_toks_map[b] = (obs_ids_b, t2_toks[k_sub], em2_rel_b)

        if not return_rollout_traces:
            if return_turn1_caps:
                return final_texts, final_caps, t1_texts, t1_caps, action_tags
            return final_texts, final_caps, t1_texts, action_tags

        traces = []
        for b in range(bsz):
            a1_with_eos = t1_toks[b] + [self.im_end_id]
            f_ids = p1_lists[b] + a1_with_eos
            s_msk = ([0] * len(p1_lists[b])) + ([1] * len(a1_with_eos))
            em2_rel_b = -1
            if b in t2_toks_map:
                obs_ids_b, a2_raw, em2_rel_b = t2_toks_map[b]
                a2_with_eos = a2_raw + [self.im_end_id]
                f_ids = f_ids + obs_ids_b + a2_with_eos
                s_msk = s_msk + ([0] * len(obs_ids_b)) + ([1] * len(a2_with_eos))
            traces.append({
                "full_ids": f_ids,
                "sup_mask": s_msk,
                "em1_rel": len(self.hdr_before_iq),
                "em2_rel": em2_rel_b,
                "has_iq2": bool(has_iq2_all[b]),
                "iq2_np": iq2_all_np[b],
            })
        return final_texts, final_caps, t1_texts, action_tags, traces


def prepare_tokenized_fovea_cache(run_dir: Path, model: RadioThinkFoveaV2LLM, rank: int) -> Path:
    tok_cache_p = run_dir / "cache/fovea_v3_sft_tokenized_81tok.pt"
    jsonl_p = run_dir / "cache/fovea_sft_trajectories.jsonl"
    if rank == 0:
        with jsonl_p.open("r", encoding="utf-8") as f_cnt:
            expected_lines = sum(1 for _ in f_cnt)
        need_build = True
        if tok_cache_p.is_file():
            try:
                old_d = torch.load(str(tok_cache_p), map_location="cpu", weights_only=False)
                if len(old_d.get("iq_idx_1", [])) == expected_lines:
                    need_build = False
            except Exception:
                need_build = True
        if need_build:
            t0 = time.perf_counter()
            print(f"[Phase F1 v3] Pre-tokenizing {expected_lines:,} metadata-invariant foveation trajectories...", flush=True)
            iq1s, iq2s, em1s, em2s, seqs, masks, tasks, conds, augs = [], [], [], [], [], [], [], [], []
            with jsonl_p.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    f_ids, s_msk, e1, e2 = model.encode_trajectory_record(rec)
                    iq1s.append(int(rec["iq_idx_1"]))
                    iq2s.append(int(rec.get("iq_idx_2", -1)))
                    em1s.append(int(e1))
                    em2s.append(int(e2))
                    seqs.append(f_ids)
                    masks.append(s_msk)
                    tasks.append(rec["task"])
                    conds.append([float(v) for v in rec["cond1"]])
                    augs.append(int(rec.get("aug", 0)))
            tmp_p = tok_cache_p.with_name("fovea_v3_sft_tokenized_81tok.pt.tmp")
            torch.save({
                "iq_idx_1": np.array(iq1s, dtype=np.int32),
                "iq_idx_2": np.array(iq2s, dtype=np.int32),
                "em1_rel": np.array(em1s, dtype=np.int32),
                "em2_rel": np.array(em2s, dtype=np.int32),
                "seqs": seqs,
                "sup_masks": masks,
                "tasks": tasks,
                "cond1": np.array(conds, dtype=np.float32),
                "aug": np.array(augs, dtype=np.int8),
            }, tmp_p)
            os.replace(tmp_p, tok_cache_p)
            print(f"[Phase F1 v3] Tokenized {len(iq1s):,} trajectories in {time.perf_counter()-t0:.1f}s", flush=True)
    dist.barrier()
    return tok_cache_p


def collate_fovea_batch(
    batch_indices: np.ndarray,
    iq_pool: np.ndarray,
    cond_pool: np.ndarray,
    tok_data: Dict,
    pad_id: int,
    device: torch.device,
    aug_rng: Optional[np.random.Generator] = None,
):
    n_pool = len(iq_pool)
    w1_ids = np.clip(tok_data["iq_idx_1"][batch_indices], 0, n_pool - 1)
    w2_raw = tok_data["iq_idx_2"][batch_indices]
    em2_raw = tok_data["em2_rel"][batch_indices]
    has_iq2 = (w2_raw >= 0) & (em2_raw >= 0)
    w2_safe = np.where(has_iq2, np.clip(w2_raw, 0, n_pool - 1), 0)

    iq1_np = np.asarray(iq_pool[w1_ids], dtype=np.float32)
    if aug_rng is not None and "aug" in tok_data:
        iq1_np = hw_augment_batch(iq1_np, tok_data["aug"][batch_indices], aug_rng, p=0.5)
    cond1_np = np.asarray(tok_data["cond1"][batch_indices], dtype=np.float32)
    iq1_b = torch.from_numpy(iq1_np).to(device, non_blocking=True)
    cond1_b = torch.from_numpy(cond1_np).to(device, non_blocking=True)
    iq2_b = torch.from_numpy(np.asarray(iq_pool[w2_safe], dtype=np.float32)).to(device, non_blocking=True)
    cond2_b = torch.from_numpy(cond1_np.copy()).to(device, non_blocking=True)

    seqs_b = [tok_data["seqs"][int(i)] for i in batch_indices]
    msks_b = [tok_data["sup_masks"][int(i)] for i in batch_indices]
    em1_b = tok_data["em1_rel"][batch_indices]

    max_l = max(len(s) for s in seqs_b)
    bsz = len(seqs_b)
    ids_lp = np.full((bsz, max_l), pad_id, dtype=np.int64)
    attn_lp = np.zeros((bsz, max_l), dtype=np.bool_)
    sup_lp = np.zeros((bsz, max_l), dtype=np.bool_)
    em1_cols = np.zeros(bsz, dtype=np.int64)
    em2_cols = np.zeros(bsz, dtype=np.int64)

    for b, (s, sm) in enumerate(zip(seqs_b, msks_b)):
        pad_n = max_l - len(s)
        ids_lp[b, pad_n:] = s
        attn_lp[b, pad_n:] = True
        sup_lp[b, pad_n:] = np.asarray(sm, dtype=np.bool_)
        em1_cols[b] = pad_n + int(em1_b[b])
        if has_iq2[b]:
            em2_cols[b] = pad_n + int(em2_raw[b])

    return (
        iq1_b,
        cond1_b,
        iq2_b,
        cond2_b,
        torch.from_numpy(has_iq2).to(device, non_blocking=True),
        torch.from_numpy(ids_lp).to(device, non_blocking=True),
        torch.from_numpy(attn_lp).to(device, non_blocking=True),
        torch.from_numpy(sup_lp).to(device, non_blocking=True),
        torch.from_numpy(em1_cols).to(device, non_blocking=True),
        torch.from_numpy(em2_cols).to(device, non_blocking=True),
    )


def auto_pack_fovea_vram(model: RadioThinkFoveaV2LLM, device: torch.device, world: int) -> Tuple[int, Dict]:
    cands = (6, 5, 4)
    trials = []
    chosen = 4
    em1_off = len(model.hdr_before_iq)
    L = 336
    em2_off = 190
    dummy_seq = [100] * L
    dummy_sup = [0] * L
    for k in range(150, 172):
        dummy_sup[k] = 1
    for k in range(285, 336):
        dummy_sup[k] = 1

    for mb in cands:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        err = None
        t0 = time.perf_counter()
        try:
            iq1_d = torch.randn(mb, 2, 1024, device=device, dtype=torch.float32)
            c1_d = torch.ones(mb, 4, device=device, dtype=torch.float32)
            iq2_d = torch.randn(mb, 2, 1024, device=device, dtype=torch.float32)
            c2_d = torch.ones(mb, 4, device=device, dtype=torch.float32)
            has2_d = torch.ones(mb, device=device, dtype=torch.bool)
            ids_d = torch.tensor(dummy_seq, device=device, dtype=torch.long)[None, :].expand(mb, L).clone()
            att_d = torch.ones((mb, L), device=device, dtype=torch.bool)
            sup_d = torch.tensor(dummy_sup, device=device, dtype=torch.bool)[None, :].expand(mb, L).clone()
            em1_d = torch.full((mb,), em1_off, device=device, dtype=torch.long)
            em2_d = torch.full((mb,), em2_off, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.float16):
                lsum, ntok, _ = model(iq1_d, c1_d, iq2_d, c2_d, has2_d, ids_d, att_d, sup_d, em1_d, em2_d)
                loss = lsum / max(1, ntok)
            loss.backward()
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            del iq1_d, c1_d, iq2_d, c2_d, has2_d, ids_d, att_d, sup_d, em1_d, em2_d, lsum, loss
        except torch.OutOfMemoryError:
            err = "OOM"
            model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        ok_local = int((err is None) and (res_mb <= 25500.0))
        ok_t = torch.tensor(ok_local, device=device, dtype=torch.int32)
        res_t = torch.tensor(res_mb, device=device, dtype=torch.float32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(res_t, op=dist.ReduceOp.MAX)
        all_ok = bool(ok_t.item() == 1)
        max_res = float(res_t.item())
        trials.append({
            "per_gpu_micro": mb,
            "global_batch": mb * world,
            "all_ok": all_ok,
            "max_reserved_mib": round(max_res, 1),
            "step_sec": round(dt, 3),
        })
        if all_ok:
            chosen = mb
            break
    return chosen, {"chosen_per_gpu_micro": chosen, "global_batch": chosen * world, "trials": trials}


def build_fovea_v2_sft_optimizer(model: RadioThinkFoveaV2LLM) -> torch.optim.AdamW:
    dual_decay, dual_nodecay = [], []
    proj_decay, proj_nodecay = [], []
    lora_params = []
    ext_tok_params = [model.ext_embed, model.ext_lm_head]

    for name, p in model.named_parameters():
        if not p.requires_grad or name in ("ext_embed", "ext_lm_head"):
            continue
        if name.startswith(("projector.fourier_", "projector.cyclic_")):
            if p.ndim >= 2 and not name.endswith(".bias"):
                dual_decay.append(p)
            else:
                dual_nodecay.append(p)
        elif name.startswith("projector."):
            if p.ndim >= 2 and not name.endswith(".bias"):
                proj_decay.append(p)
            else:
                proj_nodecay.append(p)
        else:
            lora_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": dual_decay, "lr": 3.6e-4, "base_lr": 3.6e-4, "weight_decay": 0.01},
            {"params": dual_nodecay, "lr": 3.6e-4, "base_lr": 3.6e-4, "weight_decay": 0.0},
            {"params": proj_decay, "lr": 1.0e-4, "base_lr": 1.0e-4, "weight_decay": 0.01},
            {"params": proj_nodecay, "lr": 1.0e-4, "base_lr": 1.0e-4, "weight_decay": 0.0},
            {"params": ext_tok_params, "lr": 2.0e-4, "base_lr": 2.0e-4, "weight_decay": 0.0},
            {"params": lora_params, "lr": 1.1e-4, "base_lr": 1.1e-4, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        eps=1.0e-6,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=25), device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()

    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / "f1_fovea_sft"
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    done_p = out_dir / "f1_sft_complete.json"
    if args.smoke_steps == 0 and done_p.is_file():
        if rank == 0:
            print("[SKIP] Phase F1 v2 Disentangled Pure-Neural Foveation SFT already completed.", flush=True)
        dist.destroy_process_group()
        return

    model = RadioThinkFoveaV2LLM(encoder_pt=FROZEN_FULL_ENCODER_PT, device=device, lora_r=32, lora_alpha=64.0)
    assert model.encoder_sha256 == FROZEN_FULL_ENCODER_SHA256
    if V2_BEST_SFT_PT.is_file():
        warm_src = V2_BEST_SFT_PT
    elif FOVEA_V1_BEST_SFT_PT.is_file():
        warm_src = FOVEA_V1_BEST_SFT_PT
    elif THINKING_BEST_ADAPTER_PT.is_file():
        warm_src = THINKING_BEST_ADAPTER_PT
    else:
        warm_src = DIRECT_BEST_ADAPTER_PT
    n_copied = model.load_warmstart_from_previous(warm_src)
    if rank == 0:
        print(f"[Phase F1 v2] Warm-started {n_copied} parameter tensors from {warm_src} across {world} GPUs!", flush=True)

    tok_cache_p = prepare_tokenized_fovea_cache(run_dir, model, rank)
    tok_data = torch.load(str(tok_cache_p), map_location="cpu", weights_only=False)
    iq_pool = np.load(run_dir / "cache/fovea_iq_pool.npy")
    cond_pool = np.load(run_dir / "cache/fovea_iq_cond.npy")
    n_records = len(tok_data["iq_idx_1"])

    per_gpu_b, vram_report = auto_pack_fovea_vram(model, device, world)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    ddp_model = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    global_b = per_gpu_b * world

    if rank == 0:
        trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
        atomic_json(out_dir / "vram_autotune_f1_sft.json", {"trainable_params": trainable_cnt, **vram_report})
        print(
            f"[Phase F1 v2 Disentangled 81-Tok Foveation {world}xV100] Trainable={trainable_cnt/1e6:.2f}M, "
            f"trajectories={n_records:,}, per_gpu={per_gpu_b}, global_batch={global_b}",
            flush=True,
        )

    opt = build_fovea_v2_sft_optimizer(model)
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0)

    steps_per_epoch = n_records // global_b
    total_steps = args.smoke_steps if args.smoke_steps > 0 else (steps_per_epoch * args.epochs)
    warmup_steps = max(4, int(0.05 * total_steps))

    start_step = 1
    best_nll = float("inf")
    resume_p = ckpt_dir / "resume_latest.pt"
    if args.smoke_steps == 0 and resume_p.is_file():
        ck = torch.load(str(resume_p), map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["adapters"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"]) + 1
        best_nll = float(ck.get("best_nll", float("inf")))

    metrics_rows = []
    t_start = time.perf_counter()
    cur_ep = -1
    perm_all = None
    aug_rng = np.random.default_rng(20261717 + 131 * rank)

    for step in range(start_step, total_steps + 1):
        ep_idx, step_in_ep = divmod(step - 1, max(1, steps_per_epoch))
        if ep_idx != cur_ep:
            cur_ep = ep_idx
            perm_all = np.random.default_rng(20261420 + cur_ep).permutation(n_records)

        g_start = (step_in_ep * global_b) % max(1, n_records - global_b)
        rank_slice = perm_all[g_start + rank * per_gpu_b : g_start + (rank + 1) * per_gpu_b]
        batch_tensors = collate_fovea_batch(rank_slice, iq_pool, cond_pool, tok_data, model.pad_id, device, aug_rng=aug_rng)

        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        model.train()
        model.encoder.eval()
        opt.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            loss_sum, local_toks, _ = ddp_model(*batch_tensors)

        tok_vec = torch.tensor([float(local_toks), float(loss_sum.detach().item())], device=device, dtype=torch.float64)
        dist.all_reduce(tok_vec, op=dist.ReduceOp.SUM)
        global_toks = max(1.0, float(tok_vec[0].item()))
        global_nll = float(tok_vec[1].item()) / global_toks

        scaled_loss = loss_sum * (float(world) / global_toks)
        scaler.scale(scaled_loss).backward()
        scaler.unscale_(opt)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % 25 == 0 or step == total_steps:
            if rank == 0:
                el = time.perf_counter() - t_start
                sps = (step - start_step + 1) * global_b / max(el, 1e-3)
                eta_m = (total_steps - step) * global_b / max(sps, 1.0) / 60.0
                mem_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                f_rms = float(model.projector.fourier_out_mlp[-1].weight.detach().norm().item())
                c_rms = float(model.projector.cyclic_out_mlp[-1].weight.detach().norm().item())
                row = {
                    "step": step,
                    "epoch": cur_ep + 1,
                    "trajectories_seen": step * global_b,
                    "single_ce_nll": round(global_nll, 5),
                    "fourier_proj_norm": round(f_rms, 3),
                    "cyclic_proj_norm": round(c_rms, 3),
                    "grad_norm": round(gnorm, 4),
                    "vram_reserved_gb": round(mem_gb, 2),
                    "trajectories_per_sec": round(sps, 1),
                }
                metrics_rows.append(row)
                atomic_csv(log_dir / "f1_fovea_sft_metrics.csv", metrics_rows)
                print(
                    f"[Phase F1 v2 {world}xV100] step={step}/{total_steps} (ep={cur_ep+1}) "
                    f"SingleCE_NLL={global_nll:.4f} F_norm={f_rms:.2f} C_norm={c_rms:.2f} "
                    f"VRAM={mem_gb:.1f}GB speed={sps:.1f} traj/s ETA={eta_m:.1f}m",
                    flush=True,
                )

        if args.smoke_steps == 0 and (step % 400 == 0 or (step % max(1, steps_per_epoch) == 0) or step == total_steps):
            if rank == 0:
                ad_sd = model.trainable_state_dict()
                torch.save(ad_sd, ckpt_dir / "last_fovea_sft.pt")
                if global_nll < best_nll:
                    best_nll = global_nll
                    torch.save(ad_sd, ckpt_dir / "best_fovea_sft.pt")
                tmp_r = resume_p.with_name("resume_latest.pt.tmp")
                torch.save({"step": step, "best_nll": best_nll, "adapters": ad_sd, "opt": opt.state_dict(), "scaler": scaler.state_dict()}, tmp_r)
                os.replace(tmp_r, resume_p)
            dist.barrier()

    assert encoder_tensor_sha256(model.encoder) == FROZEN_FULL_ENCODER_SHA256

    if rank == 0:
        if args.smoke_steps > 0:
            torch.save(model.trainable_state_dict(), out_dir / "smoke_fovea_sft.pt")
            atomic_json(out_dir / "smoke_f1_pass.json", {
                "status": "F1_V2_SMOKE_OK",
                "world_size": world,
                "num_rf_soft_tokens": NUM_RF_SOFT_TOKENS,
                "final_nll": round(global_nll, 5),
                "frozen_encoder_sha256": model.encoder_sha256,
            })
        else:
            atomic_json(done_p, {
                "status": "F1_V2_SFT_COMPLETE",
                "world_size": world,
                "num_rf_soft_tokens": NUM_RF_SOFT_TOKENS,
                "total_steps": total_steps,
                "epochs": args.epochs,
                "global_batch": global_b,
                "best_single_ce_nll": round(min(best_nll, global_nll), 5),
                "frozen_encoder_sha256": model.encoder_sha256,
                "wall_seconds": round(time.perf_counter() - t_start, 2),
            })

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
