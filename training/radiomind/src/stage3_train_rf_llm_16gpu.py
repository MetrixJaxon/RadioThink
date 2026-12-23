"""Stage 3: 16xV100-32GB Multi-Node DDP Unified RadioThink RF-LLM Single-Loss Alignment.

Architecture (Pure 3-Stage Single Backbone):
  - Stage II Frozen SignalEncoderUnified (cond_dim=4, 38.23M, FP32)
  - Trainable TimePreservingCrossModalProjector ([B,128,512] + [B,512] -> [B,65,2560] RF soft tokens, FP32)
  - Frozen Base Qwen3-4B-Instruct-2507 (FP16, SDPA) + Trainable FP32 LoRA (r=32, alpha=64 on Attn+MLP)
    + Trainable FP32 Extended Physical Token Embeddings & LM Head (258 tokens: <BIN_000..255>, <CALL_DSP>, <CALL_RFF>)

Training Objective:
  - 100% PURE SINGLE LOSS: Standard Autoregressive Causal Cross-Entropy (F.cross_entropy) over answer tokens!
  - Zero multi-loss terms, zero lambda weighting conflicts!
  - Automatic High-VRAM Packer fills ~22-28.5 GB / 32.5 GB VRAM per V100 without gradient checkpointing slowdown.
"""
import argparse
import datetime
import json
import math
import os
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

from full_config import (
    ALL_NEW_SPECIAL_TOKENS,
    BASE_QWEN_VOCAB_SIZE,
    BIN0_TOKEN_ID,
    EXTENDED_VOCAB_SIZE,
    NODE_RUNTIME_MAP,
    NUM_PHYS_BINS,
    SignalEncoderUnified,
    atomic_csv,
    atomic_json,
    encoder_tensor_sha256,
)

NUM_RF_SOFT_TOKENS = 65


def get_local_qwen_weights_dir() -> Path:
    host = socket.gethostname().split(".")[0]
    if host in NODE_RUNTIME_MAP:
        return Path(NODE_RUNTIME_MAP[host]["base"]) / "weights"
    for info in NODE_RUNTIME_MAP.values():
        p = Path(info["base"]) / "weights"
        if (p / "merlin/pytorch_model.bin").is_file():
            return p
    raise FileNotFoundError("Local Qwen3-4B / MERLIN weights directory not found on this host")


class FP32LoRALinear(nn.Module):
    """Frozen FP16 base Linear + Trainable FP32 Low-Rank Adapter (zero-init B -> exact identity at step 0)."""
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


class TimePreservingCrossModalProjector(nn.Module):
    """Multi-scale time-preserving 1D-Conv compressor + global summary token ([B,128,512] + [B,512] -> [B,65,2560])."""
    def __init__(self, d_enc: int = 512, d_llm: int = 2560):
        super().__init__()
        self.b1 = nn.Conv1d(d_enc, 128, kernel_size=1)
        self.b3 = nn.Conv1d(d_enc, 128, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(d_enc, 128, kernel_size=5, padding=2)
        self.b9 = nn.Conv1d(d_enc, 128, kernel_size=9, padding=4)
        self.norm_ms = nn.LayerNorm(512)
        self.downsample = nn.Sequential(
            nn.Conv1d(512, 1024, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.cond_gate = nn.Sequential(nn.Linear(d_enc, 1024), nn.GELU())
        self.global_tok = nn.Sequential(nn.Linear(d_enc * 3, 1024), nn.LayerNorm(1024), nn.GELU())
        self.out_mlp = nn.Sequential(
            nn.Linear(1024, d_llm),
            nn.GELU(),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

    def forward(self, h_12: torch.Tensor, rate_state: torch.Tensor) -> torch.Tensor:
        # h_12: [B, 128, 512] FP32, rate_state: [B, 512] FP32
        ht = h_12.transpose(1, 2)  # [B, 512, 128]
        ms = F.gelu(torch.cat([self.b1(ht), self.b3(ht), self.b5(ht), self.b9(ht)], dim=1))  # [B, 512, 128]
        ms = self.norm_ms((ms + ht).transpose(1, 2)).transpose(1, 2)
        seq64 = self.downsample(ms).transpose(1, 2)  # [B, 64, 1024]
        c_bias = self.cond_gate(rate_state)[:, None, :]
        seq64 = seq64 + c_bias

        v, m = torch.var_mean(h_12, dim=1, unbiased=False)
        g_tok = self.global_tok(torch.cat([m, (v + 1e-8).sqrt(), rate_state], dim=-1))[:, None, :]  # [B, 1, 1024]
        all65 = torch.cat([g_tok, seq64], dim=1)  # [B, 65, 1024]
        return self.out_mlp(all65)  # [B, 65, 2560] FP32


class RadioThinkRFLLM(nn.Module):
    """Single-Backbone 3-Stage RadioThink Multimodal RF Foundation Model."""
    def __init__(self, encoder_pt: Path, device: torch.device, lora_r: int = 32, lora_alpha: float = 64.0):
        super().__init__()
        w_dir = get_local_qwen_weights_dir()
        self.tokenizer = AutoTokenizer.from_pretrained(w_dir / "merlin", use_fast=False, local_files_only=True, trust_remote_code=False)
        assert len(self.tokenizer) == BASE_QWEN_VOCAB_SIZE
        n_add = self.tokenizer.add_special_tokens({"additional_special_tokens": list(ALL_NEW_SPECIAL_TOKENS)})
        assert n_add == len(ALL_NEW_SPECIAL_TOKENS) and len(self.tokenizer) == EXTENDED_VOCAB_SIZE

        self.pad_id = int(self.tokenizer.pad_token_id)
        self.im_start_id = int(self.tokenizer.convert_tokens_to_ids("<|im_start|>"))
        self.im_end_id = int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))
        self.em_id = int(self.tokenizer.convert_tokens_to_ids("<EM>"))
        self.iq_start_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_START>"))
        self.iq_end_id = int(self.tokenizer.convert_tokens_to_ids("<IQ_END>"))

        # 1. Load Frozen Stage-II SignalEncoderUnified (FP32)
        self.encoder = SignalEncoderUnified(cond_dim=4)
        enc_sd = torch.load(str(encoder_pt), map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(enc_sd, strict=True)
        self.encoder.requires_grad_(False).eval().to(device, dtype=torch.float32)
        self.encoder_sha256 = encoder_tensor_sha256(self.encoder)

        # 2. Load Frozen Base Qwen3-4B-Instruct-2507 (FP16, SDPA)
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

        # 3. Inject FP32 LoRA Adapters on Attention + MLP across all 36 Qwen layers
        for layer in self.qwen.model.layers:
            for k in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, k, FP32LoRALinear(getattr(layer.self_attn, k), r=lora_r, alpha=lora_alpha))
            for k in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.mlp, k, FP32LoRALinear(getattr(layer.mlp, k), r=lora_r, alpha=lora_alpha))

        # 4. Trainable FP32 Time-Preserving Cross-Modal Projector
        self.projector = TimePreservingCrossModalProjector(d_enc=512, d_llm=cfg.hidden_size).to(device, dtype=torch.float32)

        # 5. Trainable FP32 Extended Physical Token Embeddings & LM Head ([258, 2560])
        n_ext = len(ALL_NEW_SPECIAL_TOKENS)
        digit_ids = [self.tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
        with torch.no_grad():
            base_digit_mean = self.qwen.model.embed_tokens.weight[digit_ids].float().mean(dim=0)
        g_ext = torch.Generator(device="cpu").manual_seed(20261240)
        init_emb = base_digit_mean[None, :].cpu() + 0.015 * torch.randn(n_ext, cfg.hidden_size, generator=g_ext)
        self.ext_embed = nn.Parameter(init_emb.to(device=device, dtype=torch.float32))
        self.ext_lm_head = nn.Parameter(init_emb.clone().to(device=device, dtype=torch.float32))

        # Precompute fixed ChatML header tokens around <IQ_START> <EM>*65 <IQ_END>
        sys_hdr = "<|im_start|>system\nYou are RadioThink, a physics-grounded RF signal foundation model.<|im_end|>\n<|im_start|>user\n"
        self.hdr_before_iq = self.tokenizer.encode(sys_hdr, add_special_tokens=False) + [self.iq_start_id]
        self.iq_block_ids = [self.em_id] * NUM_RF_SOFT_TOKENS + [self.iq_end_id]
        self.assistant_turn_ids = self.tokenizer.encode("<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd: Dict[str, torch.Tensor]) -> None:
        own = dict(self.named_parameters())
        for k, v in sd.items():
            if k not in own or not own[k].requires_grad:
                raise KeyError(f"Unexpected adapter parameter key: {k}")
            with torch.no_grad():
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))

    def build_prompt_ids(self, prompt_text: str) -> List[int]:
        p_ids = self.tokenizer.encode("\n" + prompt_text, add_special_tokens=False)
        return self.hdr_before_iq + self.iq_block_ids + p_ids + self.assistant_turn_ids

    def build_answer_ids(self, answer_text: str) -> List[int]:
        return self.tokenizer.encode(answer_text, add_special_tokens=False) + [self.im_end_id]

    def embed_mixed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed token IDs spanning frozen base vocab (<151672) and trainable FP32 physical tokens (>=151672).
        Unconditional torch.where ensures self.ext_embed always receives a valid (zero or non-zero) gradient on every DDP rank!
        """
        is_ext = input_ids >= BASE_QWEN_VOCAB_SIZE
        base_ids = torch.where(is_ext, torch.zeros_like(input_ids), input_ids)
        emb_base = self.qwen.model.embed_tokens(base_ids)  # FP16 [B, L, 2560]
        ext_idx = torch.clamp(input_ids - BASE_QWEN_VOCAB_SIZE, min=0, max=len(self.ext_embed) - 1)
        emb_ext = self.ext_embed[ext_idx].to(emb_base.dtype) + (0.0 * self.ext_embed.sum()).to(emb_base.dtype)
        return torch.where(is_ext[:, :, None], emb_ext, emb_base)

    def encode_rf_soft_tokens(self, iq_b2l: torch.Tensor, cond_b4: torch.Tensor) -> torch.Tensor:
        """Frozen FP32 SignalEncoder -> Trainable FP32 TimePreservingCrossModalProjector -> FP16 [B, 65, 2560]."""
        with torch.autocast("cuda", enabled=False):
            with torch.no_grad():
                self.encoder.eval()
                fs_hz = cond_b4[:, 0]
                fs_kn = cond_b4[:, 1] > 0.5
                clen = cond_b4[:, 2]
                lrms = torch.log10(torch.clamp(cond_b4[:, 3], min=1e-5))
                enc_out = self.encoder.encode_full(
                    iq_b2l.float(), fs_hz.float(), fs_kn, return_layers=(12,),
                    burst_len=clen.float(), log10_rms_override=lrms.float(),
                )
                h12 = enc_out["layers"][12]
                rstate = enc_out["rate_state"]
            z_rf = self.projector(h12, rstate)
        return z_rf.to(torch.float16)

    def forward(
        self,
        iq_b2l: torch.Tensor,
        cond_b4: torch.Tensor,
        full_ids_leftpad: torch.Tensor,
        attn_mask: torch.Tensor,
        em_start_cols: torch.Tensor,
        ans_lens: List[int],
    ) -> Tuple[torch.Tensor, int]:
        """Single Causal Cross-Entropy Forward Pass: materializes logits ONLY on supervised answer tokens!"""
        bsz, seq_len = full_ids_leftpad.shape
        z_rf = self.encode_rf_soft_tokens(iq_b2l, cond_b4)  # [B, 65, 2560] FP16
        emb = self.embed_mixed_tokens(full_ids_leftpad).clone()  # [B, L, 2560] FP16

        # Vectorized injection of 65 RF soft tokens at each sample's <EM>*65 block
        offsets = torch.arange(NUM_RF_SOFT_TOKENS, device=emb.device)[None, :]
        cols = em_start_cols[:, None] + offsets  # [B, 65]
        rows = torch.arange(bsz, device=emb.device)[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
        emb[rows, cols] = z_rf

        pos_ids = attn_mask.long().cumsum(dim=1).sub(1).clamp_min(0)
        h_last = self.qwen.model(
            inputs_embeds=emb,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
        ).last_hidden_state  # [B, L, 2560] FP16

        h_slices = []
        y_slices = []
        for b, alen in enumerate(ans_lens):
            h_slices.append(h_last[b, seq_len - alen - 1 : seq_len - 1])
            y_slices.append(full_ids_leftpad[b, seq_len - alen : seq_len])
        h_ans = torch.cat(h_slices, dim=0)  # [N_ans, 2560] FP16
        y_ans = torch.cat(y_slices, dim=0)  # [N_ans]

        logits_base = self.qwen.lm_head(h_ans).float()
        logits_ext = F.linear(h_ans.float(), self.ext_lm_head)
        logits_all = torch.cat([logits_base, logits_ext], dim=-1)  # [N_ans, 151930] FP32

        loss_sum = F.cross_entropy(logits_all, y_ans, reduction="sum")
        return loss_sum, int(y_ans.numel())

    @torch.inference_mode()
    def generate_with_subbin(
        self,
        iq_b2l: torch.Tensor,
        cond_b4: torch.Tensor,
        prompts: List[str],
        max_new_tokens: int = 64,
    ) -> Tuple[List[str], List[List[Tuple[int, np.ndarray]]]]:
        """Fast KV-cached batched greedy decoding + exact 256-bin softmax probability capture for sub-bin expectation!
        Returns:
          - decoded_strings: List[str] (clean assistant JSON output before <|im_end|>)
          - bin_captures: per sample list of (emitted_bin_idx, probs_256_np) in emission order!
        """
        self.eval()
        dev = iq_b2l.device
        bsz = len(prompts)
        p_id_lists = [self.build_prompt_ids(p) for p in prompts]
        max_p = max(len(x) for x in p_id_lists)

        ids_lp = torch.full((bsz, max_p), self.pad_id, device=dev, dtype=torch.long)
        mask_lp = torch.zeros((bsz, max_p), device=dev, dtype=torch.bool)
        em_cols = torch.zeros(bsz, device=dev, dtype=torch.long)
        hdr_off = len(self.hdr_before_iq)
        for b, seq in enumerate(p_id_lists):
            pad_n = max_p - len(seq)
            ids_lp[b, pad_n:] = torch.tensor(seq, device=dev, dtype=torch.long)
            mask_lp[b, pad_n:] = True
            em_cols[b] = pad_n + hdr_off

        z_rf = self.encode_rf_soft_tokens(iq_b2l, cond_b4)
        emb = self.embed_mixed_tokens(ids_lp).clone()
        offsets = torch.arange(NUM_RF_SOFT_TOKENS, device=dev)[None, :]
        rows = torch.arange(bsz, device=dev)[:, None].expand(-1, NUM_RF_SOFT_TOKENS)
        emb[rows, em_cols[:, None] + offsets] = z_rf

        pos_ids = mask_lp.long().cumsum(dim=1).sub(1).clamp_min(0)
        out = self.qwen.model(inputs_embeds=emb, attention_mask=mask_lp, position_ids=pos_ids, use_cache=True)
        past_kv = out.past_key_values
        h_step = out.last_hidden_state[:, -1, :]  # [B, 2560]

        finished = torch.zeros(bsz, device=dev, dtype=torch.bool)
        gen_tokens: List[List[int]] = [[] for _ in range(bsz)]
        bin_captures: List[List[Tuple[int, np.ndarray]]] = [[] for _ in range(bsz)]
        cur_mask = mask_lp
        cur_pos = pos_ids[:, -1:]

        for _step in range(max_new_tokens):
            logits_b = self.qwen.lm_head(h_step).float()
            logits_e = F.linear(h_step.float(), self.ext_lm_head)
            logits_full = torch.cat([logits_b, logits_e], dim=-1)
            next_tok = logits_full.argmax(dim=-1)  # [B]

            # Capture 256-bin softmax probabilities whenever a <BIN_xxx> token is emitted!
            is_bin = (next_tok >= BIN0_TOKEN_ID) & (next_tok < BIN0_TOKEN_ID + NUM_PHYS_BINS) & (~finished)
            if is_bin.any():
                bin_probs = F.softmax(logits_e[:, :NUM_PHYS_BINS], dim=-1).cpu().numpy()
                for b in torch.nonzero(is_bin, as_tuple=False).flatten().tolist():
                    b_idx = int(next_tok[b].item()) - BIN0_TOKEN_ID
                    bin_captures[b].append((b_idx, bin_probs[b]))

            for b in range(bsz):
                if not finished[b]:
                    tid = int(next_tok[b].item())
                    if tid == self.im_end_id:
                        finished[b] = True
                    else:
                        gen_tokens[b].append(tid)

            if bool(finished.all()):
                break

            next_emb = self.embed_mixed_tokens(next_tok[:, None])  # [B, 1, 2560]
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), device=dev, dtype=torch.bool)], dim=1)
            cur_pos = cur_pos + 1
            out = self.qwen.model(
                inputs_embeds=next_emb,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            h_step = out.last_hidden_state[:, -1, :]

        decoded = [
            self.tokenizer.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False).strip()
            for seq in gen_tokens
        ]
        return decoded, bin_captures


def prepare_tokenized_sft_cache(run_dir: Path, rf_llm: RadioThinkRFLLM, rank: int) -> Path:
    tok_cache_p = run_dir / "cache/sft_tokenized_v1.pt"
    jsonl_p = run_dir / "cache/sft_5task_records.jsonl"
    if rank == 0:
        with jsonl_p.open("r", encoding="utf-8") as f_cnt:
            expected_lines = sum(1 for _ in f_cnt)
        need_build = True
        if tok_cache_p.is_file():
            try:
                old_d = torch.load(str(tok_cache_p), map_location="cpu", weights_only=False)
                if len(old_d.get("iq_idx", [])) == expected_lines:
                    need_build = False
            except Exception:
                need_build = True
        if need_build:
            t0 = time.perf_counter()
            print(f"[Stage3] Pre-tokenizing {expected_lines:,} SFT instruction records into compact integer arrays...", flush=True)
            iq_idxs, p_seqs, a_seqs, tasks = [], [], [], []
            with jsonl_p.open("r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    iq_idxs.append(int(rec["iq_idx"]))
                    p_seqs.append(rf_llm.build_prompt_ids(rec["prompt"]))
                    a_seqs.append(rf_llm.build_answer_ids(rec["answer"]))
                    tasks.append(rec["task"])
            tmp_p = tok_cache_p.with_name("sft_tokenized_v1.pt.tmp")
            torch.save({
                "iq_idx": np.array(iq_idxs, dtype=np.int32),
                "prompts": p_seqs,
                "answers": a_seqs,
                "tasks": tasks,
            }, tmp_p)
            os.replace(tmp_p, tok_cache_p)
            print(f"[Stage3] Tokenized {len(iq_idxs):,} records in {time.perf_counter()-t0:.1f}s -> {tok_cache_p}", flush=True)
    dist.barrier()
    return tok_cache_p


def collate_sft_batch(
    batch_indices: np.ndarray,
    iq_pool: np.ndarray,
    cond_pool: np.ndarray,
    tok_data: Dict,
    pad_id: int,
    hdr_off: int,
    device: torch.device,
):
    w_ids = tok_data["iq_idx"][batch_indices]
    iq_b = torch.from_numpy(np.asarray(iq_pool[w_ids], dtype=np.float32)).to(device, non_blocking=True)
    # Clamp w_ids for RFF pair records where iq_idx may be 0/1
    w_safe = np.clip(w_ids, 0, len(cond_pool) - 1)
    cond_b = torch.from_numpy(np.asarray(cond_pool[w_safe], dtype=np.float32)).to(device, non_blocking=True)

    full_seqs, ans_lens, p_lens = [], [], []
    for idx in batch_indices:
        ii = int(idx)
        p_s = tok_data["prompts"][ii]
        a_s = tok_data["answers"][ii]
        full_seqs.append(p_s + a_s)
        p_lens.append(len(p_s))
        ans_lens.append(len(a_s))

    max_l = max(len(s) for s in full_seqs)
    bsz = len(full_seqs)
    ids_lp = np.full((bsz, max_l), pad_id, dtype=np.int64)
    mask_lp = np.zeros((bsz, max_l), dtype=np.bool_)
    em_cols = np.zeros(bsz, dtype=np.int64)
    for b, s in enumerate(full_seqs):
        pad_n = max_l - len(s)
        ids_lp[b, pad_n:] = s
        mask_lp[b, pad_n:] = True
        em_cols[b] = pad_n + hdr_off

    return (
        iq_b,
        cond_b,
        torch.from_numpy(ids_lp).to(device, non_blocking=True),
        torch.from_numpy(mask_lp).to(device, non_blocking=True),
        torch.from_numpy(em_cols).to(device, non_blocking=True),
        ans_lens,
    )


def auto_pack_llm_vram(rf_llm: RadioThinkRFLLM, device: torch.device, world: int) -> Tuple[int, Dict]:
    """Probe per-GPU microbatch (20, 16, 12, 8, 6) on UNWRAPPED local rf_llm (zero NCCL inside try/except!)."""
    cands = (20, 16, 12, 8, 6)
    trials = []
    chosen = 8
    hdr_off = len(rf_llm.hdr_before_iq)
    dummy_p = rf_llm.hdr_before_iq + rf_llm.iq_block_ids + [100] * 64 + rf_llm.assistant_turn_ids
    dummy_a = [200] * 40 + [rf_llm.im_end_id]
    seq = dummy_p + dummy_a
    L = len(seq)

    for mb in cands:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        err = None
        t0 = time.perf_counter()
        try:
            iq_d = torch.randn(mb, 2, 1024, device=device, dtype=torch.float32)
            c_d = torch.ones(mb, 4, device=device, dtype=torch.float32)
            ids_d = torch.tensor(seq, device=device, dtype=torch.long)[None, :].expand(mb, L).clone()
            msk_d = torch.ones((mb, L), device=device, dtype=torch.bool)
            emc_d = torch.full((mb,), hdr_off, device=device, dtype=torch.long)
            alens = [len(dummy_a)] * mb
            with torch.autocast("cuda", dtype=torch.float16):
                lsum, ntok = rf_llm(iq_d, c_d, ids_d, msk_d, emc_d, alens)
                loss = lsum / max(1, ntok)
            loss.backward()
            rf_llm.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            del iq_d, c_d, ids_d, msk_d, emc_d, lsum, loss
        except torch.OutOfMemoryError:
            err = "OOM"
            rf_llm.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        # Leave ~5.5 GB headroom for DDP buckets + AdamW states + node09 display offset
        ok_local = int((err is None) and (res_mb <= 26200.0))
        ok_t = torch.tensor(ok_local, device=device, dtype=torch.int32)
        res_t = torch.tensor(res_mb, device=device, dtype=torch.float32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(res_t, op=dist.ReduceOp.MAX)
        all_ok = bool(ok_t.item() == 1)
        max_res = float(res_t.item())
        trials.append({"per_gpu_micro": mb, "global_batch": mb * world, "all_ok": all_ok, "max_reserved_mib": round(max_res, 1), "step_sec": round(dt, 3)})
        if all_ok:
            chosen = mb
            break

    return chosen, {"chosen_per_gpu_micro": chosen, "global_batch": chosen * world, "trials": trials}


def build_rf_llm_optimizer(rf_llm: RadioThinkRFLLM) -> torch.optim.AdamW:
    proj_decay, proj_nodecay = [], []
    lora_params = []
    ext_tok_params = [rf_llm.ext_embed, rf_llm.ext_lm_head]

    for name, p in rf_llm.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("ext_embed", "ext_lm_head"):
            continue
        if name.startswith("projector."):
            if p.ndim >= 2 and not name.endswith(".bias"):
                proj_decay.append(p)
            else:
                proj_nodecay.append(p)
        else:
            lora_params.append(p)

    return torch.optim.AdamW(
        [
            {"params": proj_decay, "lr": 2.0e-4, "base_lr": 2.0e-4, "weight_decay": 0.01},
            {"params": proj_nodecay, "lr": 2.0e-4, "base_lr": 2.0e-4, "weight_decay": 0.0},
            {"params": ext_tok_params, "lr": 3.0e-4, "base_lr": 3.0e-4, "weight_decay": 0.0},
            {"params": lora_params, "lr": 1.5e-4, "base_lr": 1.5e-4, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        eps=1.0e-6,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--encoder-pt", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=25), device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()

    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / "stage3_rf_llm"
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    done_p = out_dir / "stage3_complete.json"
    if args.smoke_steps == 0 and done_p.is_file():
        if rank == 0:
            print("[SKIP] Stage 3 RF-LLM training already completed.", flush=True)
        dist.destroy_process_group()
        return

    enc_pt = Path(args.encoder_pt) if args.encoder_pt else (run_dir / "stage1_encoder/checkpoints/final/encoder.pt")
    rf_llm = RadioThinkRFLLM(encoder_pt=enc_pt, device=device, lora_r=32, lora_alpha=64.0)
    tok_cache_p = prepare_tokenized_sft_cache(run_dir, rf_llm, rank)

    tok_data = torch.load(str(tok_cache_p), map_location="cpu", weights_only=False)
    iq_pool = np.load(run_dir / "cache/sft_iq_pool.npy")  # ~480 MB in RAM!
    cond_pool = np.load(run_dir / "cache/sft_iq_cond.npy")
    n_records = len(tok_data["iq_idx"])

    per_gpu_b, vram_report = auto_pack_llm_vram(rf_llm, device, world)
    rf_llm.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    ddp_llm = DDP(rf_llm, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    global_b = per_gpu_b * world
    if rank == 0:
        trainable_cnt = sum(p.numel() for p in rf_llm.parameters() if p.requires_grad)
        atomic_json(out_dir / "vram_autotune_stage3.json", {"trainable_params": trainable_cnt, **vram_report})
        print(
            f"[Stage3 Qwen3-4B 16xV100] Trainable={trainable_cnt/1e6:.2f}M, per_gpu={per_gpu_b}, "
            f"global_batch={global_b}, vram={json.dumps(vram_report)}",
            flush=True,
        )

    opt = build_rf_llm_optimizer(rf_llm)
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0)

    steps_per_epoch = n_records // global_b
    total_steps = args.smoke_steps if args.smoke_steps > 0 else (steps_per_epoch * args.epochs)
    warmup_steps = max(4, int(0.05 * total_steps))

    start_step = 1
    best_nll = float("inf")
    resume_p = ckpt_dir / "resume_latest.pt"
    if args.smoke_steps == 0 and resume_p.is_file():
        ck = torch.load(str(resume_p), map_location="cpu", weights_only=False)
        rf_llm.load_trainable_state_dict(ck["adapters"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"]) + 1
        best_nll = float(ck.get("best_nll", float("inf")))
        if rank == 0:
            print(f"[Stage3] Resumed from step {start_step - 1}", flush=True)

    hdr_off = len(rf_llm.hdr_before_iq)
    metrics_rows = []
    t_start = time.perf_counter()
    cur_ep = -1
    perm_all = None

    for step in range(start_step, total_steps + 1):
        ep_idx, step_in_ep = divmod(step - 1, max(1, steps_per_epoch))
        if ep_idx != cur_ep:
            cur_ep = ep_idx
            perm_all = np.random.default_rng(20261250 + cur_ep).permutation(n_records)

        g_start = (step_in_ep * global_b) % max(1, n_records - global_b)
        rank_slice = perm_all[g_start + rank * per_gpu_b : g_start + (rank + 1) * per_gpu_b]

        iq_b, cond_b, ids_lp, mask_lp, em_cols, ans_lens = collate_sft_batch(
            rank_slice, iq_pool, cond_pool, tok_data, rf_llm.pad_id, hdr_off, device
        )

        if step <= warmup_steps:
            lr_mult = step / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_mult = 0.10 + 0.45 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = pg["base_lr"] * lr_mult

        rf_llm.train()
        rf_llm.encoder.eval()
        opt.zero_grad(set_to_none=True)

        with torch.autocast("cuda", dtype=torch.float16):
            loss_sum, local_toks = ddp_llm(iq_b, cond_b, ids_lp, mask_lp, em_cols, ans_lens)

        tok_vec = torch.tensor([float(local_toks), float(loss_sum.detach().item())], device=device, dtype=torch.float64)
        dist.all_reduce(tok_vec, op=dist.ReduceOp.SUM)
        global_toks = max(1.0, float(tok_vec[0].item()))
        global_nll = float(tok_vec[1].item()) / global_toks

        # Exact global token-weighted causal Cross-Entropy scaling across DDP ranks!
        scaled_loss = loss_sum * (float(world) / global_toks)
        scaler.scale(scaled_loss).backward()
        scaler.unscale_(opt)
        trainable_params = [p for p in rf_llm.parameters() if p.requires_grad]
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0))
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % 25 == 0 or step == total_steps:
            if rank == 0:
                el = time.perf_counter() - t_start
                sps = (step - start_step + 1) * global_b / max(el, 1e-3)
                eta_m = (total_steps - step) * global_b / max(sps, 1.0) / 60.0
                mem_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                row = {
                    "step": step,
                    "epoch": cur_ep + 1,
                    "samples_seen": step * global_b,
                    "single_ce_nll": round(global_nll, 5),
                    "lr_mult": round(lr_mult, 5),
                    "grad_norm": round(gnorm, 4),
                    "vram_reserved_gb": round(mem_gb, 2),
                    "samples_per_sec": round(sps, 1),
                }
                metrics_rows.append(row)
                atomic_csv(log_dir / "stage3_rf_llm_metrics.csv", metrics_rows)
                print(
                    f"[Stage3 RF-LLM 16xV100] step={step}/{total_steps} (ep={cur_ep+1}) "
                    f"SingleCE_NLL={global_nll:.4f} grad={gnorm:.3f} VRAM={mem_gb:.1f}GB "
                    f"speed={sps:.1f} seq/s ETA={eta_m:.1f}m",
                    flush=True,
                )

        if args.smoke_steps == 0 and (step % 500 == 0 or (step % max(1, steps_per_epoch) == 0) or step == total_steps):
            if rank == 0:
                ad_sd = rf_llm.trainable_state_dict()
                torch.save(ad_sd, ckpt_dir / "last_adapter.pt")
                if global_nll < best_nll:
                    best_nll = global_nll
                    torch.save(ad_sd, ckpt_dir / "best_adapter.pt")
                tmp_r = resume_p.with_name("resume_latest.pt.tmp")
                torch.save({
                    "step": step,
                    "best_nll": best_nll,
                    "adapters": ad_sd,
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                }, tmp_r)
                os.replace(tmp_r, resume_p)
            dist.barrier()

    # Verify frozen Stage-II encoder never changed a single bit!
    assert encoder_tensor_sha256(rf_llm.encoder) == rf_llm.encoder_sha256

    if rank == 0:
        if args.smoke_steps > 0:
            # Save smoke adapter & verify batched KV-cached greedy decoding + <BIN_xxx> sub-bin expectation!
            torch.save(rf_llm.trainable_state_dict(), out_dir / "smoke_adapter.pt")
            sample_prompts = [
                "[PHY] fs=1.0000MHz; clk=1; N=1024; rms=1.0000\n[TASK] Deconstruct 3-level modulation hierarchy (Scheme -> Family -> Order) with low-SNR identifiability deferral.",
                "[PHY] fs=UNKNOWN; clk=0; N=32768; rms=0.8000\n[TASK] Estimate normalized symbol rate, fine CFO, rolloff factor, and in-band SNR using physical bin tokens.",
            ]
            dec_strs, bin_caps = rf_llm.generate_with_subbin(iq_b[:2], cond_b[:2], sample_prompts, max_new_tokens=48)
            atomic_json(out_dir / "smoke_stage3_pass.json", {
                "passed": True,
                "world_size": world,
                "per_gpu_micro": per_gpu_b,
                "global_batch": global_b,
                "vram_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
                "smoke_adapter_pt": str(out_dir / "smoke_adapter.pt"),
                "sample_generations": dec_strs,
                "sample_bin_captures_count": [len(c) for c in bin_caps],
                "last_row": metrics_rows[-1],
            })
        else:
            atomic_json(done_p, {
                "status": "STAGE3_COMPLETE",
                "total_steps": total_steps,
                "epochs": args.epochs,
                "global_batch": global_b,
                "total_instruction_samples_seen": total_steps * global_b,
                "best_ce_nll": round(best_nll, 5),
                "best_adapter_path": str(ckpt_dir / "best_adapter.pt"),
                "frozen_encoder_sha256": rf_llm.encoder_sha256,
                "wall_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
            })
            print("[Stage3 RF-LLM 16xV100] FULL SINGLE-LOSS RF-LLM TRAINING COMPLETE!", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
