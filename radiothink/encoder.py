"""12-layer masked RF encoder and three-domain (time, PSD, cyclostationary) token projector."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

NUM_TIME_SOFT_TOKENS = 65
NUM_FOURIER_SOFT_TOKENS = 8
NUM_CYCLIC_SOFT_TOKENS = 8
NUM_RF_SOFT_TOKENS = 81


def _sinusoidal_positions(tokens: int, dim: int) -> torch.Tensor:
    index = torch.arange(tokens, dtype=torch.float32)[:, None]
    phase = index * torch.exp(-math.log(10000.0) * torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1)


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


def build_phys_cond_4d(
    fs_hz: torch.Tensor,
    known: torch.Tensor,
    iq: torch.Tensor,
    burst_len: Optional[torch.Tensor] = None,
    log10_rms_override: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    good = known.bool() & torch.isfinite(fs_hz) & (fs_hz > 0)
    safe = torch.where(good, fs_hz, torch.ones_like(fs_hz) * 1.0e6)
    r2 = torch.stack((torch.log10(safe / 1.0e6), good.to(torch.float32)), -1).float()
    if burst_len is None:
        len_feat = torch.zeros_like(r2[:, 0])
    else:
        safe_len = torch.clamp(burst_len.float(), min=1024.0, max=1048576.0)
        len_feat = torch.clamp(torch.log10(safe_len / 1024.0), 0.0, 3.0)
    if log10_rms_override is not None:
        rms_feat = torch.clamp(log10_rms_override.float(), -1.5, 1.5)
    else:
        pw = iq.float().square().sum(dim=1).mean(dim=1)
        rms_feat = torch.clamp(torch.log10(torch.sqrt(torch.clamp(pw, min=1e-12))), -1.5, 1.5)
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
        self.blocks = nn.ModuleList(TransformerBlockDim(512, 8) for _ in range(12))
        self.final = nn.LayerNorm(512)
        self.rate = nn.Sequential(nn.Linear(self.cond_dim, 128), nn.GELU(), nn.Linear(128, 512))
        self.register_buffer("pos", _sinusoidal_positions(512, 512), persistent=False)

    def encode_full(
        self,
        iq: torch.Tensor,
        fs_hz: torch.Tensor,
        fs_known: torch.Tensor,
        return_layers=(0, 4, 12),
        burst_len: Optional[torch.Tensor] = None,
        log10_rms_override: Optional[torch.Tensor] = None,
    ) -> dict:
        if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] != 1024:
            raise ValueError(f"Expected I/Q tensor of shape (B, 2, 1024), got {tuple(iq.shape)}")
        cond = build_phys_cond_4d(fs_hz, fs_known, iq, burst_len=burst_len, log10_rms_override=log10_rms_override)
        h = self.stem(iq).transpose(1, 2)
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
        return {"layers": states, "rate_state": x[:, 0], "cond_vec": cond}


class MultiDomainProjector(nn.Module):
    def __init__(self, d_enc: int = 512, d_llm: int = 2560):
        super().__init__()
        self.b1 = nn.Conv1d(d_enc, 128, kernel_size=1)
        self.b3 = nn.Conv1d(d_enc, 128, kernel_size=3, padding=1)
        self.b5 = nn.Conv1d(d_enc, 128, kernel_size=5, padding=2)
        self.b9 = nn.Conv1d(d_enc, 128, kernel_size=9, padding=4)
        self.norm_ms = nn.LayerNorm(512)
        self.downsample = nn.Sequential(nn.Conv1d(512, 1024, kernel_size=2, stride=2), nn.GELU())
        self.cond_gate = nn.Sequential(nn.Linear(d_enc, 1024), nn.GELU())
        self.global_tok = nn.Sequential(nn.Linear(d_enc * 3, 1024), nn.LayerNorm(1024), nn.GELU())
        self.out_mlp = nn.Sequential(
            nn.Linear(1024, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm), nn.LayerNorm(d_llm),
        )

        self.equiv_norm = nn.LayerNorm(d_enc * 2)
        self.equiv_conv = nn.Sequential(
            nn.Conv1d(d_enc * 2, 512, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(512, 1024, kernel_size=2, stride=2), nn.GELU(),
        )
        self.equiv_global = nn.Sequential(nn.Linear(d_enc * 4, 1024), nn.LayerNorm(1024), nn.GELU())
        self.equiv_gate = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))

        self.register_buffer("hann1024", torch.hann_window(1024, periodic=True, dtype=torch.float32), persistent=False)
        self.register_buffer("hann256", torch.hann_window(256, periodic=True, dtype=torch.float32), persistent=False)
        self.register_buffer("f_coord128", torch.linspace(-0.49609375, 0.49609375, 128, dtype=torch.float32), persistent=False)

        fourier_in_dim = 128 + 128 + 20
        self.fourier_mlp = nn.Sequential(
            nn.LayerNorm(fourier_in_dim), nn.Linear(fourier_in_dim, 768), nn.GELU(),
            nn.Linear(768, NUM_FOURIER_SOFT_TOKENS * d_enc),
        )
        self.fourier_conv = nn.Sequential(
            nn.Conv1d(5, 192, kernel_size=7, stride=4, padding=3), nn.GELU(),
            nn.Conv1d(192, d_enc, kernel_size=5, stride=4, padding=2), nn.GELU(),
        )
        self.fourier_attn = TransformerBlockDim(dim=d_enc, n_heads=8)
        self.fourier_out_mlp = nn.Sequential(
            nn.Linear(d_enc, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm), nn.LayerNorm(d_llm),
        )

        cyclic_in_dim = 512 + 256 + 64 + 64 + 102
        self.cyclic_mlp = nn.Sequential(
            nn.LayerNorm(cyclic_in_dim), nn.Linear(cyclic_in_dim, 1024), nn.GELU(),
            nn.Linear(1024, NUM_CYCLIC_SOFT_TOKENS * d_enc),
        )
        self.cyclic_conv = nn.Sequential(
            nn.Conv1d(1, 128, kernel_size=9, stride=8, padding=4), nn.GELU(),
            nn.Conv1d(128, d_enc, kernel_size=9, stride=8, padding=4), nn.GELU(),
        )
        self.cyclic_attn = TransformerBlockDim(dim=d_enc, n_heads=8)
        self.cyclic_out_mlp = nn.Sequential(
            nn.Linear(d_enc, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm), nn.LayerNorm(d_llm),
        )

    def _compute_spectral_cyclic_profiles(self, iq_b2l: torch.Tensor, cond_b4: torch.Tensor):
        xf = iq_b2l.float()
        bsz = xf.shape[0]
        zr, zi = xf[:, 0], xf[:, 1]
        zc = torch.complex(zr, zi)

        w1024 = self.hann1024
        w1024_norm = float(w1024.square().sum().item())
        sp1024 = torch.fft.fftshift(torch.fft.fft(zc * w1024[None, :], dim=-1), dim=-1)
        p1024 = (sp1024.real.square() + sp1024.imag.square()) / max(w1024_norm, 1e-6)
        log_p1024 = 0.1 * torch.log10(torch.clamp(p1024, min=1e-7))
        psd128 = log_p1024.reshape(bsz, 128, 8).mean(dim=-1)
        p1024_sort, _ = torch.sort(log_p1024, dim=-1)
        psd_q64 = p1024_sort.reshape(bsz, 64, 16).mean(dim=-1)

        w256 = self.hann256
        w256_norm = float(w256.square().sum().item())
        segs256 = zc.unfold(1, 256, 64) * w256[None, None, :]
        sp256 = torch.fft.fftshift(torch.fft.fft(segs256, dim=-1), dim=-1)
        pw256 = (sp256.real.square() + sp256.imag.square()).mean(dim=1) / max(w256_norm, 1e-6)
        log_pw256 = 0.1 * torch.log10(torch.clamp(pw256, min=1e-7))
        welch128 = log_pw256.reshape(bsz, 128, 2).mean(dim=-1)
        pw256_sort, _ = torch.sort(log_pw256, dim=-1)
        welch_q64 = pw256_sort.reshape(bsz, 64, 4).mean(dim=-1)

        z2_segs = (zc * zc).unfold(1, 256, 128) * w256[None, None, :]
        sp_z2 = torch.fft.fftshift(torch.fft.fft(z2_segs, dim=-1), dim=-1)
        conj128 = (0.1 * torch.log10(torch.clamp((sp_z2.real.square() + sp_z2.imag.square()).mean(dim=1) / max(w256_norm, 1e-6), min=1e-7))).reshape(bsz, 128, 2).mean(dim=-1)

        dz = F.pad(zc[:, 1:] * torch.conj(zc[:, :-1]), (1, 0))
        dz_segs = dz.unfold(1, 256, 128) * w256[None, None, :]
        sp_dz = torch.fft.fftshift(torch.fft.fft(dz_segs, dim=-1), dim=-1)
        dphi128 = (0.1 * torch.log10(torch.clamp((sp_dz.real.square() + sp_dz.imag.square()).mean(dim=1) / max(w256_norm, 1e-6), min=1e-7))).reshape(bsz, 128, 2).mean(dim=-1)

        f_grid = self.f_coord128[None, :]
        p_above = F.relu(welch128 - welch_q64[:, 16:17])
        soft_moms = []
        for tau in (4.0, 12.0, 28.0, 60.0, 120.0):
            wt = F.softmax(tau * p_above, dim=-1)
            mu_f = (wt * f_grid).sum(dim=-1)
            df = f_grid - mu_f[:, None]
            var_f = (wt * df.square()).sum(dim=-1)
            std_f = torch.sqrt(torch.clamp(var_f, min=1e-8))
            skew_f = (wt * (df ** 3)).sum(dim=-1) / torch.clamp(std_f ** 3, min=1e-6)
            kurt_f = torch.clamp((wt * (df ** 4)).sum(dim=-1) / torch.clamp(var_f.square(), min=1e-8), 0.0, 12.0) / 12.0
            soft_moms.extend([mu_f, std_f, torch.clamp(skew_f, -3.0, 3.0) / 3.0, kurt_f])
        soft_coord_20 = torch.stack(soft_moms, dim=-1)

        f_ch = self.f_coord128[None, :].expand(bsz, -1)
        fourier_5x128 = torch.stack([psd128, welch128, conj128, dphi128, f_ch], dim=1)
        fourier_flat = torch.cat([psd128, welch128, soft_coord_20], dim=-1)

        env2 = zr.square() + zi.square()
        cyc2 = torch.fft.rfft((env2 - env2.mean(dim=-1, keepdim=True)) * w1024[None, :], n=1024, dim=-1)[:, 1:513]
        cyc2_512 = 0.1 * torch.log10(torch.clamp((cyc2.real.square() + cyc2.imag.square()) / 1024.0, min=1e-7))

        env1 = torch.sqrt(torch.clamp(env2, min=1e-8))
        cyc1 = torch.fft.rfft((env1 - env1.mean(dim=-1, keepdim=True)) * w1024[None, :], n=1024, dim=-1)[:, 1:257]
        cyc1_256 = 0.1 * torch.log10(torch.clamp((cyc1.real.square() + cyc1.imag.square()) / 1024.0, min=1e-7))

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
        glob_6 = torch.stack([lrms, fsk, logn, e_std, c42_mom, spec_ent], dim=-1)

        phs_102 = torch.cat([torch.stack(phs_feats, dim=-1), glob_6], dim=-1)
        cyclic_flat = torch.cat([cyc2_512, cyc1_256, psd_q64, welch_q64, phs_102], dim=-1)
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
        ht = h_12.transpose(1, 2)
        ms = F.gelu(torch.cat([self.b1(ht), self.b3(ht), self.b5(ht), self.b9(ht)], dim=1))
        ms = self.norm_ms((ms + ht).transpose(1, 2)).transpose(1, 2)
        seq64_base = self.downsample(ms).transpose(1, 2) + self.cond_gate(rate_state)[:, None, :]
        v12, m12 = torch.var_mean(h_12, dim=1, unbiased=False)
        g_base = self.global_tok(torch.cat([m12, (v12 + 1e-8).sqrt(), rate_state], dim=-1))[:, None, :]
        all65_base = torch.cat([g_base, seq64_base], dim=1)

        h_eq = self.equiv_norm(torch.cat([h_0, h_4], dim=-1))
        seq64_eq = self.equiv_conv(h_eq.transpose(1, 2)).transpose(1, 2)
        veq, meq = torch.var_mean(h_eq, dim=1, unbiased=False)
        g_eq = self.equiv_global(torch.cat([meq, (veq + 1e-8).sqrt()], dim=-1))[:, None, :]
        all65_eq = torch.cat([g_eq, seq64_eq], dim=1)
        time65 = self.out_mlp(all65_base + torch.tanh(self.equiv_gate) * all65_eq)

        fourier_5x128, fourier_flat, cyc_1x512, cyclic_flat = self._compute_spectral_cyclic_profiles(iq_b2l, cond_b4)
        f_tok = self.fourier_mlp(fourier_flat).view(bsz, NUM_FOURIER_SOFT_TOKENS, -1) + self.fourier_conv(fourier_5x128).transpose(1, 2)
        f_tok = self.fourier_attn(f_tok)
        fourier8 = self.fourier_out_mlp(f_tok)

        c_tok = self.cyclic_mlp(cyclic_flat).view(bsz, NUM_CYCLIC_SOFT_TOKENS, -1) + self.cyclic_conv(cyc_1x512).transpose(1, 2)
        c_tok = self.cyclic_attn(c_tok)
        cyclic8 = self.cyclic_out_mlp(c_tok)
        return torch.cat([time65, fourier8, cyclic8], dim=1)
