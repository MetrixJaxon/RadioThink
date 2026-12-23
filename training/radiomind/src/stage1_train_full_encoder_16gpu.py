"""Stage 1: 16xV100-32GB Multi-Node DDP Full-Scale Physics-Conditioned SignalEncoder Pretraining.

- Pure Single Loss: P0 Masked Latent Prediction (Student + EMA Teacher top-8 layer avg, Smooth L1).
- Zero class, modulation, or device labels accessed anywhere.
- Automatic High-VRAM Packer: fills ~18-27 GB / 32 GB VRAM per V100 across all 16 GPUs (Global Batch ~ 4096-6144).
- Reads each node's local 16.0 GiB /dev/shm/ssl_iq_node{node_rank}.npy RAM cache (16.78M unique clean windows)
  with continuous online CFO, phase, real hardware noise-pool SNR mixing, gain, 20% clock dropout & 50% RMS dropout!
"""
import argparse
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from full_config import (
    F0_ENCODER_PT,
    F0_FILE_SHA256,
    F0_TENSOR_SHA256,
    SignalEncoderUnified,
    _reset_v1_layer,
    atomic_csv,
    atomic_json,
    build_phys_cond_4d,
    encoder_tensor_sha256,
    sha256_file,
)


def mixkey(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def u64_to_unit_float(u: np.ndarray) -> np.ndarray:
    return ((u >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))).astype(np.float32)


def p0_region_masks(slot_ids: np.ndarray, step_k: int, seed: int = 20261229) -> np.ndarray:
    base = mixkey(slot_ids.astype(np.uint64) ^ np.uint64(step_k * 1315423911 + seed))
    scores = mixkey(base[:, None] ^ mixkey(np.arange(16, dtype="<u8")[None, :]))
    return np.sort(np.argsort(scores, axis=1, kind="stable")[:, :8], axis=1).astype("<i8")


class LatentStudentUnified(nn.Module):
    def __init__(self, cond_dim: int = 4):
        super().__init__()
        self.encoder = SignalEncoderUnified(cond_dim=cond_dim)
        self.mask_embedding = nn.Parameter(torch.empty(512))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.predictor = nn.Sequential(nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 512))
        self.predictor.apply(_reset_v1_layer)

    def forward(self, iq: torch.Tensor, cond_vec: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
        x = self.encoder.local_tokens(iq)
        hidden = (
            torch.zeros((len(x), 16), dtype=torch.bool, device=x.device)
            .scatter_(1, regions, True)
            .repeat_interleave(8, dim=1)
        )
        x = torch.where(hidden[:, :, None], self.mask_embedding.to(x.dtype), x)
        x = torch.cat((self.encoder.rate(cond_vec.to(x.dtype))[:, None], x + self.encoder.pos[:128].to(x.dtype)), dim=1)
        for block in self.encoder.blocks:
            x = block(x)
        return self.predictor(self.encoder.final(x)[:, 1:])


@torch.no_grad()
def compute_teacher_target(teacher: SignalEncoderUnified, iq: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
    x = teacher.local_tokens(iq)
    x = torch.cat((teacher.rate(cond_vec.to(x.dtype))[:, None], x + teacher.pos[:128].to(x.dtype)), dim=1)
    z = None
    for i, block in enumerate(teacher.blocks, 1):
        x = block(x)
        if i >= 5:
            y = F.layer_norm(x[:, 1:].float(), (512,), eps=1e-5)
            z = y if z is None else (z + y)
    return (z * 0.125).detach()


def create_student_teacher() -> Tuple[LatentStudentUnified, SignalEncoderUnified]:
    assert sha256_file(F0_ENCODER_PT) == F0_FILE_SHA256
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261210)
        student = LatentStudentUnified(cond_dim=4)
    f0_sd = torch.load(str(F0_ENCODER_PT), map_location="cpu", weights_only=True)
    student.encoder.load_from_f0_state_dict(f0_sd)
    ref2 = SignalEncoderUnified(cond_dim=2)
    ref2.load_from_f0_state_dict(f0_sd)
    assert encoder_tensor_sha256(ref2) == F0_TENSOR_SHA256
    del ref2
    teacher = copy.deepcopy(student.encoder).requires_grad_(False).eval()
    return student, teacher


def build_optimizer(student: LatentStudentUnified, peak_lr: float) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in student.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or name.endswith(".bias") or "mask_embedding" in name or ".n1." in name or ".n2." in name or ".final." in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=peak_lr,
        betas=(0.9, 0.95),
        eps=1.0e-6,
    )


def apply_unlabeled_views_4d_gpu(
    iq_gpu: torch.Tensor,
    noise_bank_gpu: torch.Tensor,
    is_ddc_cpu: np.ndarray,
    fs_hz_gpu: torch.Tensor,
    fs_kn_gpu: torch.Tensor,
    clean_len_gpu: torch.Tensor,
    pre_rms_gpu: torch.Tensor,
    seed_slots: np.ndarray,
    n_grid_gpu: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    s_u64 = seed_slots.astype(np.uint64)
    u = np.stack([u64_to_unit_float(mixkey(s_u64 ^ np.uint64(0xA511E9B3 + 7919 * j))) for j in range(10)], axis=1)
    u_gpu = torch.from_numpy(u).to(iq_gpu.device, non_blocking=True)
    ddc_gpu = torch.from_numpy(is_ddc_cpu.astype(np.bool_)).to(iq_gpu.device, non_blocking=True)

    z = torch.complex(iq_gpu[:, 0, :], iq_gpu[:, 1, :])
    is_pure_noise = u_gpu[:, 0] < 0.02
    noise_idx = (u_gpu[:, 1] * len(noise_bank_gpu)).long().clamp(0, len(noise_bank_gpu) - 1)
    nw = noise_bank_gpu[noise_idx]
    z_noise = torch.complex(nw[:, 0, :], nw[:, 1, :])

    p_cfo = torch.where(ddc_gpu, torch.full_like(u_gpu[:, 2], 0.55), torch.full_like(u_gpu[:, 2], 0.25))
    do_cfo = (u_gpu[:, 2] < p_cfo) & (~is_pure_noise)
    df_cps = (u_gpu[:, 3] * 0.40 - 0.20) * do_cfo.float()
    phi0 = u_gpu[:, 4] * (2.0 * math.pi) - math.pi
    phase_traj = phi0[:, None] + (2.0 * math.pi) * df_cps[:, None] * n_grid_gpu[None, :]
    z = z * torch.polar(torch.ones_like(phase_traj), phase_traj)

    do_snr = (u_gpu[:, 5] < 0.42) & (~is_pure_noise)
    snr_db = -2.0 + u_gpu[:, 6] * 28.0
    noise_scale = torch.where(do_snr, torch.pow(10.0, -snr_db / 20.0), torch.zeros_like(snr_db))
    z = z + noise_scale[:, None] * z_noise
    rms_curr = torch.sqrt(torch.clamp(z.real.square().mean(dim=1) + z.imag.square().mean(dim=1), min=1e-12))
    z = z / rms_curr[:, None]
    z = torch.where(is_pure_noise[:, None], z_noise, z)

    log10_g = math.log10(0.18) + u_gpu[:, 7] * (math.log10(2.10) - math.log10(0.18))
    gain = torch.pow(10.0, log10_g)
    z = z * gain[:, None]
    out_iq = torch.stack((z.real, z.imag), dim=1).float()

    # 20% clock-masking dropout + 50% RMS power-masking dropout (prevents RSSI shortcutting!)
    kn_vis = fs_kn_gpu.bool() & (u_gpu[:, 8] >= 0.20)
    fs_vis = torch.where(kn_vis, fs_hz_gpu, torch.zeros_like(fs_hz_gpu))
    len_vis = torch.where(is_pure_noise, torch.full_like(clean_len_gpu, 1024.0), clean_len_gpu)
    lrms_raw = torch.log10(torch.clamp(pre_rms_gpu * gain, min=1e-5))
    lrms_vis = torch.where(u_gpu[:, 9] < 0.50, torch.zeros_like(lrms_raw), lrms_raw)
    cond = build_phys_cond_4d(fs_vis, kn_vis, out_iq, burst_len=len_vis, log10_rms_override=lrms_vis)
    return out_iq, cond


def compute_eff_rank(mat_2d: np.ndarray) -> float:
    a = mat_2d.astype(np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    cov = (a.T @ a) / max(1, len(a) - 1)
    eig = np.maximum(0.0, np.linalg.eigvalsh(cov))[::-1]
    s = float(eig.sum())
    if s <= 1e-16:
        return 0.0
    p = eig[eig > 0] / s
    return float(np.exp(-np.sum(p * np.log(p))))


def auto_pack_ssl_vram(local_student: LatentStudentUnified, teacher: SignalEncoderUnified, device: torch.device, world: int) -> Tuple[int, Dict]:
    """Probe per-GPU batch sizes on UNWRAPPED local_student (zero NCCL inside try/except -> immune to asymmetric OOM across nodes!)."""
    cands = (768, 640, 512, 384, 256, 128)
    trials = []
    chosen = 256
    for mb in cands:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        err = None
        t0 = time.perf_counter()
        try:
            x_d = torch.randn(mb, 2, 1024, device=device, dtype=torch.float32)
            c_d = torch.zeros(mb, 4, device=device, dtype=torch.float32)
            m_d = torch.arange(8, device=device, dtype=torch.long)[None, :].expand(mb, -1)
            with torch.autocast("cuda", dtype=torch.float16):
                with torch.no_grad():
                    zt = compute_teacher_target(teacher, x_d, c_d)
                ps = local_student(x_d, c_d, m_d)
                ix = torch.arange(mb, device=device)[:, None]
                loss = F.smooth_l1_loss(ps.reshape(mb, 16, 8, 512)[ix, m_d].float(), zt.reshape(mb, 16, 8, 512)[ix, m_d].float())
            loss.backward()
            local_student.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            del x_d, c_d, m_d, zt, ps, loss
        except torch.OutOfMemoryError:
            err = "OOM"
            local_student.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        res_mb = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

        # Leave ~5.5 GB headroom for DDP gradient buckets & uneven Xorg footprint across nodes
        ok_local = int((err is None) and (res_mb <= 26200.0))
        ok_t = torch.tensor(ok_local, device=device, dtype=torch.int32)
        res_t = torch.tensor(res_mb, device=device, dtype=torch.float32)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(res_t, op=dist.ReduceOp.MAX)
        all_ok = bool(ok_t.item() == 1)
        max_res = float(res_t.item())
        trials.append({"per_gpu_batch": mb, "global_batch": mb * world, "all_ok": all_ok, "max_reserved_mib": round(max_res, 1), "step_sec": round(dt, 3)})
        if all_ok:
            chosen = mb
            break

    return chosen, {"chosen_per_gpu_batch": chosen, "global_batch": chosen * world, "trials": trials}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--total-steps", type=int, default=8192)
    ap.add_argument("--smoke-steps", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=25), device_id=device)
    rank = dist.get_rank()
    world = dist.get_world_size()
    node_rank = rank // 4

    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / "stage1_encoder"
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    done_p = out_dir / "stage1_complete.json"
    if args.smoke_steps == 0 and done_p.is_file():
        if rank == 0:
            print("[SKIP] Stage 1 full encoder pretraining already completed.", flush=True)
        dist.destroy_process_group()
        return

    shm_dir = Path("/dev/shm") / f"radiothink_full_v1_{run_dir.name}"
    iq_mm = np.load(shm_dir / f"ssl_iq_node{node_rank}.npy", mmap_mode="r")
    meta_z = np.load(shm_dir / f"ssl_meta_node{node_rank}.npz")
    fs_all = meta_z["fs_eff_hz"]
    fsk_all = meta_z["fs_known"]
    len_all = meta_z["clean_len"]
    rms_all = meta_z["pre_rms"]
    src_all = meta_z["src_idx"]
    is_ddc_all = np.isin(src_all, [1, 2, 3, 6])  # nist, dronerfa, dronerfb, powder_pcp
    n_shard = len(iq_mm)

    noise_np = np.load(run_dir / "cache/clean_noise_bank.npy")
    noise_gpu = torch.from_numpy(noise_np).to(device)
    n_grid_gpu = torch.arange(1024, device=device, dtype=torch.float32)

    student_probe, teacher_probe = create_student_teacher()
    student_probe.to(device)
    teacher_probe.to(device)
    per_gpu_b, vram_report = auto_pack_ssl_vram(student_probe, teacher_probe, device, world)
    global_b = per_gpu_b * world
    if rank == 0:
        atomic_json(out_dir / "vram_autotune_stage1.json", vram_report)
        print(f"[Stage1 16xV100] VRAM Auto-Packed: per_gpu_batch={per_gpu_b}, global_batch={global_b}, report={json.dumps(vram_report)}", flush=True)

    # Re-create fresh F0 weights after local VRAM probe, then wrap DDP cleanly!
    del student_probe, teacher_probe
    torch.cuda.empty_cache()
    student, teacher = create_student_teacher()
    student.to(device)
    teacher.to(device)
    ddp_student = DDP(student, device_ids=[local_rank], broadcast_buffers=False)

    total_steps = args.smoke_steps if args.smoke_steps > 0 else args.total_steps
    peak_lr = min(4.5e-4, 1.0e-4 * math.sqrt(global_b / 128.0))
    min_lr = 2.0e-5
    warmup_steps = max(4, min(600, total_steps // 12))
    opt = build_optimizer(student, peak_lr=peak_lr)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    start_step = 1
    resume_p = ckpt_dir / "resume_latest.pt"
    if args.smoke_steps == 0 and resume_p.is_file():
        ck = torch.load(str(resume_p), map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        teacher.load_state_dict(ck["teacher"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"]) + 1
        if rank == 0:
            print(f"[Stage1] Resumed from step {start_step - 1}", flush=True)

    # Disjoint slice of local node shard per local GPU (0..3)
    sub_n = n_shard // 4
    lo_idx = local_rank * sub_n
    hi_idx = lo_idx + sub_n

    metrics_rows = []
    t_start = time.perf_counter()
    rng_rank = np.random.default_rng(20261230 + rank * 101)
    perm_local = rng_rank.permutation(sub_n) + lo_idx
    cursor = ((start_step - 1) * per_gpu_b) % sub_n

    for step in range(start_step, total_steps + 1):
        if cursor + per_gpu_b > sub_n:
            perm_local = rng_rank.permutation(sub_n) + lo_idx
            cursor = 0
        idx_b = perm_local[cursor : cursor + per_gpu_b]
        cursor += per_gpu_b

        iq_cpu = np.asarray(iq_mm[idx_b], dtype=np.float32)
        iq_raw_gpu = torch.from_numpy(iq_cpu).to(device, non_blocking=True)
        fs_g = torch.from_numpy(fs_all[idx_b]).to(device, non_blocking=True)
        fsk_g = torch.from_numpy(fsk_all[idx_b]).to(device, non_blocking=True)
        len_g = torch.from_numpy(len_all[idx_b].astype(np.float32)).to(device, non_blocking=True)
        rms_g = torch.from_numpy(rms_all[idx_b]).to(device, non_blocking=True)

        seed_slots = (step * global_b + rank * per_gpu_b + np.arange(per_gpu_b, dtype=np.int64))
        iq_view, cond_4d = apply_unlabeled_views_4d_gpu(
            iq_raw_gpu, noise_gpu, is_ddc_all[idx_b], fs_g, fsk_g, len_g, rms_g, seed_slots, n_grid_gpu
        )
        masks_np = p0_region_masks(seed_slots, step)
        masks_g = torch.from_numpy(masks_np).to(device, non_blocking=True)

        if step <= warmup_steps:
            lr_now = 1.0e-6 + (peak_lr - 1.0e-6) * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            lr_now = min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            with torch.no_grad():
                z_tgt = compute_teacher_target(teacher, iq_view, cond_4d)
            p_pred = ddp_student(iq_view, cond_4d, masks_g)
            ix = torch.arange(per_gpu_b, device=device)[:, None]
            pm = p_pred.reshape(per_gpu_b, 16, 8, 512)[ix, masks_g].float()
            zm = z_tgt.reshape(per_gpu_b, 16, 8, 512)[ix, masks_g].float()
            loss = F.smooth_l1_loss(pm, zm, beta=1.0, reduction="mean")

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        scale_bef = scaler.get_scale()
        scaler.step(opt)
        scaler.update()

        if scaler.get_scale() >= scale_bef:
            tau = 0.996 + 0.0038 * min(1.0, step / float(max(1, total_steps)))
            with torch.no_grad():
                torch._foreach_lerp_(list(teacher.parameters()), list(student.encoder.parameters()), 1.0 - tau)

        if step == 1 or step % 50 == 0 or step == total_steps:
            loss_det = loss.detach()
            dist.all_reduce(loss_det, op=dist.ReduceOp.AVG)
            if rank == 0:
                pooled_t = z_tgt.mean(dim=1).float().cpu().numpy()
                trank = compute_eff_rank(pooled_t)
                el = time.perf_counter() - t_start
                wps = (step - start_step + 1) * global_b / max(el, 1e-3)
                eta_m = (total_steps - step) * global_b / max(wps, 1.0) / 60.0
                mem_gb = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
                row = {
                    "step": step,
                    "windows_seen": step * global_b,
                    "loss_smooth_l1": round(float(loss_det.item()), 6),
                    "lr": round(lr_now, 7),
                    "grad_norm": round(gnorm, 4),
                    "teacher_pooled_eff_rank": round(trank, 2),
                    "vram_reserved_gb": round(mem_gb, 2),
                    "win_per_sec": round(wps, 1),
                }
                metrics_rows.append(row)
                atomic_csv(log_dir / "stage1_train_metrics.csv", metrics_rows)
                print(
                    f"[Stage1 16xV100] step={step}/{total_steps} ({step*global_b/1e6:.2f}M win) "
                    f"loss={row['loss_smooth_l1']:.5f} lr={lr_now:.2e} T_rank={trank:.2f} "
                    f"VRAM={mem_gb:.1f}GB speed={wps:.0f} win/s ETA={eta_m:.1f}m",
                    flush=True,
                )

        if args.smoke_steps == 0 and (step % 2048 == 0 or step == total_steps):
            if rank == 0:
                ms_dir = ckpt_dir / f"step_{step:06d}"
                ms_dir.mkdir(parents=True, exist_ok=True)
                enc_sd = {k: v.detach().cpu() for k, v in student.encoder.state_dict().items()}
                tea_sd = {k: v.detach().cpu() for k, v in teacher.state_dict().items()}
                torch.save(enc_sd, ms_dir / "encoder.pt")
                torch.save(tea_sd, ms_dir / "teacher_encoder.pt")
                atomic_json(ms_dir / "receipt.json", {
                    "step": step,
                    "windows_seen": step * global_b,
                    "student_sha256": encoder_tensor_sha256(student.encoder),
                    "teacher_sha256": encoder_tensor_sha256(teacher),
                })
                tmp_r = resume_p.with_name("resume_latest.pt.tmp")
                torch.save({
                    "step": step,
                    "student": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    "teacher": tea_sd,
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                }, tmp_r)
                os.replace(tmp_r, resume_p)
            dist.barrier()

    if rank == 0:
        if args.smoke_steps > 0:
            enc_sd = {k: v.detach().cpu() for k, v in student.encoder.state_dict().items()}
            torch.save(enc_sd, out_dir / "smoke_encoder.pt")
            atomic_json(out_dir / "smoke_stage1_pass.json", {
                "passed": True,
                "world_size": world,
                "per_gpu_batch": per_gpu_b,
                "global_batch": global_b,
                "vram_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 2),
                "smoke_encoder_pt": str(out_dir / "smoke_encoder.pt"),
                "last_row": metrics_rows[-1],
            })
        else:
            final_dir = ckpt_dir / "final"
            final_dir.mkdir(parents=True, exist_ok=True)
            enc_sd = {k: v.detach().cpu() for k, v in student.encoder.state_dict().items()}
            torch.save(enc_sd, final_dir / "encoder.pt")
            atomic_json(done_p, {
                "status": "STAGE1_COMPLETE",
                "total_steps": total_steps,
                "global_batch": global_b,
                "total_windows_exposed": total_steps * global_b,
                "encoder_path": str(final_dir / "encoder.pt"),
                "encoder_tensor_sha256": encoder_tensor_sha256(student.encoder),
                "wall_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
            })
            print("[Stage1 16xV100] FULL PRETRAINING COMPLETE!", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
