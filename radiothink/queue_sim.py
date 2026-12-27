"""Dynamic-batching single-GPU Poisson arrival queue simulator."""
from __future__ import annotations

import math
from typing import Dict

import numpy as np


def simulate_dynamic_batch_queue(
    lam: float,
    locks_1000: np.ndarray,
    probes_1000: np.ndarray,
    batch1_mean_s: float,
    frame16_mean_s: float,
    frame16_p95_s: float,
    n_arrivals: int = 10000,
    b_max: int = 16,
    seed: int = 20261227,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    inter = rng.exponential(scale=1.0 / float(lam), size=n_arrivals)
    t_arr = np.cumsum(inter)
    scene_idx = rng.integers(0, len(locks_1000), size=n_arrivals)

    p_mean = max(float(np.mean(probes_1000)), 0.0)
    slope_b = (frame16_mean_s - batch1_mean_s) / 15.0
    t_fixed = batch1_mean_s - slope_b
    c0_per_scene = (4.8256 - 2.9132) / 15.0
    if p_mean > 1e-6:
        t_fixed_open = 2.9132 - c0_per_scene
        c_probe = max((frame16_mean_s - (t_fixed_open + 16.0 * c0_per_scene)) / (16.0 * p_mean), 0.0)
        t_base = t_fixed_open
    else:
        t_base = t_fixed
        c_probe = 0.0
    sigma_jitter = max((frame16_p95_s - frame16_mean_s) / 1.64485, 0.01)

    wait_times = np.empty(n_arrivals, dtype=np.float64)
    resp_times = np.empty(n_arrivals, dtype=np.float64)
    q_depths = []

    cursor = 0
    t_gpu_free = 0.0
    horizon_end = float(t_arr[-1])

    while cursor < n_arrivals:
        if t_arr[cursor] >= t_gpu_free:
            t_start = float(t_arr[cursor])
            b_sz = 1
            q_before = 0
        else:
            t_start = t_gpu_free
            n_ready = int(np.searchsorted(t_arr, t_start, side="right")) - cursor
            q_before = n_ready
            b_sz = min(n_ready, b_max)

        q_depths.append(q_before)
        b_slice = slice(cursor, cursor + b_sz)
        pr_sum = float(np.sum(probes_1000[scene_idx[b_slice]]))
        jit = float(rng.normal(0.0, sigma_jitter * math.sqrt(b_sz / 16.0)))
        srv_s = max(0.5, t_base + c0_per_scene * b_sz + c_probe * pr_sum + jit)
        t_done = t_start + srv_s

        wait_times[b_slice] = t_start - t_arr[b_slice]
        resp_times[b_slice] = t_done - t_arr[b_slice]

        t_gpu_free = t_done
        cursor += b_sz

    mu_max = 16.0 / frame16_mean_s
    rho_util = float(lam / mu_max)
    end_backlog = int(np.sum(t_arr <= horizon_end) - np.searchsorted(t_arr + resp_times, horizon_end, side="right"))

    t_service_start = t_arr + wait_times
    wait_in_horizon = np.maximum(0.0, np.minimum(t_service_start, horizon_end) - t_arr)
    mean_lq_time_avg = float(np.sum(wait_in_horizon) / horizon_end)

    t_comp = t_arr + resp_times
    done_in_window = t_comp <= horizon_end
    eff_locked_per_s = float(np.sum(locks_1000[scene_idx[done_in_window]])) / horizon_end

    return {
        "lambda_scenes_s": lam,
        "mu_max_scenes_s": round(mu_max, 2),
        "utilization_pct": round(rho_util * 100.0, 1),
        "stable": bool(rho_util < 0.99),
        "mean_wait_s": round(float(np.mean(wait_times)), 2),
        "p95_resp_s": round(float(np.percentile(resp_times, 95)), 2),
        "mean_lq_time_avg": round(mean_lq_time_avg, 2),
        "mean_dispatch_backlog": round(float(np.mean(q_depths)), 2),
        "end_backlog_scenes": max(0, end_backlog),
        "locked_targets_per_s": round(eff_locked_per_s, 3),
    }
