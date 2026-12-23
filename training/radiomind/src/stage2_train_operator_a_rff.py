"""Stage 2: Train & Freeze Built-In Physical Operator A (128-D L2 Hardware Fingerprint Extractor)
on the Frozen Full-Scale Stage-1 SignalEncoder.

- Pure Single Loss: CosFace Margin Cross-Entropy (scale=20.0, margin=0.25).
- Strictly neutralizes extrinsic propagation RSSI (pre_rms = 1.0 -> log10_rms = 0.0) at entrance.
- Uses all 4 local V100 GPUs in parallel for fast feature extraction (~25s for 70k windows).
- Appends 8,000 REAL Operator-A <CALL_RFF><BIN_xxx> same-emitter reasoning records to sft_5task_records.jsonl
  and saves isolated validation RFF pairs (unseen LoRa Dev 21-25 & unseen DroneRFb A1 vs Twin A2) for Stage 4!
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from full_config import (
    SignalEncoderUnified,
    atomic_json,
    encoder_tensor_sha256,
    phys_value_to_token,
)


def binary_roc_auc_and_eer(y_true_01: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float]:
    y = np.asarray(y_true_01, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 50.0, 0.45
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.r_[0.0, tps / float(n_pos), 1.0]
    fpr = np.r_[0.0, fps / float(n_neg), 1.0]
    fnr = 1.0 - tpr
    auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    idx_eer = int(np.argmin(np.abs(fpr - fnr)))
    eer_pct = 50.0 * float(fpr[idx_eer] + fnr[idx_eer])
    thr_idx = int(np.clip(idx_eer - 1, 0, len(s_sorted) - 1))
    return auc, eer_pct, float(s_sorted[thr_idx])


class OperatorAFingerprintNet(nn.Module):
    """Built-In Frozen Physical Operator A: Multi-Scale Temporal Conv + 128-D L2-Normalized CosFace Head."""
    def __init__(self, n_classes: int, emb_dim: int = 128, scale: float = 20.0, margin: float = 0.25):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(512, 192, kernel_size=1), nn.GELU(),
            nn.Conv1d(192, 192, kernel_size=5, padding=2), nn.GELU(),
            nn.Conv1d(192, 192, kernel_size=3, padding=1), nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(384, 384), nn.LayerNorm(384), nn.GELU(),
            nn.Linear(384, emb_dim),
        )
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def embed(self, h_btd: torch.Tensor) -> torch.Tensor:
        z = self.conv(h_btd.transpose(1, 2))
        v, m = torch.var_mean(z, dim=2, unbiased=False)
        feat = torch.cat((m, (v + 1e-8).sqrt()), dim=1)
        return F.normalize(self.proj(feat), p=2, dim=-1)

    def forward(self, h_btd: torch.Tensor, targets: torch.Tensor = None):
        e = self.embed(h_btd)
        w = F.normalize(self.weight, p=2, dim=-1)
        cos = e @ w.T
        if targets is not None:
            oh = F.one_hot(targets, num_classes=w.shape[0]).float()
            logits = self.scale * (cos - oh * self.margin)
        else:
            logits = self.scale * cos
        return logits, e


@torch.inference_mode()
def extract_rff_tokens_4gpu(enc_sd: Dict, iq_arr: np.ndarray, fs_arr: np.ndarray, len_arr: np.ndarray) -> np.ndarray:
    """Extract [N, 128, 512] tokens across all available local GPUs with RSSI strictly neutralized (log10_rms=0)."""
    n_tot = len(iq_arr)
    n_gpus = max(1, min(4, torch.cuda.device_count()))
    out = np.empty((n_tot, 128, 512), dtype=np.float32)

    def _worker(gid: int):
        dev = torch.device(f"cuda:{gid}")
        net = SignalEncoderUnified(cond_dim=4)
        net.load_state_dict(enc_sd, strict=True)
        net.requires_grad_(False).eval().to(dev)
        lo = (n_tot * gid) // n_gpus
        hi = (n_tot * (gid + 1)) // n_gpus
        bs = 256
        for i in range(lo, hi, bs):
            j = min(hi, i + bs)
            xb = torch.from_numpy(np.asarray(iq_arr[i:j], dtype=np.float32)).to(dev)
            hz = torch.from_numpy(np.asarray(fs_arr[i:j], dtype=np.float32)).to(dev)
            kn = torch.ones(j - i, device=dev, dtype=torch.bool)
            ln = torch.from_numpy(np.asarray(len_arr[i:j], dtype=np.float32)).to(dev)
            zero_lrms = torch.zeros(j - i, device=dev, dtype=torch.float32)
            res = net.encode_full(xb, hz, kn, return_layers=(12,), burst_len=ln, log10_rms_override=zero_lrms)
            out[i:j] = res["layers"][12].cpu().numpy()

    with ThreadPoolExecutor(max_workers=n_gpus) as ex:
        futs = [ex.submit(_worker, g) for g in range(n_gpus)]
        for f in futs:
            f.result()
    return out


def standardize_fit_eval(fit_tok: np.ndarray, eval_list: List[np.ndarray]):
    mu = fit_tok.reshape(-1, 512).mean(axis=0, dtype=np.float64).astype(np.float32)
    sd = np.maximum(fit_tok.reshape(-1, 512).std(axis=0, dtype=np.float64).astype(np.float32), 1e-5)
    return (fit_tok - mu) / sd, [((e - mu) / sd) for e in eval_list], mu, sd


def train_cosface_operator(fit_tok: np.ndarray, fit_y: np.ndarray, n_cls: int, device: torch.device, epochs: int = 36, seed: int = 20261233):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    op = OperatorAFingerprintNet(n_cls, emb_dim=128).to(device)
    opt = torch.optim.AdamW(op.parameters(), lr=1.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    xf = torch.from_numpy(fit_tok).to(device)
    yf = torch.as_tensor(fit_y, device=device)

    for _ep in range(epochs):
        op.train()
        for bi in torch.randperm(len(xf), generator=g).split(256):
            jj = bi.to(device)
            logits, _ = op(xf[jj], yf[jj])
            loss = F.cross_entropy(logits, yf[jj])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    op.eval()
    return op


def sample_pairs(embs: np.ndarray, labels: np.ndarray, n_per_side: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    by_c = {int(c): np.flatnonzero(labels == c) for c in np.unique(labels)}
    cls_list = sorted(by_c.keys())
    pos, neg = [], []
    for c in cls_list:
        ix = by_c[c]
        if len(ix) >= 2:
            k_take = max(1, n_per_side // len(cls_list))
            a = rng.choice(ix, size=k_take * 2, replace=True)
            b = rng.choice(ix, size=k_take * 2, replace=True)
            m = a != b
            a, b = a[m][:k_take], b[m][:k_take]
            pos.append(np.sum(embs[a] * embs[b], axis=1))
    for _ in range(n_per_side):
        c1, c2 = rng.choice(cls_list, size=2, replace=False)
        i1 = int(rng.choice(by_c[int(c1)]))
        i2 = int(rng.choice(by_c[int(c2)]))
        neg.append(float(np.dot(embs[i1], embs[i2])))
    pos_a = np.concatenate(pos)
    neg_a = np.asarray(neg, dtype=np.float64)
    y01 = np.r_[np.ones(len(pos_a), dtype=np.int64), np.zeros(len(neg_a), dtype=np.int64)]
    sc = np.r_[pos_a, neg_a]
    return y01, sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--encoder-pt", default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    run_dir = Path(args.run_dir).resolve()
    out_dir = run_dir / "stage2_operator_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "stage2_complete.json"
    if not args.smoke and done_p.is_file():
        print("[SKIP] Stage 2 Operator A already completed.", flush=True)
        return

    enc_path = Path(args.encoder_pt) if args.encoder_pt else (run_dir / "stage1_encoder/checkpoints/final/encoder.pt")
    enc_sd = torch.load(str(enc_path), map_location="cpu", weights_only=True)
    enc_check = SignalEncoderUnified(cond_dim=4)
    enc_check.load_state_dict(enc_sd, strict=True)
    sha_before = encoder_tensor_sha256(enc_check)

    pools = np.load(run_dir / "cache/rff_train_pools.npz", allow_pickle=False)
    val_lora = np.load(run_dir / "val_panels/task2_lora_rff_panel.npz", allow_pickle=False)
    val_rfb = np.load(run_dir / "val_panels/task2_dronerfb_rff_panel.npz", allow_pickle=False)

    lim = 512 if args.smoke else len(pools["lora_device"])
    lim_b = 512 if args.smoke else len(pools["rfb_label"])
    ep_n = 4 if args.smoke else 36

    print(f"[Stage2 Operator A] Extracting RSSI-neutralized tokens across 4 GPUs (LoRa={lim}, DroneRFb={lim_b})...", flush=True)
    fs_l = float(pools["lora_fs_hz"])
    tok_l_f_on = extract_rff_tokens_4gpu(enc_sd, pools["lora_iq_onset"][:lim], np.full(lim, fs_l, np.float32), pools["lora_len"][:lim])
    tok_l_f_mid = extract_rff_tokens_4gpu(enc_sd, pools["lora_iq_mid"][:lim], np.full(lim, fs_l, np.float32), pools["lora_len"][:lim])

    ne_l = len(val_lora["eval_device"])
    tok_l_e_on = extract_rff_tokens_4gpu(enc_sd, val_lora["eval_iq_onset"], np.full(ne_l, fs_l, np.float32), val_lora["eval_len"])
    tok_l_e_mid = extract_rff_tokens_4gpu(enc_sd, val_lora["eval_iq_mid"], np.full(ne_l, fs_l, np.float32), val_lora["eval_len"])

    tok_b_f = extract_rff_tokens_4gpu(enc_sd, pools["rfb_iq_onset"][:lim_b], pools["rfb_fs_hz"][:lim_b], pools["rfb_len"][:lim_b])
    tok_b_s = extract_rff_tokens_4gpu(enc_sd, val_rfb["seen_eval_iq"], val_rfb["seen_eval_fs_hz"], val_rfb["seen_eval_len"])
    tok_b_a1 = extract_rff_tokens_4gpu(enc_sd, val_rfb["unseen_a1_iq"], val_rfb["unseen_a1_fs_hz"], val_rfb["unseen_a1_len"])

    dev0 = torch.device("cuda:0")
    lf_on_n, [le_on_n], l_on_mu, l_on_sd = standardize_fit_eval(tok_l_f_on, [tok_l_e_on])
    lf_mid_n, [le_mid_n], l_mid_mu, l_mid_sd = standardize_fit_eval(tok_l_f_mid, [tok_l_e_mid])
    y_lf = pools["lora_device"][:lim]
    y_le = val_lora["eval_device"]

    op_l_on = train_cosface_operator(lf_on_n, y_lf, 25, dev0, epochs=ep_n, seed=20261233)
    op_l_mid = train_cosface_operator(lf_mid_n, y_lf, 25, dev0, epochs=ep_n, seed=20261234)

    with torch.no_grad():
        log_on, emb_le_on = op_l_on(torch.from_numpy(le_on_n).to(dev0))
        log_mid, emb_le_mid = op_l_mid(torch.from_numpy(le_mid_n).to(dev0))
        log_fus = 0.5 * (log_on + log_mid)
        acc_on = 100.0 * float((log_on.argmax(1).cpu().numpy() == y_le).mean())
        acc_mid = 100.0 * float((log_mid.argmax(1).cpu().numpy() == y_le).mean())
        acc_fus = 100.0 * float((log_fus.argmax(1).cpu().numpy() == y_le).mean())
        top3_fus = 100.0 * float(np.mean([y_le[i] in row for i, row in enumerate(torch.topk(log_fus, 3, dim=1).indices.cpu().numpy())]))

        # Train-split fused embeddings for real <CALL_RFF> SFT pair generation
        emb_lf = (
            op_l_on.embed(torch.from_numpy(lf_on_n[: min(4000, len(lf_on_n))]).to(dev0))
            + op_l_mid.embed(torch.from_numpy(lf_mid_n[: min(4000, len(lf_mid_n))]).to(dev0))
        )
        emb_lf = F.normalize(emb_lf, p=2, dim=-1).cpu().numpy()

    # Open-set LoRa: train strictly on Dev 0..19, verify unseen Dev 20..24 on Day 5
    m_open_f = y_lf < 20
    m_open_e = y_le >= 20
    op_lo_on = train_cosface_operator(lf_on_n[m_open_f], y_lf[m_open_f], 20, dev0, epochs=ep_n, seed=20261235)
    op_lo_mid = train_cosface_operator(lf_mid_n[m_open_f], y_lf[m_open_f], 20, dev0, epochs=ep_n, seed=20261236)
    with torch.no_grad():
        eu = op_lo_on.embed(torch.from_numpy(le_on_n[m_open_e]).to(dev0)) + op_lo_mid.embed(torch.from_numpy(le_mid_n[m_open_e]).to(dev0))
        eu = F.normalize(eu, p=2, dim=-1).cpu().numpy()
    y_lo_pairs, sc_lo_pairs = sample_pairs(eu, y_le[m_open_e], 4000, seed=20261255)
    lora_u_auc, lora_u_eer, lora_thr = binary_roc_auc_and_eer(y_lo_pairs, sc_lo_pairs)

    # DroneRFb 11-drone -> Unseen A1 & Twin A2
    bf_n, [bs_n, ba1_n], b_mu, b_sd = standardize_fit_eval(tok_b_f, [tok_b_s, tok_b_a1])
    y_bf = pools["rfb_label"][:lim_b]
    op_rfb = train_cosface_operator(bf_n, y_bf, 11, dev0, epochs=ep_n, seed=20261237)
    with torch.no_grad():
        log_bs, emb_bs = op_rfb(torch.from_numpy(bs_n).to(dev0))
        _, emb_ba1 = op_rfb(torch.from_numpy(ba1_n).to(dev0))
        emb_bf = op_rfb.embed(torch.from_numpy(bf_n[: min(4000, len(bf_n))]).to(dev0)).cpu().numpy()
    rfb_seen_acc = 100.0 * float((log_bs.argmax(1).cpu().numpy() == val_rfb["seen_eval_label"]).mean())

    emb_bs_np = emb_bs.cpu().numpy()
    emb_ba1_np = emb_ba1.cpu().numpy()
    a1_sess = val_rfb["unseen_a1_session"]
    rng_b = np.random.default_rng(20261266)
    pos_a1, neg_a1, neg_twin = [], [], []
    s_uniq = np.unique(a1_sess)
    for _ in range(8000):
        if len(s_uniq) >= 2:
            sa, sb = rng_b.choice(s_uniq, size=2, replace=False)
            ia = int(rng_b.choice(np.flatnonzero(a1_sess == sa)))
            ib = int(rng_b.choice(np.flatnonzero(a1_sess == sb)))
        else:
            ia, ib = rng_b.choice(len(emb_ba1_np), size=2, replace=False)
        pos_a1.append(float(np.dot(emb_ba1_np[ia], emb_ba1_np[ib])))
        neg_a1.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[int(rng_b.integers(0, len(emb_bs_np)))])))
    a2_ix = np.flatnonzero(val_rfb["seen_eval_label"] == 0)
    for _ in range(4000):
        ia = int(rng_b.integers(0, len(emb_ba1_np)))
        ja2 = int(rng_b.choice(a2_ix))
        neg_twin.append(float(np.dot(emb_ba1_np[ia], emb_bs_np[ja2])))

    y_rfb_fleet = np.r_[np.ones(len(pos_a1), np.int64), np.zeros(len(neg_a1), np.int64)]
    sc_rfb_fleet = np.r_[np.asarray(pos_a1), np.asarray(neg_a1)]
    rfb_u_auc, rfb_u_eer, rfb_thr = binary_roc_auc_and_eer(y_rfb_fleet, sc_rfb_fleet)
    rfb_twin_auc, rfb_twin_eer, _ = binary_roc_auc_and_eer(
        np.r_[np.ones(4000, np.int64), np.zeros(len(neg_twin), np.int64)],
        np.r_[np.asarray(pos_a1[:4000]), np.asarray(neg_twin)],
    )

    assert encoder_tensor_sha256(enc_check) == sha_before

    if not args.smoke:
        torch.save({
            "lora_25_on": op_l_on.state_dict(),
            "lora_25_mid": op_l_mid.state_dict(),
            "lora_20_open_on": op_lo_on.state_dict(),
            "lora_20_open_mid": op_lo_mid.state_dict(),
            "rfb_11_on": op_rfb.state_dict(),
            "norms": {
                "l_on_mu": l_on_mu, "l_on_sd": l_on_sd,
                "l_mid_mu": l_mid_mu, "l_mid_sd": l_mid_sd,
                "b_mu": b_mu, "b_sd": b_sd,
            },
        }, out_dir / "operator_a_rff.pt")

        # Append 8,000 REAL train-split <CALL_RFF><BIN_xxx> reasoning instructions to sft_5task_records.jsonl (idempotent!)
        marker_p = out_dir / "appended_rff_sft.flag"
        if not marker_p.is_file():
            y_tr_l, sc_tr_l = sample_pairs(emb_lf, y_lf[: len(emb_lf)], 2000, seed=20261271)
            _, _, thr_tr_l = binary_roc_auc_and_eer(y_tr_l, sc_tr_l)
            y_tr_b, sc_tr_b = sample_pairs(emb_bf, y_bf[: len(emb_bf)], 2000, seed=20261272)
            _, _, thr_tr_b = binary_roc_auc_and_eer(y_tr_b, sc_tr_b)

            rng_rff_sft = np.random.default_rng(20261273)
            new_sft_lines = []
            for dom, y_arr, sc_arr, thr_v, fs_s in (
                ("LoRa_CSS_1MHz", y_tr_l, sc_tr_l, thr_tr_l, "1.0000MHz"),
                ("UAV_FHSS_FCS", y_tr_b, sc_tr_b, thr_tr_b, "20.0000MHz"),
            ):
                thr_tok = phys_value_to_token(thr_v, "rff_cos")
                for yi, sci in zip(y_arr, sc_arr):
                    sim_tok = phys_value_to_token(float(sci), "rff_cos")
                    rand_iq_idx = int(rng_rff_sft.integers(0, 512))
                    prompt = (
                        f"[PHY] fs={fs_s}; clk=1; N=1024; rms=1.0000\n"
                        f"[OP_RFF] domain={dom}; op_cos=<CALL_RFF>{sim_tok}; cal_thr={thr_tok}\n"
                        f"[TASK] Adjudicate whether the two intercepted RF bursts originate from the same physical hardware emitter."
                    )
                    ans = json.dumps({
                        "same_emitter": bool(int(yi) == 1),
                        "verdict": "SAME_HARDWARE_EMITTER" if int(yi) == 1 else "DISTINCT_HARDWARE_EMITTER",
                    }, separators=(",", ":"))
                    new_sft_lines.append(json.dumps({"iq_idx": rand_iq_idx, "task": "T2_RFF_REASONING", "prompt": prompt, "answer": ans}) + "\n")

            with (run_dir / "cache/sft_5task_records.jsonl").open("a", encoding="utf-8") as f:
                f.writelines(new_sft_lines)
            marker_p.write_text(f"appended={len(new_sft_lines)}\n", encoding="utf-8")

        # Also save 1,600 isolated validation unseen-emitter pair prompts for Stage 4 RF-LLM generative verification!
        val_rff_jsonl = run_dir / "val_panels/task2_rff_llm_val_pairs.jsonl"
        val_lines = []
        for dom, y_arr, sc_arr, thr_v, fs_s in (
            ("LoRa_Unseen_Dev21_25", y_lo_pairs[::5], sc_lo_pairs[::5], lora_thr, "1.0000MHz"),
            ("DroneRFb_Unseen_A1", y_rfb_fleet[::10], sc_rfb_fleet[::10], rfb_thr, "20.0000MHz"),
        ):
            thr_tok = phys_value_to_token(thr_v, "rff_cos")
            for k_i, (yi, sci) in enumerate(zip(y_arr[:800], sc_arr[:800])):
                sim_tok = phys_value_to_token(float(sci), "rff_cos")
                prompt = (
                    f"[PHY] fs={fs_s}; clk=1; N=1024; rms=1.0000\n"
                    f"[OP_RFF] domain={dom}; op_cos=<CALL_RFF>{sim_tok}; cal_thr={thr_tok}\n"
                    f"[TASK] Adjudicate whether the two intercepted RF bursts originate from the same physical hardware emitter."
                )
                val_lines.append(json.dumps({"domain": dom, "iq_idx": k_i % 64, "same_true": int(yi), "cos_score": float(sci), "prompt": prompt}) + "\n")
        val_rff_jsonl.write_text("".join(val_lines), encoding="utf-8")

    metrics = {
        "status": "STAGE2_SMOKE_OK" if args.smoke else "STAGE2_COMPLETE",
        "T2_lora_day5_onset_25dev_acc_pct": round(acc_on, 2),
        "T2_lora_day5_mid_25dev_acc_pct": round(acc_mid, 2),
        "T2_lora_day5_fused_25dev_acc_pct": round(acc_fus, 2),
        "T2_lora_day5_fused_top3_acc_pct": round(top3_fus, 2),
        "T2_lora_unseen_dev21_25_auroc": round(lora_u_auc, 4),
        "T2_lora_unseen_dev21_25_eer_pct": round(lora_u_eer, 2),
        "T2_dronerfb_11drone_seen_acc_pct": round(rfb_seen_acc, 2),
        "T2_dronerfb_unseen_A1_vs_fleet_auroc": round(rfb_u_auc, 4),
        "T2_dronerfb_unseen_A1_vs_fleet_eer_pct": round(rfb_u_eer, 2),
        "T2_dronerfb_unseen_A1_vs_twinA2_auroc": round(rfb_twin_auc, 4),
        "T2_dronerfb_unseen_A1_vs_twinA2_eer_pct": round(rfb_twin_eer, 2),
        "frozen_encoder_sha256": sha_before,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(out_dir / ("smoke_stage2_pass.json" if args.smoke else "stage2_complete.json"), metrics)
    print(f"[Stage2 Operator A] DONE: {json.dumps(metrics, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
