#!/usr/bin/env python3
"""Inference CLI for instruction-guided subband extraction and baseband waveform recovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from radiothink.dsp import (
    as_iq_batch,
    extract_wideband_anchors,
    normalize_unit_rms,
    reconstruct_and_correlate,
    recover_target_waveform,
)
from radiothink.model import (
    ALL_ORDERS,
    FAMILY_NAMES,
    SCHEME_NAMES,
    ConditionedFiLMMCLDNN,
    ConditionedSignalTransformer,
    RadioThinkUnifiedModel,
    encode_specialist_prompts,
)

ROOT = Path(__file__).resolve().parent
CKPT_MAP = {
    "4b": ("qwen3_4b", "checkpoints/radiothink_4b_unified_grpo.pt"),
    "1.7b": ("qwen3_1p7b", "checkpoints/radiothink_1p7b_unified_grpo.pt"),
    "0.6b": ("qwen3_0p6b", "checkpoints/radiothink_0p6b_unified_grpo.pt"),
    "compact_mt": ("compact_mt", "checkpoints/compact_mt_4l_unified_grpo.pt"),
    "4b_no_reasoning": ("qwen3_4b", "checkpoints/radiothink_4b_no_reasoning_retrained.pt"),
}
DEFAULT_PROMPT = (
    "Suppress the dominant high-power blocker and discard receiver image leakage and harmonic comb spurs. "
    "Among the surviving modulated emissions, extract the constant-envelope angle-modulated carrier (PSK/FSK/FM)."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RadioThink subband extraction and waveform recovery.")
    parser.add_argument(
        "--model",
        choices=["4b", "1.7b", "0.6b", "compact_mt", "4b_no_reasoning", "film_mcldnn", "signal_transformer"],
        default="4b",
    )
    parser.add_argument(
        "--policy",
        choices=["grpo", "open_loop", "sup_gain_1step", "sft_bc_3step", "verif_cascade", "exhaustive"],
        default="grpo",
    )
    parser.add_argument("--input", type=Path, default=ROOT / "data/evaluation/test_b210_simultaneous_300.npz")
    parser.add_argument("--prompt", type=str, default=None, help="Extraction instruction when --input is a raw .npy array.")
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--base-model-dir", type=Path, default=None, help="Local path to Qwen3-{0.6B,1.7B,4B} weights.")
    parser.add_argument("--num-scenes", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON or NPZ output path.")
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Input file not found: {args.input}. Run `python download.py` first.")

    ds_dict = {}
    if args.input.suffix.lower() == ".npy":
        arr = as_iq_batch(np.load(args.input, allow_pickle=False))
        n_eval = min(int(args.num_scenes), len(arr))
        raw_iq = arr[:n_eval]
        prompts = [args.prompt or DEFAULT_PROMPT] * n_eval
    else:
        ds = np.load(args.input, allow_pickle=False)
        ds_dict = {k: ds[k] for k in ds.files}
        iq_key = "obs_iq" if "obs_iq" in ds_dict else "raw_iq"
        arr = as_iq_batch(ds_dict[iq_key])
        n_eval = min(int(args.num_scenes), len(arr))
        raw_iq = arr[:n_eval]
        if args.prompt is not None:
            prompts = [args.prompt] * n_eval
        elif "prompts" in ds_dict:
            prompts = [str(p) for p in ds_dict["prompts"][:n_eval]]
        else:
            prompts = [DEFAULT_PROMPT] * n_eval

    dev = torch.device(args.device)
    pkg_cfg = ROOT / "radiothink/config"
    pkg_tok = ROOT / "radiothink/tokenizer"

    if args.model in ("film_mcldnn", "signal_transformer"):
        vocab = json.loads((pkg_cfg / "specialist_word_vocab.json").read_text(encoding="utf-8"))
        stats = np.load(pkg_cfg / "feature_normalization_stats.npz", allow_pickle=False)
        iq_norm = normalize_unit_rms(raw_iq)
        xc = iq_norm[:, 0].astype(np.complex128) + 1j * iq_norm[:, 1].astype(np.complex128)
        wc = np.zeros((n_eval, 4), dtype=np.float32)
        wf = np.zeros((n_eval, 4, 5), dtype=np.float32)
        for i in range(n_eval):
            wc[i], wf[i] = extract_wideband_anchors(xc[i])
        tok_ids = encode_specialist_prompts(prompts, vocab)

        if args.model == "film_mcldnn":
            net = ConditionedFiLMMCLDNN(len(vocab)).to(dev)
            ckpt_p = args.weights_dir / "specialists/conditioned_film_mcldnn.pt"
        else:
            net = ConditionedSignalTransformer(len(vocab)).to(dev)
            ckpt_p = args.weights_dir / "specialists/conditioned_signal_transformer.pt"
        net.load_state_dict(torch.load(str(ckpt_p), map_location=dev, weights_only=True), strict=True)
        net.eval()
        with torch.no_grad():
            l_sl, l_sc, l_fm, l_or, r_p4, r_fb = net(
                torch.as_tensor(iq_norm, dtype=torch.float32, device=dev),
                torch.as_tensor(wf, dtype=torch.float32, device=dev),
                torch.as_tensor(tok_ids, dtype=torch.long, device=dev),
            )
            pred_slot = l_sl.argmax(1).cpu().numpy()
            sch_idx = l_sc.argmax(1).cpu().numpy()
            fam_idx = l_fm.argmax(1).cpu().numpy()
            ord_val = [ALL_ORDERS[int(j)] for j in l_or.argmax(1).cpu().numpy()]
            p4_hat = stats["p4_med"][None, :] + r_p4.cpu().numpy() * stats["scale4"][None, :]
            fc_hat = wc[np.arange(n_eval), pred_slot] + (0.030 * torch.tanh(r_fb[:, 0])).cpu().numpy()
            bw_hat = (0.040 + 0.115 * torch.sigmoid(r_fb[:, 1])).cpu().numpy()
        rec_c = recover_target_waveform(iq_norm, fc_hat, bw_hat)
        recovered_iq = np.stack([rec_c.real, rec_c.imag], axis=1).astype(np.float32)
        probes = np.zeros(n_eval, dtype=np.int64)
        mod_jsons = [
            {"scheme": SCHEME_NAMES[int(sch_idx[i])], "family": FAMILY_NAMES[int(fam_idx[i])], "order": int(ord_val[i])}
            for i in range(n_eval)
        ]
        thinks = [""] * n_eval
    else:
        internal_scale, rel_ckpt = CKPT_MAP[args.model]
        enc_pt = args.weights_dir / "encoder/radiomind_12l_encoder.pt"
        ckpt_pt = args.weights_dir / rel_ckpt
        if not enc_pt.is_file() or not ckpt_pt.is_file():
            raise FileNotFoundError(f"Missing model weights under {args.weights_dir}. Run `python download.py` first.")
        net = RadioThinkUnifiedModel(
            scale_name=internal_scale,
            encoder_pt=enc_pt,
            tokenizer_dir=pkg_tok,
            stats_npz=pkg_cfg / "feature_normalization_stats.npz",
            device=dev,
            compact_config_json=pkg_cfg / "qwen3_compact_config.json",
            base_model_dir=args.base_model_dir,
        )
        net.load_unified_checkpoint(ckpt_pt, dev)
        res = net.infer_raw_waveforms(
            raw_iq, prompts, policy=args.policy, skip_think=(args.model == "4b_no_reasoning")
        )
        pred_slot = res["pred_slot"]
        probes = res["probes_used"]
        fc_hat = res["fc_hat"]
        bw_hat = res["bw_hat"]
        p4_hat = res["params4_hat"]
        mod_jsons = res["modulation_json"]
        thinks = res["think_texts"]
        recovered_iq = res["recovered_iq"]

    summary = {
        "model": args.model,
        "policy": args.policy if args.model not in ("film_mcldnn", "signal_transformer") else "open_loop",
        "num_scenes": n_eval,
        "mean_probes": round(float(np.mean(probes)), 3),
    }
    if "soi_slot" in ds_dict and "ref_iq" in ds_dict:
        gt_slot = ds_dict["soi_slot"][:n_eval]
        c1024, c64 = reconstruct_and_correlate(raw_iq, ds_dict["ref_iq"][:n_eval], fc_hat, bw_hat)
        summary["subband_lock_pct"] = round(float(np.mean(pred_slot == gt_slot) * 100.0), 2)
        summary["mean_rho64"] = round(float(np.mean(c64)), 4)
        summary["mean_rho1024"] = round(float(np.mean(c1024)), 4)

    records = []
    for i in range(n_eval):
        rec = {
            "scene_index": i,
            "pred_subband": int(pred_slot[i]),
            "probes_used": int(probes[i]),
            "fc_hat": round(float(fc_hat[i]), 5),
            "bw_hat": round(float(bw_hat[i]), 4),
            "params4_hat": [round(float(x), 4) for x in p4_hat[i]],
            "reasoning": thinks[i],
            "modulation": mod_jsons[i],
        }
        if "soi_slot" in ds_dict:
            rec["true_subband"] = int(ds_dict["soi_slot"][i])
        records.append(rec)

    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.suffix.lower() == ".npz":
            np.savez_compressed(
                args.output,
                pred_subband=pred_slot,
                probes_used=probes,
                fc_hat=fc_hat,
                bw_hat=bw_hat,
                params4_hat=p4_hat,
                recovered_iq=recovered_iq,
            )
        else:
            args.output.write_text(json.dumps({"summary": summary, "predictions": records}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
