#!/usr/bin/env python3
"""Format four-subband physical candidate prompts and score text-LLM JSONL transcripts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import load_transcript_map, parse_llm_response
from radiothink.dsp import reconstruct_and_correlate


def build_candidate_table_prompt(wf: np.ndarray, z_dg: np.ndarray, z_c16: np.ndarray, directive: str) -> str:
    lines = [
        "[MISSION DIRECTIVE]",
        str(directive),
        "",
        "[WIDEBAND 4-SUBBAND PHYSICAL CANDIDATE TABLE (unit-RMS 1024-sample blind I/Q window, fs unknown)]",
        "All frequencies & symbol rates are in normalized cycles/sample in [-0.5, 0.5]; rolloff in [0.0, 0.60] (0.0 for constant-envelope FSK/FM).",
    ]
    for k in range(4):
        side = "upper(f>0)" if wf[k, 4] > 0 else "lower(f<0)"
        c6 = [round(float(x), 5) for x in z_c16[k, :6]]
        lines.append(
            f"- Band {k} ({side}): coarse_fc={float(wf[k, 0]):+.5f}, occ_bw={float(wf[k, 1]):.4f}, "
            f"rel_power={float(wf[k, 2]):+.2f}dB, est_inband_snr={float(z_dg[k, 3]):+.1f}dB, "
            f"crest={float(wf[k, 3]):.2f}, env_cv={float(z_dg[k, 5]):.3f}, "
            f"conjugate_mirror_coh={float(z_dg[k, 4]):.3f}, spec_flatness={float(z_dg[k, 6]):.3f}, "
            f"cyclic_baud_cand={float(z_dg[k, 7]):.4f}, carrier_cands_6={c6}"
        )
    lines.extend([
        "",
        "[TASK]",
        "Identify the target subband (0..3) satisfying [MISSION DIRECTIVE] after rejecting the dominant blocker and mirror/comb spur, "
        "and estimate the target signal's modulation and physical parameters.",
        'Return ONLY compact JSON with exact keys: {"band": <int 0..3>, "scheme": "<Single_Carrier|OFDM_MultiCarrier|CSS_ChirpSpread|FHSS_FreqHopping>", '
        '"family": "<ASK_OOK|PSK|QAM|APSK|FSK_CPM|AM|FM>", "order": <int in 0,2,4,8,16,32,64,128,256>, '
        '"sym_rate": <float 0.04..0.28>, "snr_db": <float 0..24>, "rolloff": <float 0.0..0.55>, "fc_norm": <float -0.44..0.44>, "bw_norm": <float 0.04..0.17>}',
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a text-LLM JSONL transcript on the 200-scene panel.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--suite", choices=["public", "b210"], default="b210")
    parser.add_argument("--transcript", type=Path, required=True)
    args = parser.parse_args()

    llm_dir = args.data_dir / "llm_200_panel"
    d_sub = np.load(llm_dir / f"{args.suite}_100_subset.npz", allow_pickle=False)
    recs = [json.loads(ln) for ln in (llm_dir / f"{args.suite}_100_panel.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    rmap = load_transcript_map(args.transcript)
    scale4 = np.load(ROOT / "radiothink/config/feature_normalization_stats.npz", allow_pickle=False)["scale4"].astype(np.float64)

    oks, ks, scs, fms, ors, p4s, fcs, bws = [], [], [], [], [], [], [], []
    for idx, r in enumerate(recs):
        ok, k, sch, fm, ov, p4, fc, bw = parse_llm_response(rmap[r["qid"]], d_sub["wide_feats"][idx])
        oks.append(ok); ks.append(k); scs.append(sch); fms.append(fm); ors.append(ov); p4s.append(p4); fcs.append(fc); bws.append(bw)

    lock_ok = np.array(ks) == d_sub["soi_slot"]
    fam_ok = np.array(fms) == d_sub["soi_family"]
    mod_ok = (np.array(scs) == d_sub["soi_scheme"]) & fam_ok & (np.array(ors) == d_sub["soi_order"])
    uns_m = d_sub["is_unseen_nl"] == 1
    y4 = d_sub["soi_params4"][:, :4].astype(np.float64)
    msk = np.ones((len(recs), 4), dtype=np.float64)
    msk[:, 2] = d_sub["soi_params4"][:, 4]
    err_v = (np.abs(np.array(p4s) - y4) * msk / scale4[None, :]).sum(1) / msk.sum(1)
    c1024, c64 = reconstruct_and_correlate(d_sub["obs_iq"], d_sub["ref_iq"], np.array(fcs), np.array(bws))
    print(json.dumps({
        "suite": args.suite,
        "transcript": args.transcript.name,
        "valid_json_pct": round(float(np.mean(oks) * 100.0), 2),
        "lock_pct": round(float(lock_ok.mean() * 100.0), 1),
        "unseen_nl_lock_pct": round(float(lock_ok[uns_m].mean() * 100.0), 1),
        "family_pct": round(float(fam_ok.mean() * 100.0), 1),
        "mod_pct": round(float(mod_ok.mean() * 100.0), 1),
        "param_err": round(float(err_v.mean()), 4),
        "rho64": round(float(c64.mean()), 4),
        "rho1024": round(float(c1024.mean()), 4),
    }, indent=2))


if __name__ == "__main__":
    main()
