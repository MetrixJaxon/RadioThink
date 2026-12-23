"""Aggregate and print all USRP B210 Zero-Shot Hardware Testbed model summaries + 95% CIs."""
from __future__ import annotations

import json
from pathlib import Path

RES_DIR = Path("./workspace_data/RadioThink_Full_v1/usrp_b210_ota_20261215/results")

MODEL_ORDER = [
    ("Classical_DSP", "Classical Welch DSP"),
    ("ResNet18_1D", "ResNet18-1D"),
    ("MCLDNN", "MCLDNN"),
    ("PET_CGDNN", "PET-CGDNN"),
    ("Vanilla_IQ_MAE", "Vanilla IQ-MAE (SSL)"),
    ("RadioMind_Full_Probes", "RadioMind Probes (Ours)"),
    ("QWEN3_TEXT", "Qwen3-4B-Instruct (v2)"),
    ("DeepSeek_V4_Pro", "DeepSeek-V4-Pro (v2)"),
    ("GPT_63_Astra", "GPT-6.3-Astra (v2)"),
    ("MERLIN", "MERLIN"),
    ("MERLIN_AMC", "MERLIN-AMC"),
    ("SinglePass_EM_MLLM", "Single-Pass EM-MLLM"),
    ("RadioBridge_SFT_v2", "RadioBridge (Ours)"),
    ("RadioThink_GRPO_v2", "RadioThink (Ours)"),
]


def main() -> None:
    rows = []
    for tag, label in MODEL_ORDER:
        p = RES_DIR / f"B210_{tag}_summary.json"
        if not p.is_file():
            print(f"[MISSING] {p.name}")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        d["_tag"] = tag
        d["_label"] = label
        rows.append(d)

    print(f"\nLoaded {len(rows)} B210 zero-shot model summaries:")
    hdr = f"{'Model':24s} | {'Fam>=4dB':18s} | {'UnseenFam':16s} | {'PA85 Sel':8s} | {'SelHier':16s} | {'U_Bayes':15s} | {'ECE':6s} | {'Rs R2(MAE)':15s} | {'SNR R2(dB)':14s} | {'fc MAE(kHz)':12s} | {'rho_DDC':15s} | {'H4 F1':15s} | {'WiFi Coll AUC':15s}"
    print(hdr)
    print("-" * len(hdr))
    for d in rows:
        fam = f"{d.get('H1_linear_snr4_family_acc_pct','NA')} {d.get('H1_linear_snr4_family_ci95','')}" if "H1_linear_snr4_family_acc_pct" in d else "N/A"
        uns = f"{d.get('H1_unseen_order_family_acc_pct','NA')} {d.get('H1_unseen_order_family_ci95','')}" if "H1_unseen_order_family_acc_pct" in d else "N/A"
        pa = f"{d.get('H1_pa_comp85_selective_acc_pct','NA')}" if "H1_pa_comp85_selective_acc_pct" in d else "N/A"
        sel = f"{d.get('H3_selective_hier_acc_pct','NA')} (+{d.get('H3_selective_gain_pp',0)})" if "H3_selective_hier_acc_pct" in d else "N/A"
        ub = f"{d.get('H3_bayes_utility','NA')} ({d.get('H3_forced_bayes_utility','NA')})" if "H3_bayes_utility" in d else "N/A"
        ece = f"{d.get('H3_ece_all_pct')}" if d.get("H3_ece_all_pct") is not None else "N/A"
        rs = f"{d.get('H2A_symrate_R2'):.3f}({d.get('H2A_symrate_MAE'):.3f})"
        sn = f"{d.get('H2A_inband_snr_R2'):.3f}({d.get('H2A_inband_snr_MAE_db'):.2f})"
        fc = f"{d.get('H2B_fc_MAE_kHz'):.2f}"
        rho = f"{d.get('H2B_corr_after'):.4f}"
        f1 = f"{d.get('H4_5way_macro_f1_pct'):.2f}"
        auc = f"{d.get('H4_collision_auroc'):.4f} ({d.get('H4_wild_wifi_collision_recall_pct'):.0f}%)"
        print(f"{d['_label']:24s} | {fam:18s} | {uns:16s} | {pa:8s} | {sel:16s} | {ub:15s} | {ece:6s} | {rs:15s} | {sn:14s} | {fc:12s} | {rho:15s} | {f1:15s} | {auc:15s}")


if __name__ == "__main__":
    main()
