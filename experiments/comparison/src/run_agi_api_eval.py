"""[HISTORICAL ARCHIVE — Legacy 900-Item Coarse-Anchor Text Protocol]
Note: This script is retained strictly as an archival record of the earlier 900-item
coarse-anchor sensitivity protocol (`results/S4_粗锚点敏感性对照.csv` / `results/comparison/`).
It is NOT the entrypoint for the primary Symmetric 7-Candidate LLM benchmark (Table 4 / `results/02_同题对照.csv`);
see `fair_7cand_protocol.py` and `recheck_results.py` for the primary symmetric benchmark.

Usage:
  python run_agi_api_eval.py --provider codex --model gpt-6.2-astra --panel-dir ./workspace_data/RadioThink_Full_v1/ext_baselines_20261214/results
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List

CODEX_EXE = r"codex"


def _atomic_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _call_codex_batch(items: List[Dict], reasoning_effort: str = "low") -> Dict[str, str]:
    payload = [{"qid": it["qid"], "query": it["prompt"]} for it in items]
    sys_prompt = (
        "You are an RF signal analyst. Answer EVERY item independently without calling tools or reading files.\n"
        "Return ONLY a valid JSON object mapping each qid to its compact JSON answer matching that item's [TASK] schema.\n"
        f"Items JSON:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as tf:
        out_p = Path(tf.name)
    try:
        cmd = [
            CODEX_EXE,
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "-c",
            f'model_reasoning_effort="{reasoning_effort}"',
            "-o",
            str(out_p),
            "-",
        ]
        res = subprocess.run(
            cmd,
            input=sys_prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=180,
            check=False,
        )
        raw = out_p.read_text(encoding="utf-8", errors="replace").strip() if out_p.is_file() else ""
        if not raw:
            raw = res.stdout.decode("utf-8", errors="replace").strip()
    finally:
        out_p.unlink(missing_ok=True)

    out_map: Dict[str, str] = {}
    i0, i1 = raw.find("{"), raw.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            obj = json.loads(raw[i0 : i1 + 1])
            if isinstance(obj, dict):
                for k, v in obj.items():
                    out_map[str(k)] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)
        except Exception:
            pass
    return out_map


def _call_openai_compat(url: str, key: str, model: str, prompt: str) -> str:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 128,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _call_gemini(key: str, model: str, prompt: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 128},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["candidates"][0]["content"]["parts"][0]["text"]


def score_predictions(records: List[Dict], preds: Dict[str, str], bridge_npz: Path, model_tag: str) -> Dict:
    import numpy as np
    from ext_common import (
        apply_group_derotation_filter,
        binary_roc_auc_and_eer,
        evaluate_task1_arrays,
        macro_f1_score,
        measure_quasi_demod_recovery,
        r2_and_mae,
        safe_acc,
    )
    from iq_text_protocol import (
        parse_t1_response,
        parse_t3a_response,
        parse_t3b_response,
        parse_t5_response,
    )

    t1_r = [r for r in records if r["task"] == "T1"]
    t3a_r = [r for r in records if r["task"] == "T3A"]
    t3b_r = [r for r in records if r["task"] == "T3B"]
    t5_r = [r for r in records if r["task"] == "T5"]

    # T1
    pr_sch = np.full(len(t1_r), -1, dtype=np.int64)
    pr_fam = np.full(len(t1_r), -1, dtype=np.int64)
    pr_ord = np.zeros(len(t1_r), dtype=np.int64)
    pr_def = np.zeros(len(t1_r), dtype=bool)
    json_ok1 = np.zeros(len(t1_r), dtype=bool)
    for i, r in enumerate(t1_r):
        sc, fm, od, df, ok = parse_t1_response(preds.get(r["qid"], ""))
        pr_sch[i], pr_fam[i], pr_ord[i], pr_def[i], json_ok1[i] = sc, fm, od, df, ok
    ev_sch = np.array([r["truth"]["scheme"] for r in t1_r], dtype=np.int64)
    ev_fam = np.array([r["truth"]["family"] for r in t1_r], dtype=np.int64)
    ev_ord = np.array([r["truth"]["order"] for r in t1_r], dtype=np.int64)
    ev_snr = np.array([r["truth"]["snr_db"] for r in t1_r], dtype=np.float64)
    ev_held = np.array([r["truth"]["held_out_order"] for r in t1_r], dtype=np.int64)
    t1_m, _ = evaluate_task1_arrays(pr_sch, pr_fam, pr_ord, pr_def, np.full(len(t1_r), -1, np.int64), ev_sch, ev_fam, ev_ord, ev_snr, ev_held)
    t1_m.pop("T1_mismatch_iq_family_acc_pct", None)

    # T3A
    p3a = np.array([parse_t3a_response(preds.get(r["qid"], "")) for r in t3a_r], dtype=np.float64)
    yt_sym = np.array([r["truth"]["sym_rate"] for r in t3a_r], dtype=np.float64)
    yt_snr = np.array([r["truth"]["snr_db"] for r in t3a_r], dtype=np.float64)
    yt_rol = np.array([r["truth"]["rolloff"] for r in t3a_r], dtype=np.float64)
    rv_c = np.array([r["truth"]["rolloff_valid"] == 1 for r in t3a_r], dtype=bool)
    yt_cfo = np.array([r["truth"]["cfo_fine"] for r in t3a_r], dtype=np.float64)
    sym_r2, sym_mae = r2_and_mae(yt_sym, p3a[:, 0])
    snr_r2, snr_mae = r2_and_mae(yt_snr, p3a[:, 1])
    rol_r2, rol_mae = r2_and_mae(yt_rol[rv_c], p3a[rv_c, 2]) if np.any(rv_c) else (0.0, 0.0)
    cfo_r2, cfo_mae = r2_and_mae(yt_cfo, p3a[:, 3])

    # T3B & T4
    t3b_sorted = sorted(t3b_r, key=lambda r: r["sub_pos"])
    p3b = np.array([parse_t3b_response(preds.get(r["qid"], "")) for r in t3b_sorted], dtype=np.float64)
    fc_hat, bw_hat = p3b[:, 0], p3b[:, 1]
    with np.load(bridge_npz, allow_pickle=False) as bz:
        cor_ev, ref_ev, fs_b, yt_fc, yt_bw = bz["cor_iq"], bz["ref_iq"], bz["fs_hz"], bz["fc_true"], bz["bw_true"]
    s_hat = apply_group_derotation_filter(cor_ev, fc_hat, bw_hat)
    br_fc_r2, br_fc_mae = r2_and_mae(yt_fc, fc_hat)
    br_bw_r2, br_bw_mae = r2_and_mae(yt_bw, bw_hat)
    fc_mae_khz = float(np.mean(np.abs(fc_hat - yt_fc) * fs_b) / 1e3)
    q_bef, evm_bef, snr_bef = measure_quasi_demod_recovery(cor_ev, ref_ev, block_len=64)
    q_aft, evm_aft, snr_aft = measure_quasi_demod_recovery(s_hat, ref_ev, block_len=64)

    # T5
    parsed5 = [parse_t5_response(preds.get(r["qid"], "")) for r in t5_r]
    pr5 = np.array([p[0] for p in parsed5], dtype=np.int64)
    json_ok5 = np.array([p[1] for p in parsed5], dtype=bool)
    y5 = np.array([r["truth"]["label"] for r in t5_r], dtype=np.int64)
    coll_sub = np.isin(y5, [0, 2, 3])
    coll_auc, coll_eer = binary_roc_auc_and_eer((y5[coll_sub] == 3).astype(np.int64), (pr5[coll_sub] == 3).astype(np.float64))

    return {
        "model": model_tag,
        "protocol_note": "N=900 stratified locked EM-Bench panel (N_T1=300, N_T3A=150, N_T3B=150, N_T5=300)",
        "answered_count": len(preds),
        "total_count": len(records),
        "T1_json_valid_pct": round(100.0 * float(np.mean(json_ok1)), 2),
        **t1_m,
        "T3_cspb_symrate_R2": round(sym_r2, 4),
        "T3_cspb_symrate_MAE": round(sym_mae, 5),
        "T3_cspb_cfo_R2": round(cfo_r2, 4),
        "T3_cspb_cfo_MAE": round(cfo_mae, 5),
        "T3_cspb_rolloff_R2": round(rol_r2, 4),
        "T3_cspb_rolloff_MAE": round(rol_mae, 4),
        "T3_cspb_snr_R2": round(snr_r2, 4),
        "T3_cspb_snr_MAE_db": round(snr_mae, 3),
        "T3_bridge_fc_R2": round(br_fc_r2, 4),
        "T3_bridge_fc_MAE_cps": round(br_fc_mae, 5),
        "T3_bridge_fc_MAE_kHz": round(fc_mae_khz, 2),
        "T3_bridge_bw_R2": round(br_bw_r2, 4),
        "T3_bridge_bw_MAE": round(br_bw_mae, 4),
        "T4_corr_before": round(q_bef, 4),
        "T4_corr_after_bridge": round(q_aft, 4),
        "T4_evm_before_pct": round(evm_bef, 2),
        "T4_evm_after_bridge_pct": round(evm_aft, 2),
        "T4_snr_gain_db": round(snr_aft - snr_bef, 2),
        "T5_json_valid_pct": round(100.0 * float(np.mean(json_ok5)), 2),
        "T5_adjudication_5way_acc_pct": safe_acc(pr5, y5),
        "T5_adjudication_5way_macro_f1_pct": round(100.0 * macro_f1_score(y5, pr5, 5), 2),
        "T5_real_collision_recall_pct": safe_acc(pr5, y5, y5 == 3),
        "T5_thermal_noise_empty_recall_pct": safe_acc(pr5, y5, y5 == 4),
        "T5_real_collision_auroc": round(coll_auc, 4),
        "T5_clock_identifiability_acc_pct": safe_acc(pr5, y5, np.isin(y5, [0, 2])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", required=True, choices=["codex", "deepseek", "gemini"])
    ap.add_argument("--panel-dir", required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--query-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    pdir = Path(args.panel_dir)
    panel_file = pdir / "agi_eval_panel.jsonl"
    records = [json.loads(ln) for ln in panel_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        records = records[: args.limit]

    eff_model = args.model or {"codex": "codex-default", "deepseek": "deepseek-chat", "gemini": "gemini-2.5-pro"}[args.provider]
    safe_model_slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in eff_model)
    panel_sha12 = hashlib.sha256(panel_file.read_bytes()).hexdigest()[:12]
    cache_p = pdir / f"agi_raw_legacy900_{args.provider}_{safe_model_slug}_{panel_sha12}.jsonl"

    def _prompt_sha(txt: str) -> str:
        return hashlib.sha256(txt.encode("utf-8")).hexdigest()

    preds: Dict[str, str] = {}
    prompt_hash_by_qid = {r["qid"]: _prompt_sha(r["prompt"]) for r in records}
    if cache_p.is_file():
        for ln in cache_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                qid = obj.get("qid", "")
                if qid in prompt_hash_by_qid and obj.get("prompt_sha256") == prompt_hash_by_qid[qid] and obj.get("model") == eff_model:
                    preds[qid] = obj["raw"]

    todo = [] if args.score_only else [r for r in records if r["qid"] not in preds]
    t0 = time.perf_counter()

    if args.provider == "codex" and todo:
        batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_call_codex_batch, b): b for b in batches}
            for fut in concurrent.futures.as_completed(futs):
                b = futs[fut]
                try:
                    ans_map = fut.result()
                except Exception as exc:
                    print(f"[codex batch error] {exc}", flush=True)
                    ans_map = {}
                if ans_map:
                    with cache_p.open("a", encoding="utf-8") as f:
                        for qid, raw_s in ans_map.items():
                            if qid in prompt_hash_by_qid:
                                preds[qid] = raw_s
                                f.write(json.dumps({"protocol": "legacy_900_coarse_anchor", "provider": args.provider, "model": eff_model, "qid": qid, "prompt_sha256": prompt_hash_by_qid[qid], "raw": raw_s}, ensure_ascii=False) + "\n")
                print(f"[codex] cached {len(preds)}/{len(records)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    elif args.provider == "deepseek" and todo:
        key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise RuntimeError("DEEPSEEK_API_KEY not set")
        model = args.model or "deepseek-chat"
        # Probe first item before launching fan-out
        _ = _call_openai_compat("https://api.deepseek.com/chat/completions", key, model, todo[0]["prompt"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_call_openai_compat, "https://api.deepseek.com/chat/completions", key, model, r["prompt"]): r for r in todo}
            with cache_p.open("a", encoding="utf-8") as f:
                for fut in concurrent.futures.as_completed(futs):
                    r = futs[fut]
                    raw_s = fut.result()
                    preds[r["qid"]] = raw_s
                    f.write(json.dumps({"protocol": "legacy_900_coarse_anchor", "provider": args.provider, "model": eff_model, "qid": r["qid"], "prompt_sha256": prompt_hash_by_qid[r["qid"]], "raw": raw_s}, ensure_ascii=False) + "\n")
    elif args.provider == "gemini" and todo:
        key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY not set")
        model = args.model or "gemini-2.5-pro"
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_call_gemini, key, model, r["prompt"]): r for r in todo}
            with cache_p.open("a", encoding="utf-8") as f:
                for fut in concurrent.futures.as_completed(futs):
                    r = futs[fut]
                    raw_s = fut.result()
                    preds[r["qid"]] = raw_s
                    f.write(json.dumps({"protocol": "legacy_900_coarse_anchor", "provider": args.provider, "model": eff_model, "qid": r["qid"], "prompt_sha256": prompt_hash_by_qid[r["qid"]], "raw": raw_s}, ensure_ascii=False) + "\n")

    if args.query_only:
        print(f"[query-only] Saved {len(preds)}/{len(records)} raw predictions -> {cache_p}", flush=True)
        return
    tag = "ChatGPT_Codex_GPT63Astra" if args.provider == "codex" else args.provider
    summary = score_predictions(records, preds, pdir / "agi_bridge_subset.npz", tag)
    _atomic_json(pdir / f"AGI_{args.provider}_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
