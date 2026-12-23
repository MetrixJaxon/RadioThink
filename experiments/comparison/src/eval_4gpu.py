"""4-GPU evaluation of frozen RadioThink v4.1 checkpoints on calibrated T3/T4 panels."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Run eval_4gpu.py without -O or PYTHONOPTIMIZE")

DEFAULT_BASE = Path("./workspace_data/RadioThink_Full_v1")
SCALE = np.array([0.050468795001506805, 4.81350040435791, 0.23325100541114807, 0.0005273700808174908], dtype=np.float64)
BUDGETS = [0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80, 0.90, 1.00]

PRED_SCHEMA = {
    3: lambda n: {"before": (n, 4), "after": (n, 4), "values": (n, 3), "best_act": (n,), "dev_th": ()},
    4: lambda n: {k: (n,) for k in ("initial_fc", "initial_bw", "fc", "bw", "value", "method", "initial_id")} | {"dev_th": ()},
}

WORKER_JOBS = {
    0: [(3, "t3_lora4103", None, "vsdr_lora4103", "virtual_sdr_t3_iq1.npy"),
        (3, "t3_lora4103", "t3_grpo4103", "vsdr_grpo4103", "virtual_sdr_t3_iq1.npy"),
        (3, "t3_smallrf", None, "vsdr_smallrf", "virtual_sdr_t3_iq1.npy")],
    1: [(3, "t3_lora4407", None, "vsdr_lora4407", "virtual_sdr_t3_iq1.npy"),
        (3, "t3_lora4407", "t3_grpo4407", "vsdr_grpo4407", "virtual_sdr_t3_iq1.npy"),
        (3, "t3_small", None, "vsdr_small", "virtual_sdr_t3_iq1.npy")],
    2: [(4, "t4_lora4231", None, "archsc_lora4231", "archival_sc_t4_iq.npy"),
        (4, "t4_lora4231", "t4_grpo4231", "archsc_grpo4231", "archival_sc_t4_iq.npy"),
        (4, "t4_smallrf", None, "archsc_smallrf", "archival_sc_t4_iq.npy"),
        (4, "t4_lora4231", None, "vsdr_lora4231", "virtual_sdr_t4_iq.npy"),
        (4, "t4_lora4231", "t4_grpo4231", "vsdr_grpo4231", "virtual_sdr_t4_iq.npy"),
        (4, "t4_smallrf", None, "vsdr_smallrf", "virtual_sdr_t4_iq.npy")],
    3: [(4, "t4_lora4537", None, "archsc_lora4537", "archival_sc_t4_iq.npy"),
        (4, "t4_lora4537", "t4_grpo4537", "archsc_grpo4537", "archival_sc_t4_iq.npy"),
        (4, "t4_small", None, "archsc_small", "archival_sc_t4_iq.npy"),
        (4, "t4_lora4537", None, "vsdr_lora4537", "virtual_sdr_t4_iq.npy"),
        (4, "t4_lora4537", "t4_grpo4537", "vsdr_grpo4537", "virtual_sdr_t4_iq.npy"),
        (4, "t4_small", None, "vsdr_small", "virtual_sdr_t4_iq.npy")],
}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4194304), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(f"{a.dtype.str}:{a.shape}:".encode("utf-8"))
    h.update(a.tobytes())
    return h.hexdigest()


def build_eval_provenance(task: int, run_name: str, pol_name, tag: str, iq_path: Path, iq_arr: np.ndarray, is_stream: bool, rt41: Path) -> dict:
    rt_dir = Path(os.environ.get("RUNTIME", str(rt41 / "runtime")))
    opt_sha = lambda p: file_sha256(p) if p.is_file() else ""
    return {
        "task": int(task),
        "tag": str(tag),
        "run_name": str(run_name),
        "policy_name": str(pol_name or ""),
        "is_stream": bool(is_stream),
        "iq_file_sha256": file_sha256(iq_path),
        "iq_array_sha256": array_sha256(iq_arr),
        "iq_shape": list(iq_arr.shape),
        "iq_dtype": str(iq_arr.dtype),
        "run_checkpoint_sha256": file_sha256(rt41 / "weights" / run_name / "best.pt"),
        "policy_checkpoint_sha256": opt_sha(rt41 / "weights" / pol_name / "best.pt") if pol_name else "",
        "encoder_sha256": opt_sha(rt_dir / "encoder.pt"),
        "grpo_shared_sha256": opt_sha(rt_dir / "grpo.pt"),
        "net41_code_sha256": opt_sha(rt41 / "src" / "net41.py"),
    }


def valid_npz_schema(out_f: Path, task: int, n_rows: int) -> tuple[bool, dict]:
    expected = PRED_SCHEMA[task](n_rows)
    with np.load(out_f, allow_pickle=False) as z:
        if set(z.files) != set(expected):
            return False, {}
        shapes = {k: tuple(z[k].shape) for k in expected}
        dtypes = {k: str(z[k].dtype) for k in expected}
        ok = (shapes == expected) and all(np.isfinite(z[k]).all() for k in expected)
        return ok, dtypes


def can_reuse_prediction(out_f: Path, expected_prov: dict, expected_n: int, resume: bool) -> bool:
    prov_f = out_f.with_suffix(".provenance.json")
    if not (resume and out_f.is_file() and prov_f.is_file()):
        return False
    try:
        saved = json.loads(prov_f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(saved, dict):
        return False
    out_sha = saved.get("output_sha256", "")
    saved_dtypes = saved.get("output_dtypes", {})
    core_saved = {k: v for k, v in saved.items() if k not in ("output_sha256", "output_dtypes")}
    if core_saved != expected_prov or not out_sha or file_sha256(out_f) != out_sha:
        return False
    ok_schema, actual_dtypes = valid_npz_schema(out_f, int(expected_prov["task"]), expected_n)
    return ok_schema and actual_dtypes == saved_dtypes


def add_model_paths(rt41: Path, rt4: Path) -> None:
    # defs41 reads RT4 at import time. Match the root inference entry point.
    os.environ["RT4"] = str(rt4.resolve())
    os.environ["RT41"] = str(rt41.resolve())
    os.environ.setdefault("RUNTIME", str((rt41 / "runtime").resolve()))
    sys.path[:0] = [str(rt41 / "src"), str(rt4 / "src"), str(rt4 / "legacy")]


def run_job(task: int, run_name: str, pol_name, tag: str, iq_path: Path, pred_dir: Path, rt41: Path, resume: bool) -> None:
    from live41 import Live

    out_f = pred_dir / f"t{task}_{tag}.npz"
    iq = np.load(iq_path, allow_pickle=False)
    assert iq.ndim == 3 and iq.shape[1:] == (2, 1024) and iq.dtype.kind == "f", (iq_path, iq.shape, iq.dtype)
    prov = build_eval_provenance(task, run_name, pol_name, tag, iq_path, iq, False, rt41)
    if can_reuse_prediction(out_f, prov, len(iq), resume):
        print(f"Reused {out_f.name} ({prov['iq_array_sha256'][:12]})", flush=True)
        return

    m = Live(task, run_name, pol_name, "cuda:0")
    dev_th = float(m.th["threshold"])
    fn = m.estimate if task == 3 else m.recovery
    batches = [fn(iq[i : i + 64], price=-1e4) for i in range(0, len(iq), 64)]
    if task == 3:
        merged = {k: np.concatenate([b[k] for b in batches]) for k in ("before", "pred", "values", "action")}
        payload = dict(before=merged["before"], after=merged["pred"], values=merged["values"], best_act=merged["action"], dev_th=dev_th)
    else:
        keys = ("initial_fc", "initial_bw", "fc", "bw", "value", "method", "initial_id")
        payload = {k: np.concatenate([b[k] for b in batches]) for k in keys} | {"dev_th": dev_th}

    np.savez_compressed(out_f, **payload)
    ok_schema, dtypes = valid_npz_schema(out_f, task, len(iq))
    assert ok_schema, out_f
    full_prov = dict(prov, output_sha256=file_sha256(out_f), output_dtypes=dtypes)
    out_f.with_suffix(".provenance.json").write_text(json.dumps(full_prov, indent=2), encoding="utf-8")
    print(f"Saved {out_f.name} (sha256={full_prov['output_sha256'][:12]})", flush=True)


def run_worker(gpu_id: int, rt41: Path, rt4: Path, in_dir: Path, out_dir: Path, resume: bool) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    add_model_paths(rt41, rt4)
    from live41 import sha

    for t, req in ((3, ("t3_lora4103", "t3_grpo4103", "t3_lora4407", "t3_grpo4407", "t3_smallrf", "t3_small")),
                   (4, ("t4_lora4231", "t4_grpo4231", "t4_lora4537", "t4_grpo4537", "t4_smallrf", "t4_small"))):
        lock = json.loads((rt41 / f"config/sealed{t}.json").read_text(encoding="utf-8"))
        for name in req:
            assert sha(rt41 / "weights" / name / "best.pt") == lock["models"][name]["hash"], name

    pred_dir = out_dir / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for task, run_name, pol_name, tag, iq_name in WORKER_JOBS[gpu_id]:
        run_job(task, run_name, pol_name, tag, in_dir / iq_name, pred_dir, rt41, resume)


def cluster_ci(diff_vec: np.ndarray, groups: np.ndarray, seed: int = 20261223) -> list[float]:
    ug, inv = np.unique(groups, return_inverse=True)
    sr, nr = np.bincount(inv, weights=diff_vec), np.bincount(inv)
    draws = np.random.default_rng(seed).integers(len(ug), size=(10000, len(ug)))
    q = np.quantile(sr[draws].sum(1) / nr[draws].sum(1), [0.025, 0.975])
    return [float(q[0]), float(q[1])]


def verify_saved_pred(pred_f: Path, iq_f: Path, task: int, n_rows: int) -> None:
    prov = json.loads(pred_f.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    expected = {(t, run, policy or "", tag) for jobs in WORKER_JOBS.values()
                for t, run, policy, tag, _ in jobs if t == task and f"t{t}_{tag}.npz" == pred_f.name}
    actual = tuple(prov.get(k) for k in ("task", "run_name", "policy_name", "tag"))
    if actual not in expected:
        raise ValueError(f"Task, run, policy or tag mismatch on {pred_f.name}")
    assert prov["iq_file_sha256"] == file_sha256(iq_f), f"Input digest mismatch on {pred_f.name}"
    assert prov["output_sha256"] == file_sha256(pred_f), f"Output digest mismatch on {pred_f.name}"
    ok, dtypes = valid_npz_schema(pred_f, task, n_rows)
    assert ok and dtypes == prov.get("output_dtypes"), f"Schema mismatch on {pred_f.name}"


def summarize_all(rt41: Path, rt4: Path, in_dir: Path, out_dir: Path) -> None:
    add_model_paths(rt41, rt4)
    import t4phy41 as tp
    from serve import normalize
    from frequency import recover, rho

    pred_dir = out_dir / "preds"
    master = {"budgets": BUDGETS, "T3": {}, "T4": {}}

    def loss3(y, p):
        m = np.ones((len(y), 4), dtype=np.float64)
        m[:, 2] = y[:, 4]
        m /= m.sum(1, keepdims=True)
        return (np.abs(y[:, :4] - p) * m / SCALE).sum(1)

    t3_iq_f = in_dir / "virtual_sdr_t3_iq1.npy"
    t3_tg_f = in_dir / "virtual_sdr_t3_targets.npz"
    t3_tg = np.load(t3_tg_f, allow_pickle=False)
    y3, g3 = t3_tg["y"].astype(np.float64), t3_tg["group"]

    def score_t3(tags):
        cm, cr, cc, ops, rates, ex_l, rn_l, ca_l, p0_l = ([] for _ in range(9))
        for tg in tags:
            pf = pred_dir / f"t3_{tg}.npz"
            verify_saved_pred(pf, t3_iq_f, 3, len(y3))
            z = np.load(pf, allow_pickle=False)
            e0, e1, util, th = loss3(y3, z["before"]), loss3(y3, z["after"]), z["values"][:, :2].max(1), float(z["dev_th"])
            n = len(e0)
            ord_u = np.lexsort((np.arange(n), -util))
            ord_c = np.lexsort((np.arange(n), z["before"][:, 1]))
            m_row, r_row, c_row = [], [], []
            for q in BUDGETS:
                k = int(round(q * n))
                vm, vc = e0.copy(), e0.copy()
                vm[ord_u[:k]] = e1[ord_u[:k]]
                vc[ord_c[:k]] = e1[ord_c[:k]]
                m_row.append(float(vm.mean()))
                r_row.append(float((1.0 - q) * e0.mean() + q * e1.mean()))
                c_row.append(float(vc.mean()))
                if q == 0.50:
                    ex_l.append(vm); rn_l.append(0.5 * (e0 + e1)); ca_l.append(vc); p0_l.append(e0)
            cm.append(m_row); cr.append(r_row); cc.append(c_row)
            call = util > th
            ops.append(float(np.where(call, e1, e0).mean()))
            rates.append(float(call.mean()))
        ex, rn, ca, p0 = (np.mean(v, axis=0) for v in (ex_l, rn_l, ca_l, p0_l))
        return {
            "curve": np.mean(cm, axis=0).tolist(), "random_curve": np.mean(cr, axis=0).tolist(), "cascade_curve": np.mean(cc, axis=0).tolist(),
            "first_pass_0": float(p0.mean()), "random_50": float(rn.mean()), "cascade_50": float(ca.mean()), "exact_50": float(ex.mean()),
            "operating": float(np.mean(ops)), "operating_call_rate": float(np.mean(rates)), "full_100": float(np.mean(cm, axis=0)[-1]),
            "ci_vs_random50": cluster_ci(rn - ex, g3), "ci_vs_cascade50": cluster_ci(ca - ex, g3), "ci_vs_first0": cluster_ci(p0 - ex, g3),
        }

    master["T3"]["virtual_sdr"] = {
        "n": int(len(y3)), "groups": int(len(np.unique(g3))),
        "iq_sha256": file_sha256(t3_iq_f), "targets_sha256": file_sha256(t3_tg_f),
        "grpo": score_t3(["vsdr_grpo4103", "vsdr_grpo4407"]), "sft": score_t3(["vsdr_lora4103", "vsdr_lora4407"]),
        "smallrf": score_t3(["vsdr_smallrf"]), "small": score_t3(["vsdr_small"]),
    }

    for suite, iq_name, tg_name, pref in [
        ("archival_sc", "archival_sc_t4_iq.npy", "archival_sc_t4_targets.npz", "archsc"),
        ("virtual_sdr", "virtual_sdr_t4_iq.npy", "virtual_sdr_t4_targets.npz", "vsdr"),
    ]:
        iq_f, tg_f = in_dir / iq_name, in_dir / tg_name
        iq4, tg4 = np.load(iq_f, allow_pickle=False), np.load(tg_f, allow_pickle=False)
        ref4, fc_t, bw_t, fs_t, g4 = tg4["ref"], tg4["fc"], tg4["bw"], tg4["fs"], tg4["group"]
        _, c7 = tp.initial(normalize(iq4))
        spread7 = c7.max(1) - c7.min(1)

        def score_t4(tags):
            cm, cr, cc, ops, rates, fck, c64, ex_l, rn_l, ca_l, p0_l = ([] for _ in range(11))
            for tg in tags:
                pf = pred_dir / f"t4_{tg}.npz"
                verify_saved_pred(pf, iq_f, 4, len(iq4))
                z = np.load(pf, allow_pickle=False)
                rec0, rec1 = recover(iq4, z["initial_fc"], z["initial_bw"]), recover(iq4, z["fc"], z["bw"])
                r0, r1 = rho(ref4, rec0, 1024).astype(np.float64), rho(ref4, rec1, 1024).astype(np.float64)
                r0_64, r1_64 = rho(ref4, rec0, 64).astype(np.float64), rho(ref4, rec1, 64).astype(np.float64)
                util, th, n = z["value"].astype(np.float64), float(z["dev_th"]), len(r0)
                ord_u = np.lexsort((np.arange(n), -util))
                ord_c = np.lexsort((np.arange(n), -spread7))
                m_row, r_row, c_row = [], [], []
                for q in BUDGETS:
                    k = int(round(q * n))
                    vm, vc = r0.copy(), r0.copy()
                    vm[ord_u[:k]] = r1[ord_u[:k]]
                    vc[ord_c[:k]] = r1[ord_c[:k]]
                    m_row.append(float(vm.mean()))
                    r_row.append(float((1.0 - q) * r0.mean() + q * r1.mean()))
                    c_row.append(float(vc.mean()))
                    if q == 0.50:
                        ex_l.append(vm); rn_l.append(0.5 * (r0 + r1)); ca_l.append(vc); p0_l.append(r0)
                        fc_s = z["initial_fc"].copy(); fc_s[ord_u[:k]] = z["fc"][ord_u[:k]]
                        c6_s = r0_64.copy(); c6_s[ord_u[:k]] = r1_64[ord_u[:k]]
                        fck.append(float((np.abs(fc_s - fc_t) * fs_t / 1e3).mean()))
                        c64.append(float(c6_s.mean()))
                cm.append(m_row); cr.append(r_row); cc.append(c_row)
                call = util > th
                ops.append(float(np.where(call, r1, r0).mean()))
                rates.append(float(call.mean()))
            ex, rn, ca, p0 = (np.mean(v, axis=0) for v in (ex_l, rn_l, ca_l, p0_l))
            return {
                "curve": np.mean(cm, axis=0).tolist(), "random_curve": np.mean(cr, axis=0).tolist(), "cascade_curve": np.mean(cc, axis=0).tolist(),
                "first_pass_0": float(p0.mean()), "random_50": float(rn.mean()), "cascade_50": float(ca.mean()), "exact_50": float(ex.mean()),
                "exact_50_corr64": float(np.mean(c64)), "exact_50_fc_khz": float(np.mean(fck)),
                "operating": float(np.mean(ops)), "operating_call_rate": float(np.mean(rates)), "full_100": float(np.mean(cm, axis=0)[-1]),
                "ci_vs_random50": cluster_ci(ex - rn, g4), "ci_vs_cascade50": cluster_ci(ex - ca, g4), "ci_vs_first0": cluster_ci(ex - p0, g4),
            }

        master["T4"][suite] = {
            "n": int(len(iq4)), "groups": int(len(np.unique(g4))),
            "iq_sha256": file_sha256(iq_f), "targets_sha256": file_sha256(tg_f),
            "oracle_true_filter": float(rho(ref4, recover(iq4, fc_t, bw_t), 1024).mean()),
            "grpo": score_t4([f"{pref}_grpo4231", f"{pref}_grpo4537"]), "sft": score_t4([f"{pref}_lora4231", f"{pref}_lora4537"]),
            "smallrf": score_t4([f"{pref}_smallrf"]), "small": score_t4([f"{pref}_small"]),
        }

    (out_dir / "calibrated_master_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["all", "worker", "summarize"], default="all")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--rt41-dir", type=Path, default=DEFAULT_BASE / "radiothink_v41_20261217T0746Z")
    ap.add_argument("--rt4-dir", type=Path, default=DEFAULT_BASE / "radiothink_v4_20261217T0458Z")
    ap.add_argument("--input-dir", type=Path, default=DEFAULT_BASE / "calibrated_eval_20261223")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    out_dir = args.output_dir or args.input_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "worker":
        run_worker(args.gpu_id, args.rt41_dir, args.rt4_dir, args.input_dir, out_dir, args.resume)
    elif args.mode == "summarize":
        summarize_all(args.rt41_dir, args.rt4_dir, args.input_dir, out_dir)
    else:
        t0 = time.time()
        extra = ["--resume"] if args.resume else []
        procs = [
            subprocess.Popen([
                sys.executable, __file__, "--mode", "worker", "--gpu-id", str(g),
                "--rt41-dir", str(args.rt41_dir), "--rt4-dir", str(args.rt4_dir),
                "--input-dir", str(args.input_dir), "--output-dir", str(out_dir), *extra,
            ])
            for g in range(4)
        ]
        codes = [p.wait() for p in procs]
        assert all(c == 0 for c in codes), f"Worker failures: {codes}"
        print(f"Finished 4-GPU inference in {time.time()-t0:.1f}s", flush=True)
        summarize_all(args.rt41_dir, args.rt4_dir, args.input_dir, out_dir)


if __name__ == "__main__":
    main()
