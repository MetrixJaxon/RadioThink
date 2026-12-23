"""Detached 5-Node 20xV100 Autonomous Pipeline Daemon for RadioThink v3 (metadata-invariant retraining).

Ranks: 0 node06 | 1 node02 | 2 node08 | 3 node10 | 4 node04   (node01 excluded: NVIDIA driver 418 / CUDA 10.1 too old)
Phases:
  W  : wait for D0 diagnostics (node06 GPUs) to finish
  F0 : v3 data build (node06 CPU) || runtime bundle staging to /dev/shm on node10/node01/node04
  F1 : 24-GPU metadata-invariant SFT (RadioBridge v3)
  F2 : 24-GPU Bayes-risk GRPO (RadioThink v3)
  F3 : node06 archival 5-task eval (SFT v3, GRPO v3) || node02 B210 zero-shot eval || node08 ablations & statistics
"""
import argparse
import datetime
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

CLUSTER_NODES = ("node06", "node02", "node08", "node10", "node04")
NODE_IP_MAP = {"node06": "127.0.0.1", "node02": "127.0.0.1", "node08": "127.0.0.1",
               "node10": "127.0.0.1", "node01": "127.0.0.1", "node04": "127.0.0.1"}
SHM_NODES = ("node10", "node04")
SHARED_PY311_BIN = "python3"
CUDA11_LIBS = "./env/cuda_libs"
NODE06_BUNDLE_SRC = "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs"
SHM_ROOT = Path("/dev/shm/radiothink_rt_v3")
B210_DIR = "./workspace_data/RadioThink_Full_v1/usrp_b210_ota_20261215"

RUNTIME = {
    "node06": ("./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/env", "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
               "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/env/py311/bin/python"),
    "node02": ("./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/env", "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/base",
               "./workspace_home/MERLIN_AMC_v1/20261202_1655/inputs/env/py311/bin/python"),
    "node08": ("./workspace_home/RadioThink_LM_Stage0A/runtime", "./workspace_home/MERLIN_AMC_v1_fast12/20261202_1724/inputs/base",
               "./workspace_home/RadioThink_LM_Stage0A/runtime/py311/bin/python"),
}
for _n in SHM_NODES:
    RUNTIME[_n] = (str(SHM_ROOT / "env"), str(SHM_ROOT / "base"), SHARED_PY311_BIN)


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def atomic_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def free_port(lo, hi):
    for c in range(lo, hi):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", c))
            s.close()
            return c
        except OSError:
            s.close()
    raise RuntimeError("no free port")


def py_env(host, run_dir):
    rt, base, py = RUNTIME[host]
    root = str(Path(py).parent.parent)
    env = dict(os.environ)
    env.update({
        "PATH": f"{root}/bin:" + env.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{CUDA11_LIBS}:{root}/lib:/usr/local/cuda/lib64",
        "PYTHONPATH": f"{run_dir}/src:{base}/libs:{rt}/packages",
        "NCCL_SOCKET_IFNAME": "=enp97s0f0", "GLOO_SOCKET_IFNAME": "enp97s0f0", "NCCL_IB_DISABLE": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "PYTHONUNBUFFERED": "1", "RT_RUN_DIR": str(run_dir),
    })
    return py, env


def run_checked(cmd, env, log_path, label):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[{now()}] START {label}: {' '.join(cmd)}", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{now()}] {label} ===\nCMD: {' '.join(cmd)}\n")
        lf.flush()
        rc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT).wait()
    if rc != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:])
        raise RuntimeError(f"{label} failed rc={rc} after {time.time()-t0:.0f}s\n{tail}")
    print(f"[{now()}] DONE {label} in {time.time()-t0:.0f}s", flush=True)


def wait_files(paths, coord, timeout=60000.0, poll=3.0):
    t0 = time.time()
    while True:
        fails = sorted(coord.glob("FAIL_node*.json"))
        if fails:
            raise RuntimeError(f"peer failure: {fails[0].read_text(errors='replace')[:3000]}")
        if all(Path(p).is_file() for p in paths):
            return
        if time.time() - t0 > timeout:
            raise TimeoutError(f"timeout waiting {[str(p) for p in paths if not Path(p).is_file()]}")
        time.sleep(poll)


def shm_valid():
    return ((SHM_ROOT / "ready.flag").is_file() and (SHM_ROOT / "base/weights/merlin/pytorch_model.bin").is_file()
            and (SHM_ROOT / "base/weights/Qwen3-4B-Instruct-2507/config.json").is_file()
            and (SHM_ROOT / "env/packages/torch/__init__.py").is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--node-rank", type=int, required=True)
    ap.add_argument("--f1-epochs", type=int, default=1)
    ap.add_argument("--f2-steps", type=int, default=360)
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    rank = a.node_rank
    host = socket.gethostname().split(".")[0]
    assert host == CLUSTER_NODES[rank], f"host {host} != {CLUSTER_NODES[rank]}"
    coord, logs, scratch = run_dir / "coord", run_dir / "logs", run_dir / "scratch"
    for d in (coord, logs, scratch):
        d.mkdir(parents=True, exist_ok=True)
    py, env = py_env(host, run_dir)
    src = run_dir / "src"
    nn_ = len(CLUSTER_NODES)

    def status(phase, **kw):
        atomic_json(coord / f"live_status_node{rank}.json", {"node_rank": rank, "host": host, "phase": phase, "pid": os.getpid(),
                                                             "updated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), **kw})

    try:
        bundle = scratch / "rt_bundle.tar"
        bundle_ready = coord / "rt_bundle_ready.json"
        f0_ready = coord / "f0_ready.json"
        # ---------------- F0 + runtime staging ----------------
        if host in SHM_NODES:
            cached = shm_valid()
            atomic_json(coord / f"shm_check_{host}.json", {"cached": cached})
            if not cached:
                status("STAGING_SHM_RUNTIME")
                wait_files([bundle_ready], coord)
                shutil.rmtree(SHM_ROOT, ignore_errors=True)
                SHM_ROOT.mkdir(parents=True, exist_ok=True)
                run_checked(["tar", "-xf", str(bundle), "-C", str(SHM_ROOT)], dict(os.environ), logs / f"shm_unpack_{host}.log", f"SHM_Unpack_{host}")
                (SHM_ROOT / "ready.flag").write_text("READY\n")
                assert shm_valid()
            atomic_json(coord / f"shm_ready_{host}.json", {"ready": True})
            status("WAITING_F0")
        elif rank == 0:
            status("F0_DATA_AND_BUNDLE")
            wait_files([coord / f"shm_check_{h}.json" for h in SHM_NODES], coord, timeout=900)
            need_bundle = any(not json.loads((coord / f"shm_check_{h}.json").read_text())["cached"] for h in SHM_NODES)
            tar_p = None
            if need_bundle:
                tmp = scratch / "rt_bundle.tar.tmp"
                tar_lf = (logs / "pack_rt_bundle.log").open("a")
                tar_p = subprocess.Popen(["tar", "-chf", str(tmp), "-C", NODE06_BUNDLE_SRC, "env/packages", "base/libs",
                                          "base/weights/Qwen3-4B-Instruct-2507", "base/weights/merlin"], stdout=tar_lf, stderr=subprocess.STDOUT)
            run_checked([py, str(src / "f0_prepare_fovea_v3_data.py"), "--run-dir", str(run_dir)], dict(env, CUDA_VISIBLE_DEVICES=""),
                        logs / "f0_prepare_data.log", "F0_v3_Data")
            run_checked([py, str(src / "f0b_pretokenize_v3.py"), "--run-dir", str(run_dir), "--procs", "24"], dict(env, CUDA_VISIBLE_DEVICES=""),
                        logs / "f0b_pretokenize.log", "F0b_v3_Pretokenize")
            if tar_p is not None:
                rc = tar_p.wait()
                if rc != 0:
                    raise RuntimeError(f"bundle pack failed rc={rc}")
                os.replace(scratch / "rt_bundle.tar.tmp", bundle)
                atomic_json(bundle_ready, {"bundle": str(bundle)})
            status("WAITING_D0_AND_SHM")
            wait_files([run_dir / "d0_diag/D0_DONE"], coord, timeout=10800)
            wait_files([coord / f"shm_ready_{h}.json" for h in SHM_NODES], coord)
            atomic_json(f0_ready, {"master_addr": NODE_IP_MAP["node06"], "port_f1": free_port(29517, 29699)})
        else:
            status("WAITING_F0")
        wait_files([f0_ready], coord)
        plan = json.loads(f0_ready.read_text())

        # ---------------- F1 SFT ----------------
        status("F1_24GPU_METADATA_INVARIANT_SFT", master_port=plan["port_f1"])
        run_checked([py, "-m", "torch.distributed.run", f"--nnodes={nn_}", "--nproc_per_node=4", f"--node_rank={rank}",
                     f"--master_addr={plan['master_addr']}", f"--master_port={plan['port_f1']}",
                     str(src / "f1_train_neural_fovea_v2_sft_20gpu.py"), "--run-dir", str(run_dir), "--epochs", str(a.f1_epochs)],
                    env, logs / f"f1_ddp_node{rank}.log", f"F1_SFT_node{rank}")
        atomic_json(coord / f"f1_done_node{rank}.json", {"host": host})
        wait_files([coord / f"f1_done_node{r}.json" for r in range(nn_)], coord)
        f2_plan = coord / "f2_plan.json"
        if rank == 0:
            atomic_json(f2_plan, {"master_addr": NODE_IP_MAP["node06"], "port_f2": free_port(29701, 29899)})
        wait_files([f2_plan], coord)
        p2 = json.loads(f2_plan.read_text())

        # ---------------- F2 GRPO ----------------
        status("F2_24GPU_BAYES_GRPO", master_port=p2["port_f2"])
        run_checked([py, "-m", "torch.distributed.run", f"--nnodes={nn_}", "--nproc_per_node=4", f"--node_rank={rank}",
                     f"--master_addr={p2['master_addr']}", f"--master_port={p2['port_f2']}",
                     str(src / "f2_train_bayes_risk_grpo_v2_20gpu.py"), "--run-dir", str(run_dir), "--total-steps", str(a.f2_steps)],
                    env, logs / f"f2_ddp_node{rank}.log", f"F2_GRPO_node{rank}")
        atomic_json(coord / f"f2_done_node{rank}.json", {"host": host})
        wait_files([coord / f"f2_done_node{r}.json" for r in range(nn_)], coord)

        # ---------------- F3 evaluation ----------------
        if rank == 0:
            for tag in ("Fovea_GRPO_v3", "Fovea_SFT_v3"):
                status(f"F3_EVAL_{tag}")
                run_checked([py, str(src / "f3_eval_complete_paper_suite.py"), "--run-dir", str(run_dir), "--mode", "eval_fovea_5tasks", "--tag", tag],
                            env, logs / f"f3_eval_{tag}.log", f"F3_Eval_{tag}")
            atomic_json(coord / "f3_archival_done.json", {"ok": True})
        elif rank == 1:
            status("F3_B210_ZERO_SHOT_EVAL")
            out = run_dir / "b210_results"
            run_checked([py, str(src / "eval_b210_zero_shot_server.py"), "--b210-dir", B210_DIR, "--out-dir", str(out), "--group", "radiothink_v3"],
                        dict(env, CUDA_VISIBLE_DEVICES="0"), logs / "f3_b210_eval.log", "F3_B210_Eval")
            atomic_json(coord / "f3_b210_done.json", {"ok": True})
        elif rank == 2:
            status("F3_ABLATIONS_AND_STATS")
            out = run_dir / "ablations"
            out.mkdir(parents=True, exist_ok=True)
            try:
                run_checked([py, str(src / "run_archival_ablations_and_stats.py")], dict(env, CUDA_VISIBLE_DEVICES="0", RT_OUT_DIR=str(out)),
                            logs / "f3_ablations.log", "F3_Ablations")
                atomic_json(coord / "f3_ablations_done.json", {"ok": True})
            except Exception as exc:  # ablations are auxiliary; never block the main pipeline
                atomic_json(coord / "f3_ablations_failed.json", {"error": str(exc)[:4000]})
        if rank in (0, 1, 2):
            status(f"COMPLETE_NODE{rank}")
        else:
            if host in SHM_NODES:
                shutil.rmtree(SHM_ROOT, ignore_errors=True)
            status(f"COMPLETE_NODE{rank}_RELEASED")
        if rank == 0:
            wait_files([coord / "f3_archival_done.json", coord / "f3_b210_done.json"], coord, timeout=30000)
            atomic_json(run_dir / "PIPELINE_V3_COMPLETE.json", {"completed": now()})
            status("ALL_COMPLETE")
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[FATAL node{rank} {host}] {exc}\n{tb}", file=sys.stderr, flush=True)
        atomic_json(coord / f"FAIL_node{rank}.json", {"host": host, "error": str(exc)[:6000], "traceback": tb[-6000:]})
        status("FAILED", error=str(exc)[:2000])
        sys.exit(1)


if __name__ == "__main__":
    main()
