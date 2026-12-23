"""Detached 4-Node 16xV100-32GB Autonomous Pipeline Worker Daemon for RadioThink_Full_v1.

Runs one lightweight coordinator daemon per node:
  - node_rank 0: node06 (127.0.0.1) [DDP Master + Stage 2 Operator A + Stage 4 RF-LLM 4-GPU Eval]
  - node_rank 1: node02 (127.0.0.1) [16-GPU DDP Worker for Stage 1 & Stage 3]
  - node_rank 2: node08 (127.0.0.1) [16-GPU DDP Worker for Stage 1 & Stage 3]
  - node_rank 3: node09 (127.0.0.1) [16-GPU DDP Worker + Stage 4 Official RREB v1 4-GPU Eval & Report Builder]

Supports:
  --mode smoke : Fast 16-GPU end-to-end pre-flight verification across all 4 nodes & all 5 scripts (~3 min).
  --mode full  : Full-scale autonomous unattended training, evaluation, Chinese report & zip packaging, and /dev/shm cleanup.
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
from typing import Dict, List

from full_config import (
    CLUSTER_NODES,
    CUDA11_LIBS,
    NODE_IP_MAP,
    NODE_RUNTIME_MAP,
    atomic_json,
)


def pick_free_non_ephemeral_port(start_port: int = 29517, end_port: int = 29899) -> int:
    """Pick a free TCP port strictly below Linux ephemeral range (32768..60999) so kube-proxy/NFS never collides!"""
    for cand in range(start_port, end_port):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", cand))
            s.close()
            return int(cand)
        except OSError:
            s.close()
    raise RuntimeError(f"No free TCP port found in [{start_port}, {end_port})")


def build_sealgpu_env(host: str, run_dir: Path) -> tuple:
    py_bin = NODE_RUNTIME_MAP[host]["sealgpu_py"]
    py_root = str(Path(py_bin).parent.parent)
    env = dict(os.environ)
    shared_py_paths = ":".join([
        str(run_dir / "src"),
        "./workspace_data/RadioThink_Foundation_v1/pilot_20261207_1224",
        "./workspace_data/RadioThink_TrainingStorage_v2",
        "./workspace_data/RadioThink_Corpus_v2",
        "./workspace_data/RadioThink_TrainingStorage_v1",
        "./workspace_data/RadioThink_Corpus_v1",
        "./workspace_data/RadioThink_Corpus_v1/tools",
        "./workspace_data/RadioThink_Corpus_v1/environment",
    ])
    env.update({
        "PYTHONPATH": shared_py_paths,
        "LD_LIBRARY_PATH": (
            f"{py_root}/lib/python3.8/site-packages/nvidia/nvjitlink/lib:"
            f"{py_root}/lib:/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", "")
        ),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    })
    return py_bin, env


def build_py311_env(host: str, run_dir: Path) -> tuple:
    info = NODE_RUNTIME_MAP[host]
    rt = info["rt"]
    base = info["base"]
    py_bin = f"{rt}/py311/bin/python"
    env = dict(os.environ)
    env.update({
        "PATH": f"{rt}/py311/bin:" + env.get("PATH", ""),
        "LD_LIBRARY_PATH": f"{CUDA11_LIBS}:{rt}/py311/lib:/usr/local/cuda/lib64",
        "PYTHONPATH": f"{run_dir}/src:{base}/libs:{rt}/packages",
        "NCCL_SOCKET_IFNAME": "=enp97s0f0",
        "GLOO_SOCKET_IFNAME": "enp97s0f0",
        "NCCL_IB_DISABLE": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "PYTHONUNBUFFERED": "1",
    })
    return py_bin, env


def run_checked(cmd: List[str], env: Dict[str, str], log_path: Path, label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[{datetime.datetime.now().isoformat()}] START {label}: {' '.join(cmd)} -> {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{datetime.datetime.now().isoformat()}] {label} ===\nCMD: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        rc = proc.wait()
    dt = time.perf_counter() - t0
    if rc != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-45:])
        except Exception:
            pass
        raise RuntimeError(f"{label} failed with rc={rc} after {dt:.1f}s!\n--- LOG TAIL ({log_path}) ---\n{tail}")
    print(f"[{datetime.datetime.now().isoformat()}] DONE {label} in {dt:.1f}s (rc=0)", flush=True)


def wait_for_files(paths: List[Path], coord_dir: Path, pfx: str, timeout_sec: float = 28800.0) -> None:
    t0 = time.perf_counter()
    while True:
        fails = sorted(coord_dir.glob(f"{pfx}FAIL_node*.json"))
        if fails:
            err_txt = fails[0].read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Peer failure detected ({fails[0].name}): {err_txt}")
        if all(p.is_file() for p in paths):
            return
        if time.perf_counter() - t0 > timeout_sec:
            missing = [str(p.name) for p in paths if not p.is_file()]
            raise TimeoutError(f"Timed out waiting for {missing}")
        time.sleep(2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--node-rank", type=int, choices=[0, 1, 2, 3], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--stage1-steps", type=int, default=8192)
    ap.add_argument("--stage3-epochs", type=int, default=3)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    node_rank = int(args.node_rank)
    expected_host = CLUSTER_NODES[node_rank]
    actual_host = socket.gethostname().split(".")[0]
    assert actual_host == expected_host, f"Host mismatch: expected {expected_host} for rank {node_rank}, got {actual_host}"

    is_smoke = args.mode == "smoke"
    pfx = "smoke_" if is_smoke else "full_"
    coord_dir = run_dir / "coord"
    logs_dir = run_dir / "logs"
    coord_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    shm_dir = Path("/dev/shm") / f"radiothink_full_v1_{run_dir.name}"
    seal_py, seal_env = build_sealgpu_env(actual_host, run_dir)
    py311_bin, py311_env = build_py311_env(actual_host, run_dir)
    src_dir = run_dir / "src"

    status_p = coord_dir / f"{pfx}live_status_node{node_rank}.json"

    def set_status(phase: str, extra: Dict = None):
        doc = {
            "node_rank": node_rank,
            "host": actual_host,
            "mode": args.mode,
            "phase": phase,
            "pid": os.getpid(),
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if extra:
            doc.update(extra)
        atomic_json(status_p, doc)

    try:
        # ======================================================================
        # STAGE 0: Parallel 4-Node /dev/shm RAM Staging + Unified 5-Task SFT Pools
        # ======================================================================
        set_status("STAGE0_DATA_STAGING")
        shard_win = 16384 if is_smoke else 4194304
        s0_env = dict(seal_env, CUDA_VISIBLE_DEVICES="")
        run_checked(
            [
                seal_py, str(src_dir / "stage0_build_caches_and_sft.py"),
                "--run-dir", str(run_dir),
                "--mode", "node_ssl_shard",
                "--node-rank", str(node_rank),
                "--nnodes", "4",
                "--shard-windows", str(shard_win),
                "--workers", "8",
            ],
            env=s0_env,
            log_path=logs_dir / f"{pfx}stage0_ssl_node{node_rank}.log",
            label=f"Stage0_SSL_Shard_Node{node_rank}",
        )
        atomic_json(coord_dir / f"{pfx}s0_ssl_ready_node{node_rank}.json", {"node_rank": node_rank, "shard_windows": shard_win})

        master_plan_p = coord_dir / f"{pfx}master_plan.json"
        if node_rank == 0:
            run_checked(
                [
                    seal_py, str(src_dir / "stage0_build_caches_and_sft.py"),
                    "--run-dir", str(run_dir),
                    "--mode", "build_sft_and_rff_pools",
                ],
                env=s0_env,
                log_path=logs_dir / f"{pfx}stage0_sft_and_rff.log",
                label="Stage0_SFT_and_RFF_Pools",
            )
            p1 = pick_free_non_ephemeral_port(29517, 29699)
            atomic_json(master_plan_p, {
                "master_addr": NODE_IP_MAP["node06"],
                "port_s1": p1,
            })

        wait_for_files(
            [coord_dir / f"{pfx}s0_ssl_ready_node{r}.json" for r in range(4)] + [master_plan_p],
            coord_dir,
            pfx,
        )
        mplan = json.loads(master_plan_p.read_text(encoding="utf-8"))

        # ======================================================================
        # STAGE 1: 16xV100 Multi-Node DDP Physics-Conditioned SignalEncoder Pretraining
        # ======================================================================
        set_status("STAGE1_16GPU_SSL_PRETRAINING", {"master_port": mplan["port_s1"]})
        s1_cmd = [
            py311_bin, "-m", "torch.distributed.run",
            "--nnodes=4",
            "--nproc_per_node=4",
            f"--node_rank={node_rank}",
            f"--master_addr={mplan['master_addr']}",
            f"--master_port={mplan['port_s1']}",
            str(src_dir / "stage1_train_full_encoder_16gpu.py"),
            "--run-dir", str(run_dir),
        ]
        if is_smoke:
            s1_cmd += ["--smoke-steps", "4"]
        else:
            s1_cmd += ["--total-steps", str(args.stage1_steps)]

        run_checked(s1_cmd, env=py311_env, log_path=logs_dir / f"{pfx}stage1_ddp_node{node_rank}.log", label=f"Stage1_16GPU_Node{node_rank}")

        # Immediately release this node's 16 GiB /dev/shm SSL cache now that Stage 1 is complete!
        shutil.rmtree(shm_dir, ignore_errors=True)
        (coord_dir / f"stage0_ssl_node{node_rank}.json").unlink(missing_ok=True)
        atomic_json(coord_dir / f"{pfx}s1_done_node{node_rank}.json", {"node_rank": node_rank})
        wait_for_files([coord_dir / f"{pfx}s1_done_node{r}.json" for r in range(4)], coord_dir, pfx)

        # ======================================================================
        # STAGE 2: Built-In Frozen Physical Operator A (Hardware Fingerprinting) on node06
        # ======================================================================
        s2_done_p = coord_dir / f"{pfx}s2_done.json"
        if node_rank == 0:
            set_status("STAGE2_OPERATOR_A_RFF")
            s2_cmd = [
                py311_bin, str(src_dir / "stage2_train_operator_a_rff.py"),
                "--run-dir", str(run_dir),
            ]
            if is_smoke:
                s2_cmd += ["--encoder-pt", str(run_dir / "stage1_encoder/smoke_encoder.pt"), "--smoke"]
            run_checked(s2_cmd, env=py311_env, log_path=logs_dir / f"{pfx}stage2_operator_a.log", label="Stage2_Operator_A")
            p3_fresh = pick_free_non_ephemeral_port(29701, 29899)
            atomic_json(s2_done_p, {"done": True, "port_s3": p3_fresh})
        else:
            set_status("WAITING_STAGE2_OPERATOR_A")
        wait_for_files([s2_done_p], coord_dir, pfx)
        s2_plan = json.loads(s2_done_p.read_text(encoding="utf-8"))

        # ======================================================================
        # STAGE 3: 16xV100 Multi-Node DDP Unified RadioThink RF-LLM (Qwen3-4B Single-CE)
        # ======================================================================
        set_status("STAGE3_16GPU_QWEN3_RF_LLM", {"master_port": s2_plan["port_s3"]})
        s3_cmd = [
            py311_bin, "-m", "torch.distributed.run",
            "--nnodes=4",
            "--nproc_per_node=4",
            f"--node_rank={node_rank}",
            f"--master_addr={mplan['master_addr']}",
            f"--master_port={s2_plan['port_s3']}",
            str(src_dir / "stage3_train_full_rf_llm_16gpu.py" if False else src_dir / "stage3_train_rf_llm_16gpu.py"),
            "--run-dir", str(run_dir),
        ]
        if is_smoke:
            s3_cmd += ["--encoder-pt", str(run_dir / "stage1_encoder/smoke_encoder.pt"), "--smoke-steps", "4"]
        else:
            s3_cmd += ["--epochs", str(args.stage3_epochs)]

        run_checked(s3_cmd, env=py311_env, log_path=logs_dir / f"{pfx}stage3_ddp_node{node_rank}.log", label=f"Stage3_16GPU_Node{node_rank}")
        atomic_json(coord_dir / f"{pfx}s3_done_node{node_rank}.json", {"node_rank": node_rank})
        wait_for_files([coord_dir / f"{pfx}s3_done_node{r}.json" for r in range(4)], coord_dir, pfx)

        # ======================================================================
        # STAGE 4: Parallel Full Evaluation (node06: Qwen3-4B 5-Task; node09: RREB + Report)
        # ======================================================================
        if is_smoke:
            if node_rank == 0:
                set_status("STAGE4_SMOKE_EVAL")
                run_checked(
                    [
                        py311_bin, str(src_dir / "stage4_eval_all_and_report.py"),
                        "--run-dir", str(run_dir),
                        "--mode", "eval_rf_llm_5tasks",
                        "--smoke",
                    ],
                    env=py311_env,
                    log_path=logs_dir / "smoke_stage4_eval.log",
                    label="Stage4_Smoke_Eval",
                )
                atomic_json(coord_dir / "smoke_ALL_PASS.json", {
                    "passed": True,
                    "completed_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                })
            set_status("SMOKE_COMPLETE")
            return

        # Full Mode Stage 4:
        # - node02 (rank 1) & node08 (rank 2) release all resources immediately!
        # - node06 (rank 0) runs 4-GPU RadioThink RF-LLM (Qwen3-4B) generative 5-task evaluation!
        # - node09 (rank 3) runs 4-GPU Official Locked RREB v1 + Frozen 5-Task Probes, then builds Chinese Report & Zip!
        s4_llm_done = coord_dir / "full_s4_llm_eval_done.json"
        if node_rank == 0:
            set_status("STAGE4_RF_LLM_5TASK_EVAL")
            run_checked(
                [
                    py311_bin, str(src_dir / "stage4_eval_all_and_report.py"),
                    "--run-dir", str(run_dir),
                    "--mode", "eval_rf_llm_5tasks",
                ],
                env=py311_env,
                log_path=logs_dir / "full_stage4_rf_llm_eval.log",
                label="Stage4_RF_LLM_5Task_Eval",
            )
            atomic_json(s4_llm_done, {"done": True})
            set_status("COMPLETE_NODE0")
        elif node_rank == 3:
            set_status("STAGE4_ENCODER_RREB_AND_PROBES")
            run_checked(
                [
                    seal_py, str(src_dir / "stage4_eval_all_and_report.py"),
                    "--run-dir", str(run_dir),
                    "--mode", "eval_encoder_rreb_and_probes",
                ],
                env=seal_env,
                log_path=logs_dir / "full_stage4_rreb_and_probes.log",
                label="Stage4_Full_Encoder_RREB_and_Probes",
            )
            set_status("STAGE4_WAITING_LLM_EVAL_FOR_REPORT")
            wait_for_files([s4_llm_done], coord_dir, pfx)
            set_status("STAGE4_BUILDING_CHINESE_REPORT")
            rep_env = dict(seal_env, CUDA_VISIBLE_DEVICES="")
            run_checked(
                [
                    seal_py, str(src_dir / "stage4_eval_all_and_report.py"),
                    "--run-dir", str(run_dir),
                    "--mode", "build_report",
                ],
                env=rep_env,
                log_path=logs_dir / "full_stage4_build_report.log",
                label="Stage4_Build_Report",
            )
            set_status("ALL_COMPLETE")
        else:
            set_status(f"COMPLETE_NODE{node_rank}_RELEASED")

    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[FATAL Node {node_rank} ({actual_host})] {exc}\n{tb}", file=sys.stderr, flush=True)
        atomic_json(coord_dir / f"{pfx}FAIL_node{node_rank}.json", {
            "node_rank": node_rank,
            "host": actual_host,
            "error": str(exc),
            "traceback": tb,
        })
        set_status("FAILED", {"error": str(exc)})
        sys.exit(1)
    finally:
        shutil.rmtree(shm_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
