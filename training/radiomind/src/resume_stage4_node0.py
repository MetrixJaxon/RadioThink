"""Surgical detached Stage-4 resumer for node06 (node_rank=0).

Runs 4-process GIL-free RadioThink RF-LLM 5-Task Evaluation on node06, signals
coord/full_s4_llm_eval_done.json so node09 automatically generates the Chinese report,
and as a fallback builds the report directly if node09 already finished its RREB/probes.
"""
import argparse
import datetime
import json
import os
import socket
import time
import traceback
from pathlib import Path

from full_config import atomic_json
from node_worker_daemon import build_py311_env, build_sealgpu_env, run_checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    host = socket.gethostname().split(".")[0]
    coord_dir = run_dir / "coord"
    logs_dir = run_dir / "logs"
    src_dir = run_dir / "src"

    for f in coord_dir.glob("full_FAIL_node*.json"):
        f.unlink(missing_ok=True)

    status_p = coord_dir / "full_live_status_node0.json"

    def set_status(phase: str, extra=None):
        doc = {
            "node_rank": 0,
            "host": host,
            "mode": "full",
            "phase": phase,
            "pid": os.getpid(),
            "updated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if extra:
            doc.update(extra)
        atomic_json(status_p, doc)

    try:
        py311_bin, py311_env = build_py311_env(host, run_dir)
        seal_py, seal_env = build_sealgpu_env(host, run_dir)

        set_status("STAGE4_RF_LLM_5TASK_EVAL_FAST4PROC")
        run_checked(
            [
                py311_bin, str(src_dir / "stage4_eval_all_and_report.py"),
                "--run-dir", str(run_dir),
                "--mode", "eval_rf_llm_5tasks",
            ],
            env=py311_env,
            log_path=logs_dir / "full_stage4_rf_llm_eval.log",
            label="Stage4_RF_LLM_5Task_Eval_Fast4Proc",
        )
        atomic_json(coord_dir / "full_s4_llm_eval_done.json", {"done": True})
        set_status("COMPLETE_NODE0")

        # Wait up to 90s to verify node09 picks up build_report; if node09 already exited after probes, build report here!
        for _ in range(30):
            if (run_dir / "PIPELINE_ALL_COMPLETE.json").is_file():
                return
            st3_p = coord_dir / "full_live_status_node3.json"
            if st3_p.is_file():
                st3 = json.loads(st3_p.read_text(encoding="utf-8"))
                if st3.get("phase") == "ALL_COMPLETE":
                    return
                if st3.get("phase") == "FAILED" and (run_dir / "eval_5tasks/Full_Encoder/five_tasks_summary.json").is_file():
                    rep_env = dict(seal_env, CUDA_VISIBLE_DEVICES="")
                    run_checked(
                        [seal_py, str(src_dir / "stage4_eval_all_and_report.py"), "--run-dir", str(run_dir), "--mode", "build_report"],
                        env=rep_env,
                        log_path=logs_dir / "full_stage4_build_report_fallback.log",
                        label="Stage4_Build_Report_Fallback",
                    )
                    return
            time.sleep(3.0)
    except Exception as exc:
        tb = traceback.format_exc()
        atomic_json(coord_dir / "full_FAIL_node0.json", {"node_rank": 0, "host": host, "error": str(exc), "traceback": tb})
        set_status("FAILED", {"error": str(exc)})
        raise


if __name__ == "__main__":
    main()
