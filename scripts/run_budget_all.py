"""Queue for the bounded-budget patching (phase 2, amendment A6): for each family in budget.families, the discovery
stage and then the held-out stage of its main checkpoint and the corrected component control (A6.1), as one job on two GPUs (post model on the first, base model
on the second; one GPU for OLMo 2 1B), started only on GPUs with enough free memory. Then the analysis on the CPU.
Each step is logged as ok or FAILED by its exit code; the queue reports failures and exits non-zero.
Usage: python scripts/run_budget_all.py --config configs/phase1_pinned.yaml --gpus 1,4,5,6,7 --min_free_mib 19000
--gpus also accepts GPU UUIDs (recommended on srvB, where two faulty GPUs can shift CUDA's numbering).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=19000)
    ap.add_argument("--families", default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    ap.add_argument("--max_gpus", type=int, default=None, help="at most this many GPUs in use at once")
    a = ap.parse_args()
    cfg = load_config(a.config)
    bc = cfg["budget"]
    fams = a.families.split(",") if a.families else bc["families"]
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    for fam in fams:
        post = cfg["families"][fam]["main_post"]
        two = fam not in bc.get("single_gpu_families", [])
        dev = "--device cuda:0" + (" --base_device cuda:1" if two else "")
        for ctx in bc["contexts"]:
            base_cmd = f"{sys.executable} scripts/run_budget.py --config {a.config} --family {fam} --post {post} --context {ctx} {dev}"
            out = results_dir(cfg) / "budget" / f"{fam}__{post}__{ctx}__heldout.jsonl.gz"
            if out.exists():
                print(f"[skip] {out.name} exists", flush=True)
                continue
            cmd = f"set -e; {base_cmd} --stage discover; {base_cmd} --stage heldout; {base_cmd} --stage comp_control"
            jobs.append((f"budget__{fam}__{ctx}", ["bash", "-c", cmd], 2 if two else 1))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_budget.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
