"""Queue for A7: one job per family (base and post-trained model on one GPU of 48 GB, or --gpus_per_job 2 on 20 GB
GPUs), then the analysis on the CPU; ok or FAILED by exit code; --max_gpus caps the GPUs in use.
Usage: python scripts/run_a7_all.py --config configs/a7.yaml --gpus <uuids> --min_free_mib 40000 --max_gpus 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=0)
    ap.add_argument("--max_gpus", type=int, default=None)
    ap.add_argument("--gpus_per_job", type=int, default=1, choices=(1, 2))
    ap.add_argument("--skip_analysis", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    for fam in sorted(cfg["a7"]["layers"], key=lambda f: f == "olmo2_1b"):
        if (results_dir(cfg) / "a7" / f"{fam}__a7.jsonl.gz").exists():
            print(f"[skip] {fam}", flush=True)
            continue
        cmd = [sys.executable, "scripts/run_a7.py", "--config", a.config, "--family", fam, "--device", "cuda:0"]
        k = 1 if fam == "olmo2_1b" else a.gpus_per_job
        if k == 2:
            cmd += ["--base_device", "cuda:1"]
        jobs.append((f"a7__{fam}", cmd, k))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_a7.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
