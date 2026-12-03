"""Queue for A9: one job per family; a job given 2 GPUs puts the post-trained model on the first and the base model on
the second, a job given 4 GPUs splits each model over two; then the analysis on the CPU.
Usage: python scripts/run_scale_all.py --config configs/scale.yaml --gpus 0,1,2,3 --min_free_mib 40000 --max_gpus 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def device_args(k: int):
    c = [f"cuda:{i}" for i in range(k)]
    if k == 1:
        return ["--post_devices", "cuda:0"]
    h = k // 2
    return ["--post_devices", ",".join(c[:h]), "--base_devices", ",".join(c[h:])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=0)
    ap.add_argument("--max_gpus", type=int, default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    S = cfg["scale"]
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    for fam in S["families"]:
        if (results_dir(cfg) / "scale" / f"{fam}__confirm.jsonl.gz").exists():
            print(f"[skip] {fam}", flush=True)
            continue
        k = int(S["gpus"][fam])
        cmd = [sys.executable, "scripts/run_scale.py", "--config", a.config, "--family", fam] + device_args(k)
        jobs.append((f"scale__{fam}", cmd, k))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_scale.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
