"""Queue for H2b and H2c: for each family in h2.families, the H2b stage and then the H2c stage, as one job on one GPU
(base and post-trained model on the same 48 GB GPU), then the analysis on the CPU. Each step is logged as ok or FAILED
by its exit code. --gpus accepts GPU UUIDs (use them on srvB); on srvB pass --min_free_mib 0, because nvidia-smi
cannot query GPUs by UUID there (development log 8.29).
Usage: python scripts/run_h2bc_all.py --config configs/phase1_pinned.yaml --gpus <uuid1>,<uuid2> --min_free_mib 0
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
    ap.add_argument("--families", default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    ap.add_argument("--max_gpus", type=int, default=None, help="at most this many GPUs in use at once")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fams = a.families.split(",") if a.families else cfg["h2"]["families"]
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    out = results_dir(cfg) / "h2"
    jobs = []
    # largest models first, the 1B model last
    for fam in sorted(fams, key=lambda f: f == "olmo2_1b"):
        steps = []
        for st, f in (("h2b", out / f"{fam}__h2b.jsonl.gz"), ("h2c", out / f"{fam}__h2c.json")):
            if f.exists():
                print(f"[skip] {f.name} exists", flush=True)
                continue
            steps.append(f"{sys.executable} scripts/run_h2bc.py --config {a.config} --family {fam} --stage {st} --device cuda:0")
        if steps:
            jobs.append((f"h2bc__{fam}", ["bash", "-c", "set -e; " + "; ".join(steps)], 1))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_h2bc.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
