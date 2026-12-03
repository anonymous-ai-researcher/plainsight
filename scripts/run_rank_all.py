"""Queue for A10: one job per (family, checkpoint), on as many GPUs as the family needs (families.<f>.gpus, split
across them), then the analysis on the CPU.
Usage: python scripts/run_rank_all.py --config configs/rank.yaml --gpus 1,2,3 --min_free_mib 18000 --max_gpus 3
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
    ap.add_argument("--families", default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    fams = a.families.split(",") if a.families else cfg["rank"]["families"]
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    # largest models last, so that the single- and two-GPU jobs fill the GPUs first
    for fam in sorted(fams, key=lambda f: int(cfg["families"][f].get("gpus", 1))):
        n = int(cfg["families"][fam].get("gpus", 1))
        for m in ("base", "post"):
            if (results_dir(cfg) / "rank" / f"{fam}__{m}.jsonl.gz").exists():
                print(f"[skip] {fam}/{m}", flush=True)
                continue
            cmd = [sys.executable, "scripts/run_rank.py", "--config", a.config, "--family", fam, "--model", m,
                   "--device", "cuda:0", "--n_gpus", str(n)]
            jobs.append((f"rank__{fam}__{m}", cmd, n))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_rank.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
