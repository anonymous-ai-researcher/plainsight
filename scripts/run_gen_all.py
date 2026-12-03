"""Queue for A11: one job per family on one GPU (the post-trained model, then the base model alone; samples are
chunked to the free memory, so 20 GB suffices),
then the analysis on the CPU; ok or FAILED by exit code; --max_gpus caps the GPUs in use.
Usage: python scripts/run_gen_all.py --config configs/gen.yaml --gpus 0,1,2,3 --min_free_mib 18000 --max_gpus 4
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
    ap.add_argument("--skip_analysis", action="store_true")
    ap.add_argument("--families", default=None, help="comma-separated subset (default: all a7.layers families)")
    ap.add_argument("--context", default="base", choices=["base", "chat"])
    ap.add_argument("--poll", type=float, default=5.0, help="seconds between free-memory checks")
    a = ap.parse_args()
    cfg = load_config(a.config)
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    order = ["olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b", "olmo2_1b"]     # longest (no grouped KV) first
    fams = a.families.split(",") if a.families else list(cfg["a7"]["layers"])
    for fam in sorted(fams, key=lambda f: order.index(f) if f in order else len(order)):
        tag = "" if a.context == "base" else f"__{a.context}"
        if (results_dir(cfg) / "gen" / f"{fam}{tag}__gen.jsonl.gz").exists():
            print(f"[skip] {fam}", flush=True)
            continue
        cmd = [sys.executable, "scripts/run_gen.py", "--config", a.config, "--family", fam, "--device", "cuda:0",
               "--context", a.context]
        jobs.append((f"gen__{fam}{tag}", cmd, 1))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus, poll=a.poll)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_gen.py", "--config", a.config,
                            "--context", a.context], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
