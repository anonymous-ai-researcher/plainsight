"""Queue for A12 (exploratory; preregistration/EXPLORATORY_A12.md).
  part steer: run_margin.py, one single-GPU job per family of margin.steer_families;
  part stage: run_rank.py on every intermediate checkpoint of margin.stage_families (the checkpoints of
              families.<f>.lines that are not the main post-trained one, whose rows A10 already holds), on as many
              GPUs as the family needs.
Then the analysis on the CPU. Existing outputs are skipped.
Usage: python scripts/run_margin_all.py --config configs/margin.yaml --gpus 0,1,2,3 --min_free_mib 18000 --max_gpus 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def stage_keys(cfg, fam):
    fc = cfg["families"][fam]
    keys = []
    for line in fc.get("lines", {"main": list(fc["post"])}).values():
        keys += [k for k in line if k != fc["main_post"] and k not in keys]
    return keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=0)
    ap.add_argument("--max_gpus", type=int, default=None)
    ap.add_argument("--parts", default="steer,stage")
    ap.add_argument("--families", default=None)
    ap.add_argument("--poll", type=float, default=5.0)
    ap.add_argument("--skip_analysis", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    MC, rd = cfg["margin"], results_dir(cfg)
    only = a.families.split(",") if a.families else None
    logdir = ROOT / f"logs_{rd.name}"
    logdir.mkdir(exist_ok=True)
    jobs = []
    if "steer" in a.parts.split(","):
        for fam in MC["steer_families"]:
            if only and fam not in only:
                continue
            if (rd / "margin" / f"{fam}__steer.jsonl.gz").exists():
                print(f"[skip] steer {fam}", flush=True)
                continue
            jobs.append((f"margin__{fam}__steer", [sys.executable, "scripts/run_margin.py", "--config", a.config,
                                                   "--family", fam, "--device", "cuda:0"], 1))
    if "stage" in a.parts.split(","):
        for fam in sorted(MC["stage_families"], key=lambda f: int(cfg["families"][f].get("gpus", 1))):
            if only and fam not in only:
                continue
            n = int(cfg["families"][fam].get("gpus", 1))
            for key in stage_keys(cfg, fam):
                if (rd / "rank" / f"{fam}__{key}.jsonl.gz").exists():
                    print(f"[skip] stage {fam}/{key}", flush=True)
                    continue
                jobs.append((f"rank__{fam}__{key}", [sys.executable, "scripts/run_rank.py", "--config", a.config,
                                                     "--family", fam, "--model", key, "--device", "cuda:0",
                                                     "--n_gpus", str(n)], n))
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus, poll=a.poll)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_margin.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
