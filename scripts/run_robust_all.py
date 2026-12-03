"""Queue for A13 to A15 (preregistration/PREREG_A13_A15.md): one job per family (A13, A14) or per family and checkpoint (A15),
started as GPUs with enough free memory become available (run_phase0.run_queue, at most --max_gpus at once); then the
analyses of the stages run, on the CPU. A job whose output already exists is skipped, so the queue can be restarted.
GPUs may be given by index or by UUID (srvB: always by UUID).
Usage:
  python scripts/run_robust_all.py --config configs/robust.yaml --stages a13,a14 --gpus 0,1,2,3,4,5,6,7 \
      --min_free_mib 30000 --max_gpus 4
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def jobs_for(cfg, stage, config_path):
    rd = results_dir(cfg)
    J = []
    if stage == "a13":
        for fam in sorted(cfg["a7"]["layers"], key=lambda f: f == "olmo2_1b"):
            if not (rd / "trunc" / f"{fam}__trunc.jsonl.gz").exists():
                J.append((f"trunc__{fam}", [sys.executable, "scripts/run_trunc.py", "--config", config_path,
                                            "--family", fam, "--device", "cuda:0"], 1))
    elif stage == "a14":
        for fam in sorted(cfg["a7"]["layers"], key=lambda f: f == "olmo2_1b"):
            if not (rd / "generic" / f"{fam}__generic.jsonl.gz").exists():
                J.append((f"generic__{fam}", [sys.executable, "scripts/run_generic.py", "--config", config_path,
                                              "--family", fam, "--device", "cuda:0"], 1))
    elif stage == "a15":
        C = cfg["a15"]
        fams = sorted(C["families"], key=lambda f: -C.get("gpus", {}).get(f, 1))      # multi-GPU jobs first
        for fam in fams:
            for key in ("base", cfg["families"][fam]["main_post"]):
                if all((rd / "shots" / f"{fam}__{key}__{c}.jsonl.gz").exists() for c in C["contexts"]):
                    continue
                J.append((f"shots__{fam}__{key}", [sys.executable, "scripts/run_shots.py", "--config", config_path,
                                                   "--family", fam, "--model", key, "--device", "cuda:0"],
                          C.get("gpus", {}).get(fam, 1)))
    else:
        raise ValueError(stage)
    return J


ANALYSIS = {"a13": "scripts/analyze_trunc.py", "a14": "scripts/analyze_generic.py", "a15": "scripts/analyze_shots.py"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", required=True, help="comma-separated subset of a13,a14,a15")
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=0)
    ap.add_argument("--max_gpus", type=int, default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    stages = a.stages.split(",")
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = [j for s in stages for j in jobs_for(cfg, s, a.config)]
    print(f"[queue] {len(jobs)} jobs: {', '.join(j[0] for j in jobs)}", flush=True)
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
    if a.skip_analysis:
        sys.exit(1 if failed else 0)
    rc = 0
    for s in stages:
        r = subprocess.run([sys.executable, ANALYSIS[s], "--config", a.config], cwd=ROOT)
        print(f"[analysis {s}] " + ("ok" if r.returncode == 0 else f"FAILED (exit {r.returncode})"), flush=True)
        rc = rc or r.returncode
    sys.exit(1 if failed else rc)


if __name__ == "__main__":
    main()
