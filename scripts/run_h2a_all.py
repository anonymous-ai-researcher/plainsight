"""Queue for H2a (conjugate prompts): for each family in h2a.families, its base and main post-trained checkpoints are
scored on the Spanish, French, and Chinese instances in every context (scripts/run_scoring.py --lang), one job per
(family, model, language), on as many GPUs as the family needs (families.<f>.gpus), started only on GPUs with enough
free memory. Then the analysis on the CPU. Each job is logged as ok or FAILED by its exit code.
The English scores are those of the main study (results_dir/scores), from the same hardware. On other hardware,
--with_english also scores English (results_dir/scores), so that both sides of every comparison come from the same
hardware; use a config whose results_dir is a new directory (with the lineage files copied into its diagnostics).
--gpus_per_job overrides the families' GPU counts (one 48 GB GPU holds a 7B or 8B model).
Usage (srvA):  python scripts/run_h2a_all.py --config configs/phase1_pinned.yaml --gpus 1,4,5,6,7 --min_free_mib 19000
Usage (srvB): python scripts/run_h2a_all.py --config configs/h2a_srvB.yaml --gpus <uuid1>,<uuid2> --min_free_mib 0 \
                   --with_english --gpus_per_job 1
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from common import load_config, results_dir
from run_phase0 import ROOT, run_queue


def jobs_for(cfg, config_path, families=None, langs=None, with_english=False, gpus_per_job=None):
    h = cfg["h2a"]
    jobs = []
    # languages outermost (English first, then es, fr, zh), so that the jobs of one language finish before the next
    # starts; within a language the 7B and 8B families first and the 1B family last
    fams = sorted(families or h["families"], key=lambda x: x == "olmo2_1b")
    for L in (["en"] if with_english else []) + list(langs or h["langs"]):
        for fam in fams:
            f = cfg["families"][fam]
            n = int(gpus_per_job or f.get("gpus", 1))
            for model in ("base", f["main_post"]):
                d, sfx = (results_dir(cfg) / "scores", "") if L == "en" else (results_dir(cfg) / "scores_h2", f"__{L}")
                if all((d / f"{fam}__{model}__{c}{sfx}.jsonl.gz").exists() for c in cfg["contexts"]):
                    print(f"[skip] {fam}/{model}/{L} exists", flush=True)
                    continue
                cmd = [sys.executable, "scripts/run_scoring.py", "--config", config_path, "--family", fam,
                       "--model", model, "--lang", L, "--n_gpus", str(n)]
                jobs.append((f"h2a__{fam}__{model}__{L}", cmd, n))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--min_free_mib", type=int, default=19000)
    ap.add_argument("--families", default=None)
    ap.add_argument("--langs", default=None)
    ap.add_argument("--skip_analysis", action="store_true")
    ap.add_argument("--max_gpus", type=int, default=None, help="at most this many GPUs in use at once")
    ap.add_argument("--with_english", action="store_true")
    ap.add_argument("--gpus_per_job", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    logdir = ROOT / f"logs_{results_dir(cfg).name}"
    logdir.mkdir(exist_ok=True)
    jobs = jobs_for(cfg, a.config, a.families.split(",") if a.families else None,
                    a.langs.split(",") if a.langs else None, a.with_english, a.gpus_per_job)
    failed = run_queue(jobs, a.gpus.split(","), logdir, a.min_free_mib, max_gpus=a.max_gpus)
    if failed:
        print(f"[FAILED] {failed}", flush=True)
        sys.exit(1)
    if not a.skip_analysis:
        r = subprocess.run([sys.executable, "scripts/analyze_h2a.py", "--config", a.config], cwd=ROOT)
        print("[analysis] ok" if r.returncode == 0 else f"[analysis] FAILED (exit {r.returncode})", flush=True)
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()
