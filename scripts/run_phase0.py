"""Run all of phase 0 on N GPUs: scoring for every model, then the patching screens, then the analysis.

Usage: python scripts/run_phase0.py --gpus 0,1,2,3
Each job runs as its own process on one GPU (CUDA_VISIBLE_DEVICES), logs to logs/<job>.log, and is skipped if its
outputs already exist, so the command can be re-run after an interruption.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from common import ROOT, all_model_keys, load_config, require_lineage


def gpu_free_mib(index: str) -> int:
    """Free memory of one physical GPU in MiB; -1 if it cannot be read.
    First nvidia-smi; if that fails (on srvB a faulty GPU breaks nvidia-smi queries by UUID, development log 8.29),
    a short CUDA call in a subprocess that sees only this GPU (torch.cuda.mem_get_info)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", str(index)],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run([sys.executable, "-c", "import torch; f, _ = torch.cuda.mem_get_info(0); print(f // 2**20)"],
                             capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(index))).stdout.strip()
        return int(out.splitlines()[-1])
    except Exception:  # noqa: BLE001
        return -1


def run_queue(jobs, gpus, logdir: Path, min_free_mib: int = 0, free_mib=gpu_free_mib, max_gpus: int | None = None,
              poll: float = 5.0):
    """jobs: list of (name, cmd, n_gpus). A job starts when n_gpus GPUs are free; it sees them as cuda:0..n-1.
    min_free_mib > 0: a GPU is handed to a job only if nvidia-smi reports at least that much free memory, so that
    processes of other users on a shared machine do not make our jobs run out of memory (development log 8.22).
    max_gpus: at most this many GPUs in use at once, so that listing every GPU of a shared machine lets our jobs start
    on whichever GPUs free up first without taking more than our share (development log 8.36)."""
    free = list(gpus)
    running = []  # (proc, gpus, name, logfile)
    failed = []
    queue = list(jobs)
    waiting_note = 0.0
    while queue or running:
        while queue:
            k = queue[0][2]
            in_use = sum(len(m) for _, m, _, _ in running)
            if max_gpus is not None and in_use + k > max_gpus:
                break
            ready = [g for g in free if min_free_mib <= 0 or free_mib(g) >= min_free_mib]
            if len(ready) < k:
                if min_free_mib > 0 and len(free) >= k and time.time() - waiting_note > 600:
                    print(f"[wait] {queue[0][0]}: fewer than {k} of GPUs {','.join(free)} have "
                          f"{min_free_mib} MiB free", flush=True)
                    waiting_note = time.time()
                break
            name, cmd, k = queue.pop(0)
            mine = ready[:k]
            free = [g for g in free if g not in mine]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in mine), PYTHONUNBUFFERED="1")
            lf = open(logdir / f"{name}.log", "w")
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            running.append((p, mine, name, lf))
            print(f"[start] {name} on GPU {','.join(str(g) for g in mine)}", flush=True)
        time.sleep(poll)
        still = []
        for p, mine, name, lf in running:
            if p.poll() is None:
                still.append((p, mine, name, lf))
            else:
                lf.close()
                free.extend(mine)
                status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode}), see {logdir.name}/{name}.log"
                if p.returncode != 0:
                    failed.append(name)
                print(f"[end] {name}: {status}", flush=True)
        running = still
    return failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--families", default=None, help="comma-separated subset of families")
    ap.add_argument("--skip_patching", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda:0", help="device inside each job (cuda:0 = the job's own GPU)")
    ap.add_argument("--gpus_per_patch", type=int, default=1, choices=(1, 2),
                    help="2 = base and post model of a patching job on two GPUs (for GPUs below ~40 GB)")
    ap.add_argument("--score_max_tokens", type=int, default=None, help="override scoring.max_tokens (memory only)")
    ap.add_argument("--patch_max_tokens", type=int, default=None, help="override patching.max_tokens (memory only)")
    ap.add_argument("--skip_analysis", action="store_true", help="do not run the analysis at the end")
    ap.add_argument("--min_free_mib", type=int, default=0,
                    help="hand a GPU to a job only if it has this much free memory (shared machines)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    fams = args.families.split(",") if args.families else list(cfg["families"])
    # phase 0 keeps logs/; other configs log to logs_<results_dir>/ so that earlier logs are never overwritten
    logdir = ROOT / ("logs" if cfg["results_dir"] == "results" else f"logs_{Path(cfg['results_dir']).name}")
    logdir.mkdir(exist_ok=True)
    py = sys.executable
    cfgarg = ["--config", args.config] if args.config else []

    # Fail fast: every family must pass the lineage gate (if the config requires it) before any job starts.
    for fam in fams:
        require_lineage(cfg, fam)

    def n_gpus(fam):
        return 1 if args.device == "cpu" else int(cfg["families"][fam].get("gpus", 1))

    if any(n_gpus(f) > len(gpus) for f in fams):
        raise SystemExit(f"a family needs more GPUs than given: {[(f, n_gpus(f)) for f in fams]}")

    # Larger models first so that the long jobs start early (phase 0 ordering: 7B before 1B).
    def order(f):
        return (-n_gpus(f), "7b" not in f, f)

    scoring = []
    for fam in sorted(fams, key=order):
        for key in all_model_keys(cfg, fam):
            extra = ["--max_tokens", str(args.score_max_tokens)] if args.score_max_tokens else []
            scoring.append((f"score__{fam}__{key}", [py, "scripts/run_scoring.py", "--family", fam, "--model", key,
                                                     "--device", args.device] + cfgarg + extra, n_gpus(fam)))
    failed = run_queue(scoring, gpus, logdir, args.min_free_mib)
    if failed:
        print(f"scoring failures: {failed}. Fix and re-run; finished jobs will be skipped.")
        sys.exit(1)

    if not args.skip_patching:
        patching = []
        pcfg = cfg["patching"]
        pfams = [f for f in fams if f in pcfg.get("families", fams)]
        for fam in sorted(pfams, key=order):
            fc = cfg["families"][fam]
            sel = pcfg.get("posts", "all")
            keys = [fc["main_post"]] if sel == "main" else list(fc["post"]) if sel == "all" else list(sel)
            for key in keys:
                dev = ["--device", "cuda:0"] + (["--base_device", "cuda:1"] if args.gpus_per_patch == 2 else [])
                if args.device == "cpu":
                    dev = ["--device", "cpu"]
                extra = ["--max_tokens", str(args.patch_max_tokens)] if args.patch_max_tokens else []
                patching.append((f"patch__{fam}__{key}", [py, "scripts/run_patching.py", "--family", fam, "--post", key]
                                 + dev + cfgarg + extra, args.gpus_per_patch if args.device != "cpu" else 1))
        failed = run_queue(patching, gpus, logdir, args.min_free_mib)
        if failed:
            print(f"patching failures: {failed}. Fix and re-run.")
            sys.exit(1)

    if args.skip_analysis:
        print("[skip] analysis (run scripts/analyze.py after all families are done)")
        sys.exit(0)
    rc = 0
    for al in cfg["analysis"].get("aligned_contexts", ["chat"]):
        rc |= subprocess.call([py, "scripts/analyze.py", "--aligned", al] + cfgarg, cwd=ROOT)
    sys.exit(rc)


if __name__ == "__main__":
    main()
