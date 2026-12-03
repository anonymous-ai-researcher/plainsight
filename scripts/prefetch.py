"""Download every checkpoint of a config into the Hugging Face cache before any GPU job, one file at a time, each in
its own child process under a watchdog; then verify each weight file against its sha256.

Why (development log 8.15): on srvA, with the cache on the NFS share /path/to/shared and the lock files on local /tmp, a
3 GB download finished writing its blob within a minute and then the call did not return for 14 minutes, until it was
killed; the snapshot link was missing. Run again, the same call returned at once and created the link. A stalled call
inside a scoring job would block a GPU indefinitely. Here a stalled child is killed and retried (an interrupted
download resumes; a finished blob is only linked), and the GPU jobs then run with HF_HUB_OFFLINE=1, so they never
touch the network or the download path.

What is fetched per repository (top level only): config, generation config, tokenizer and template files, and the
weights in one format: the *.safetensors files (and index) if the repository has any, else pytorch_model*.bin (and
index). Never fetched: subfolders (e.g. Llama's original/ consolidated checkpoint), *.pth, *.gguf, *.py.

Usage (on the server, cache on the network share, locks local):
  export HF_HUB_CACHE=/path/to/hf_cache/hub
  python scripts/prefetch.py --config configs/phase1_pinned.yaml [--families olmo2_1b,olmo3_7b] [--workers 4]
Writes <results_dir>/diagnostics/prefetch.json; exits 1 if any file failed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import load_config, results_dir

SMALL_SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
SKIP_SUFFIXES = (".pth", ".gguf", ".py", ".md", ".msgpack", ".h5", ".ot", ".onnx")


def repos_of(cfg: dict, families=None) -> list[tuple[str, str | None]]:
    """Unique (repo, revision) pairs of the families' tokenizer, base and post-trained checkpoints."""
    from p0.models import split_ref
    out = []
    for f, fam in cfg["families"].items():
        if families and f not in families:
            continue
        for name in [fam["tokenizer"], fam["base"], *fam["post"].values()]:
            r = split_ref(name)
            if r not in out:
                out.append(r)
    return out


def select_files(siblings: list[dict]) -> list[dict]:
    """siblings: [{"name", "size", "sha256" (LFS files) or None}]. Top-level files only; weights in one format."""
    top = [s for s in siblings if "/" not in s["name"]]
    st = [s for s in top if s["name"].endswith(".safetensors") or s["name"] == "model.safetensors.index.json"]
    pt = [s for s in top if (s["name"].startswith("pytorch_model") and s["name"].endswith(".bin"))
          or s["name"] == "pytorch_model.bin.index.json"]
    weights = st if any(s["name"].endswith(".safetensors") for s in st) else pt
    small = [s for s in top if s["name"].endswith(SMALL_SUFFIXES) and not s["name"].endswith(SKIP_SUFFIXES)
             and s["name"] not in ("model.safetensors.index.json", "pytorch_model.bin.index.json")]
    return sorted(small, key=lambda s: s["name"]) + sorted(weights, key=lambda s: s["name"])


def list_siblings(repo: str, rev):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    return info.sha, [{"name": s.rfilename, "size": s.size or 0,
                       "sha256": (s.lfs.sha256 if getattr(s, "lfs", None) else None)} for s in info.siblings]


def cached_path(repo: str, fn: str, rev) -> Path | None:
    from huggingface_hub import try_to_load_from_cache
    p = try_to_load_from_cache(repo, fn, revision=rev)
    return Path(p) if isinstance(p, str) and Path(p).exists() else None


def blob_progress(repo: str, sha256: str | None) -> int:
    """Bytes written so far for one LFS file (its .incomplete file, or the finished blob)."""
    if not sha256:
        return -1
    from huggingface_hub.constants import HF_HUB_CACHE
    d = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    for f in (d / (sha256 + ".incomplete"), d / sha256):
        if f.exists():
            return f.stat().st_size
    return 0


def download_child(repo: str, fn: str, rev, stall_s: float, max_s: float, progress, log, poll_s: float = 5.0,
                   cmd=None) -> str:
    """Run one hf_hub_download in a child process. Returns "ok", "error", "stalled" or "timeout" (the child is killed
    in the last two). cmd replaces the child command (tests)."""
    code = ("import sys; from huggingface_hub import hf_hub_download; "
            "print(hf_hub_download(sys.argv[1], sys.argv[2], revision=(sys.argv[3] or None)))")
    p = subprocess.Popen(cmd or [sys.executable, "-c", code, repo, fn, rev or ""], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    t0 = last_change = time.time()
    last = progress()
    while True:
        try:
            out, _ = p.communicate(timeout=poll_s)
            if p.returncode == 0:
                return "ok"
            log(f"    child exit {p.returncode}: {(out or '').strip()[-300:]}")
            return "error"
        except subprocess.TimeoutExpired:
            pass
        now = time.time()
        cur = progress()
        if cur != last:
            last, last_change = cur, now
        if now - last_change > stall_s or now - t0 > max_s:
            p.kill()
            try:
                p.communicate(timeout=60)
            except subprocess.TimeoutExpired:   # a child stuck in an uninterruptible NFS call: leave it, report it
                log(f"    child {p.pid} did not exit after kill (NFS); continuing")
            return "stalled" if now - last_change > stall_s else "timeout"


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def fetch_file(repo, rev, s, args, log) -> dict:
    rec = {"repo": repo, "revision": rev, "file": s["name"], "size": s["size"], "attempts": [], "status": None}
    t0 = time.time()
    for attempt in range(1, args.attempts + 1):
        p = cached_path(repo, s["name"], rev)
        if p is not None and (not s["size"] or p.stat().st_size == s["size"]):
            break
        max_s = args.min_s + s["size"] / (args.min_mb_s * 1e6)
        res = download_child(repo, s["name"], rev, args.stall_s, max_s, lambda: blob_progress(repo, s["sha256"]), log)
        rec["attempts"].append(res)
        if res != "ok":
            log(f"  [{res}] {repo} {s['name']} (attempt {attempt}/{args.attempts}); retrying")
    p = cached_path(repo, s["name"], rev)
    if p is None:
        rec["status"] = "missing"
    elif s["size"] and p.stat().st_size != s["size"]:
        rec["status"] = f"size {p.stat().st_size} != {s['size']}"
    elif s["sha256"] and not args.no_verify:
        got = sha256_of(p)
        rec["status"] = "ok" if got == s["sha256"] else f"sha256 mismatch {got}"
    else:
        rec["status"] = "ok"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--families", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--stall_s", type=float, default=240, help="kill a child whose file has not grown for this long")
    ap.add_argument("--min_s", type=float, default=600, help="per-attempt time limit = min_s + size / min_mb_s")
    ap.add_argument("--min_mb_s", type=float, default=5.0)
    ap.add_argument("--no_verify", action="store_true", help="skip the sha256 check of weight files")
    args = ap.parse_args()
    if os.environ.get("HF_HUB_OFFLINE", "0") not in ("0", "", "false", "False"):
        sys.exit("prefetch needs the network: unset HF_HUB_OFFLINE")
    # huggingface_hub >= 2.x publishes every Xet download to a cache-wide shared blob store under a FileLock with no
    # timeout; on the NFS v3 share (local_lock=none) that lock never returns (development log 8.16: stack in
    # publish_blob_to_shared_store -> _shared_blob_lock -> filelock). Disabling only the shared store keeps Xet.
    # The download children (separate processes) inherit it and read it when they import huggingface_hub.
    os.environ["HF_HUB_DISABLE_SHARED_BLOBS"] = "1"
    from huggingface_hub.constants import HF_HUB_CACHE
    cfg = load_config(args.config)
    fams = [f for f in args.families.split(",") if f] or None
    lock = threading.Lock()

    def log(msg):
        with lock:
            print(msg, flush=True)

    log(f"cache: {HF_HUB_CACHE}")
    plan = []
    for repo, rev in repos_of(cfg, fams):
        sha, sib = list_siblings(repo, rev)
        if rev and sha != rev:
            sys.exit(f"{repo}: pinned revision {rev} resolves to {sha}")
        files = select_files(sib)
        nbytes = sum(s["size"] for s in files)
        log(f"{repo}@{(rev or sha)[:8]}: {len(files)} files, {nbytes / 1e9:.1f} GB")
        plan += [(repo, rev or sha, s) for s in files]
    total = sum(s["size"] for _, _, s in plan)
    log(f"total {len(plan)} files, {total / 1e9:.1f} GB")
    t0 = time.time()
    done = []
    with ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(lambda x: fetch_file(x[0], x[1], x[2], args, log), plan):
            done.append(rec)
            gb = sum(r["size"] for r in done) / 1e9
            log(f"[{rec['status'] if rec['status'] == 'ok' else 'FAIL ' + rec['status']}] {rec['repo']} {rec['file']}"
                f"  ({rec['seconds']} s, attempts {rec['attempts'] or 'cached'})  {gb:.1f}/{total / 1e9:.1f} GB")
    bad = [r for r in done if r["status"] != "ok"]
    out = results_dir(cfg) / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    (out / "prefetch.json").write_text(json.dumps({
        "cache": str(HF_HUB_CACHE), "families": fams or list(cfg["families"]), "n_files": len(done),
        "bytes": total, "seconds": round(time.time() - t0), "verified_sha256": not args.no_verify,
        "n_failed": len(bad), "files": done}, indent=1))
    log(f"{len(done) - len(bad)} ok, {len(bad)} failed, {round(time.time() - t0)} s; wrote {out / 'prefetch.json'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
