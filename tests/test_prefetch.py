"""scripts/prefetch.py: file selection, watchdog, retries and sha256 verification (no network)."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prefetch as P  # noqa: E402


def S(name, size=10, sha=None):
    return {"name": name, "size": size, "sha256": sha}


def test_select_prefers_safetensors_and_skips_subfolders():
    sib = [S("config.json"), S("generation_config.json"), S("tokenizer.json"), S("tokenizer_config.json"),
           S("special_tokens_map.json"), S("chat_template.jinja"), S("README.md"), S(".gitattributes"),
           S("model-00001-of-00002.safetensors", 5, "a"), S("model-00002-of-00002.safetensors", 5, "b"),
           S("model.safetensors.index.json"), S("pytorch_model-00001-of-00002.bin", 5, "c"),
           S("pytorch_model.bin.index.json"), S("original/consolidated.00.pth", 9, "d"), S("original/params.json"),
           S("modeling_x.py")]
    names = [s["name"] for s in P.select_files(sib)]
    assert "model-00001-of-00002.safetensors" in names and "model.safetensors.index.json" in names
    assert not any(n.startswith("pytorch_model") for n in names)
    assert not any("/" in n or n.endswith((".pth", ".py", ".md")) for n in names)
    assert names.index("config.json") < names.index("model-00001-of-00002.safetensors")   # small files first


def test_select_falls_back_to_bin():
    sib = [S("config.json"), S("pytorch_model.bin", 5, "c"), S("vocab.json"), S("merges.txt")]
    assert [s["name"] for s in P.select_files(sib)] == ["config.json", "merges.txt", "vocab.json", "pytorch_model.bin"]


def test_repos_of_phase1_unique():
    from common import load_config
    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "phase1.yaml"))
    r = P.repos_of(cfg)
    assert len(r) == len(set(r)) == 36
    assert len(P.repos_of(cfg, ["olmo2_1b"])) == 4


def test_watchdog_kills_a_stalled_child_and_passes_a_good_one():
    t0 = time.time()
    res = P.download_child("x", "y", None, stall_s=1.0, max_s=60, progress=lambda: 7, log=print, poll_s=0.2,
                           cmd=[sys.executable, "-c", "import time; time.sleep(60)"])
    assert res == "stalled" and time.time() - t0 < 10
    res = P.download_child("x", "y", None, stall_s=1.0, max_s=1.5, progress=iter(range(10 ** 6)).__next__,
                           log=print, poll_s=0.2, cmd=[sys.executable, "-c", "import time; time.sleep(60)"])
    assert res == "timeout"                  # growing but past the hard limit
    assert P.download_child("x", "y", None, 5, 60, lambda: 0, print, 0.2, cmd=[sys.executable, "-c", "pass"]) == "ok"
    assert P.download_child("x", "y", None, 5, 60, lambda: 0, print, 0.2,
                            cmd=[sys.executable, "-c", "raise SystemExit(3)"]) == "error"


def test_fetch_file_retries_then_verifies(tmp_path, monkeypatch):
    """First attempt stalls (as on srvA: blob written, call never returns); the retry links it; sha256 is checked."""
    data = b"weights" * 1000
    f = tmp_path / "w.safetensors"
    calls = []

    def fake_child(repo, fn, rev, stall_s, max_s, progress, log, **kw):
        calls.append(1)
        if len(calls) == 1:
            return "stalled"
        f.write_bytes(data)
        return "ok"

    monkeypatch.setattr(P, "download_child", fake_child)
    monkeypatch.setattr(P, "cached_path", lambda repo, fn, rev: f if f.exists() else None)
    args = type("A", (), dict(attempts=4, min_s=1, min_mb_s=1, stall_s=1, no_verify=False))()
    good = S("w.safetensors", len(data), hashlib.sha256(data).hexdigest())
    rec = P.fetch_file("r", "abc", good, args, print)
    assert rec["status"] == "ok" and rec["attempts"] == ["stalled", "ok"]
    rec = P.fetch_file("r", "abc", good, args, print)                      # already cached: no download
    assert rec["status"] == "ok" and rec["attempts"] == []
    bad = S("w.safetensors", len(data), "0" * 64)
    assert P.fetch_file("r", "abc", bad, args, print)["status"].startswith("sha256 mismatch")
    assert P.fetch_file("r", "abc", S("w.safetensors", len(data) + 1, None), args, print)["status"].startswith("size")
    f.unlink()
    monkeypatch.setattr(P, "download_child", lambda *a, **k: "stalled")
    rec = P.fetch_file("r", "abc", good, args, print)
    assert rec["status"] == "missing" and rec["attempts"] == ["stalled"] * 4


def test_shared_blob_store_is_disabled_for_children(monkeypatch):
    """The download children inherit HF_HUB_DISABLE_SHARED_BLOBS=1 (the shared-store lock hangs on NFS, 8.16)."""
    import subprocess
    src = (Path(__file__).resolve().parents[1] / "scripts" / "prefetch.py").read_text()
    main_body = src[src.index("def main"):]
    assert main_body.index('os.environ["HF_HUB_DISABLE_SHARED_BLOBS"] = "1"') < main_body.index("from huggingface_hub")
    monkeypatch.setenv("HF_HUB_DISABLE_SHARED_BLOBS", "1")
    out = subprocess.run([sys.executable, "-c", "import huggingface_hub.constants as c; "
                          "from huggingface_hub.utils._shared_blobs import shared_blobs_enabled; "
                          "print(c.HF_HUB_DISABLE_SHARED_BLOBS, shared_blobs_enabled())"],
                         capture_output=True, text=True).stdout.split()
    assert out == ["True", "False"]
