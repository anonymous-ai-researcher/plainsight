"""P0_RESERVE_MIB: no effect when unset or without CUDA; allocates and releases on every visible GPU otherwise."""
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p0 import reserve as R  # noqa: E402


def test_unset_or_no_cuda(monkeypatch):
    monkeypatch.delenv("P0_RESERVE_MIB", raising=False)
    assert R.reserve_gpu_memory() == 0
    monkeypatch.setenv("P0_RESERVE_MIB", "100")
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert R.reserve_gpu_memory() == 0


def test_allocates_on_each_visible_gpu(monkeypatch):
    import torch
    calls = []
    monkeypatch.setenv("P0_RESERVE_MIB", "3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch, "empty", lambda n, dtype=None, device=None: calls.append((n, device)) or object())
    assert R.reserve_gpu_memory() == 2
    assert calls == [(3 * 2 ** 20, "cuda:0"), (3 * 2 ** 20, "cuda:1")]


def test_called_first_in_every_gpu_script():
    for p in ("run_scoring.py", "run_h2bc.py", "run_budget.py"):
        s = (ROOT / "scripts" / p).read_text()
        body = s[s.index("def main():"):].splitlines()
        assert "reserve_gpu_memory" in body[1] and "reserve_gpu_memory()" in body[2], p
