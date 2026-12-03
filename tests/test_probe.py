"""H2c probe: a planted prefix signal is decoded across held-out tasks; noise is at chance with a uniform p."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p0.probe import permute_within, probe_cv, task_folds  # noqa: E402


def _data(signal, seed=0, n_tasks=15, n_pref=21, d=96):
    rng = np.random.default_rng(seed)
    proto = rng.standard_normal((n_pref, d))
    X, y, g = [], [], []
    for t in range(n_tasks):
        off = 3 * rng.standard_normal(d)                     # task offset, shared by all prefixes of a task
        for p in range(n_pref):
            X.append(off + signal * proto[p] + rng.standard_normal(d)); y.append(p); g.append(f"task{t:02d}")
    return torch.tensor(np.array(X), dtype=torch.float32), np.array(y), g


def test_folds_and_permutations_stay_within_task():
    g = [f"t{i // 3}" for i in range(15)]
    masks = task_folds(g, 5)
    assert sum(m.sum() for m in masks) == 15 and all(m.sum() == 3 for m in masks)
    y = np.arange(15) % 3
    P = permute_within(y, g, 20, np.random.default_rng(0))
    for t in range(5):
        idx = [i for i in range(15) if g[i] == f"t{t}"]
        assert all(sorted(P[k, idx]) == sorted(y[idx]) for k in range(20))


def test_planted_signal_is_decoded_and_noise_is_not():
    X, y, g = _data(signal=1.5)
    r = probe_cv(X, y, g, n_perm=200, steps=200)
    assert r["acc"] > 0.6 and r["p"] < 0.01 and r["null_mean"] < 0.12
    X, y, g = _data(signal=0.0)
    r0 = probe_cv(X, y, g, n_perm=200, steps=200)
    assert r0["acc"] < 0.15 and r0["p"] > 0.01


def test_probe_mask_keeps_conditions_with_a_shared_final_token():
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_h2bc import probe_mask
    # 3 tasks x 4 conditions; conditions 0, 1, 3 end in token 7 everywhere, condition 2 ends in token 9
    prep, y, g = [], [], []
    for t in range(3):
        for c in range(4):
            prep.append({"ds_prompt": [1, 2, 9 if c == 2 else 7]}); y.append(c); g.append(f"t{t}")
    m, kept = probe_mask(prep, np.array(y), g)
    assert kept == [0, 1, 3] and m.sum() == 9
    prep[0]["ds_prompt"] = [1, 5]             # condition 0 ends differently in one task: dropped
    m, kept = probe_mask(prep, np.array(y), g)
    assert kept == [1, 3]
