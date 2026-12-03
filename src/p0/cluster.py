"""Task-level (cluster) inference for the paired tests of A4, A6, and H2a (amendment "cluster", development log 8.39).

The registered tests flipped the sign of each prompt's paired difference independently. Prompts of one task share the
answer set and most of the wording, so they are not independent, and those p-values are too small. Here the unit is
the task: each task's mean paired difference is one observation.
  t_task      one-sided one-sample t-test of the task means (H: mean > 0), df = n_tasks - 1 (the amended criterion)
  flip_task   exact one-sided sign-flip test of the task means (all 2^n sign patterns up to n = 20, else Monte
              Carlo); nonparametric, but its smallest attainable p is 2^-n (1/256 with eight tasks)
  ci_task     percentile bootstrap interval of the mean of the task means (tasks resampled)
"""
from __future__ import annotations

import itertools
from typing import Dict, Sequence

import numpy as np
from scipy import stats


def task_means(values: Sequence[float], tasks: Sequence[str]) -> np.ndarray:
    v = np.asarray(values, float)
    t = np.asarray(tasks)
    return np.array([v[t == k].mean() for k in sorted(set(tasks))])


def t_task(m: np.ndarray) -> float:
    """One-sided p of H: mean > 0 from the task means; 1.0 for fewer than two tasks; exact ties handled."""
    m = np.asarray(m, float)
    if len(m) < 2:
        return 1.0
    sd = m.std(ddof=1)
    if sd == 0:
        return 0.0 if m.mean() > 0 else 1.0
    return float(stats.t.sf(m.mean() / (sd / np.sqrt(len(m))), df=len(m) - 1))


def flip_task(m: np.ndarray, n_mc: int = 200000, rng=None) -> float:
    m = np.asarray(m, float)
    n, obs = len(m), m.mean()
    if n == 0:
        return 1.0
    if n <= 20:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        return float(np.mean(signs @ m / n >= obs - 1e-12))
    rng = rng or np.random.default_rng(0)
    s = rng.choice((-1.0, 1.0), size=(n_mc, n))
    return float((1 + np.sum(s @ m / n >= obs - 1e-12)) / (1 + n_mc))


def ci_task(m: np.ndarray, n_boot: int, rng, level: float = 0.95) -> Dict:
    m = np.asarray(m, float)
    b = rng.choice(m, size=(n_boot, len(m))).mean(1)
    a = (1 - level) / 2
    return {"est": float(m.mean()), "lo": float(np.quantile(b, a)), "hi": float(np.quantile(b, 1 - a))}


def paired(values: Sequence[float], tasks: Sequence[str], n_boot: int, rng) -> Dict:
    """All three task-level statistics of per-prompt paired differences (H: mean > 0)."""
    m = task_means(values, tasks)
    return {"n_tasks": int(len(m)), "t_task": t_task(m), "flip_task": flip_task(m, rng=rng),
            "ci_task": ci_task(m, n_boot, rng)}
