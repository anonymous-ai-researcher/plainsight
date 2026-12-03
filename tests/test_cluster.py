"""Task-level inference (p0.cluster)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p0.cluster import flip_task, paired, t_task, task_means  # noqa: E402


def test_task_means_and_exact_flip():
    m = task_means([1, 3, 2, 2, 5], ["b", "b", "a", "a", "c"])
    assert list(m) == [2.0, 2.0, 5.0]                       # tasks sorted: a, b, c
    assert flip_task(np.ones(8)) == 1 / 256                 # the smallest attainable p with eight tasks
    assert flip_task(np.array([1.0, -1.0])) == 0.75


def test_clustered_prompts_do_not_create_significance():
    """Eight tasks whose effects are centred on zero but repeated over many prompts: the prompt-level sign flip would
    be wildly significant for any task offset; the task-level tests are not."""
    rng = np.random.default_rng(0)
    eff = np.array([0.5, -0.4, 0.3, -0.3, 0.6, -0.5, 0.2, -0.1])
    vals, tasks = [], []
    for i, e in enumerate(eff):
        for _ in range(20):
            vals.append(e + 0.01 * rng.standard_normal()); tasks.append(f"t{i}")
    s = paired(vals, tasks, 2000, rng)
    assert s["n_tasks"] == 8 and s["t_task"] > 0.2 and s["flip_task"] > 0.2 and s["ci_task"]["lo"] < 0 < s["ci_task"]["hi"]


def test_consistent_effect_is_significant_by_t():
    rng = np.random.default_rng(1)
    m = 0.5 + 0.05 * rng.standard_normal(8)
    assert t_task(m) < 1e-6 and flip_task(m) == 1 / 256
