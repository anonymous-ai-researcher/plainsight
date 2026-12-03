"""H2b/H2c analysis on synthetic inputs."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_h2bc as A  # noqa: E402


def test_js_bits():
    p = np.array([0.5, 0.5, 0.0]); q = np.array([0.0, 0.0, 1.0])
    assert A.js_bits(p, p) == 0.0 and abs(A.js_bits(p, q) - 1.0) < 1e-12


def _rows(effect_i, n=80, n_rand=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        base = (0.9, 8.0); comp = (0.9, 2.0); chat = (0.9, 2.2); cue = (0.9, 2.1)
        cells = {}
        for X, clean in (("i", chat), ("icue", cue), ("ii", comp), ("iii", base)):
            eff = effect_i if X == "i" else 0.0
            cells[f"{X}|0"] = (clean[0], clean[1] * math.exp(eff + 0.02 * rng.standard_normal()))
            for r in range(n_rand):
                cells[f"{X}_rand{r}|0"] = (clean[0], clean[1] * math.exp(0.02 * rng.standard_normal()))
        rows.append(dict(task=f"t{k % 8}", post_chat=chat, post_cue=cue, post_comp=comp, base_comp=base, cells=cells))
    return rows


def test_h2b_planted_effect_and_sign():
    meta = dict(chosen_layer=0, n_layers=1, d_model=4096,
                cosines={"0": dict(d_u=0.3, d_mu=0.2, d_dcue=0.9, d_dbase=0.5)})
    r = A.h2b_family(_rows(+0.3), meta, 3, 20000, 200, 0.01, 0.02, np.random.default_rng(1))
    assert r["interventions"]["i"]["h2b"] and abs(r["interventions"]["i"]["effect"]["est"] - 0.3) < 0.02
    assert not r["interventions"]["ii"]["h2b"]
    r = A.h2b_family(_rows(-0.3), meta, 3, 20000, 200, 0.01, 0.02, np.random.default_rng(1))
    assert not r["interventions"]["i"]["h2b"]                  # wrong sign: one-sided test does not pass
    assert abs(r["context_effect"]["est"] - math.log(2.0 / 2.2)) < 1e-9
    assert abs(r["cos_null99"] - 2.576 / 64) < 1e-12
