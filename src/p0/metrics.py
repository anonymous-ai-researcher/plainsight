"""Hill numbers, the 2x2 Shapley decomposition, and small helpers. Pure numpy, unit-tested."""
from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def logsumexp(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x)
    if not np.isfinite(m):
        return float(m)
    return float(m + np.log(np.sum(np.exp(x - m))))


def within_set(logp: Sequence[float]) -> np.ndarray:
    """q(v) = P(v) / sum_v P(v) from log P(v)."""
    lp = np.asarray(logp, dtype=np.float64)
    return np.exp(lp - logsumexp(lp))


def valid_mass(logp: Sequence[float]) -> float:
    return float(np.exp(logsumexp(np.asarray(logp, dtype=np.float64))))


def entropy(q: np.ndarray) -> float:
    q = q[q > 0]
    return float(-np.sum(q * np.log(q)))


def hill1(logp: Sequence[float]) -> float:
    """Effective number of answers, exp(H(q))."""
    return math.exp(entropy(within_set(logp)))


def hill2(logp: Sequence[float]) -> float:
    q = within_set(logp)
    return float(1.0 / np.sum(q ** 2))


def tv(p: Sequence[float], q: Sequence[float]) -> float:
    return 0.5 * float(np.sum(np.abs(np.asarray(p) - np.asarray(q))))


def shapley_2x2(L_bb: float, L_ba: float, L_ab: float, L_aa: float) -> Dict[str, float]:
    """Decompose G = L(base,c_base) - L(post,c_al).

    L_xy: x in {b: base weights, a: post weights}, y in {b: base context, a: chat context}.
    Context share and weight share are Shapley values over the two factors; they sum exactly to G.
    """
    G = L_bb - L_aa
    ctx = 0.5 * ((L_bb - L_ba) + (L_ab - L_aa))
    wts = 0.5 * ((L_bb - L_ab) + (L_ba - L_aa))
    inter = L_bb - L_ba - L_ab + L_aa
    return {"G": G, "context": ctx, "weights": wts, "interaction": inter}


def affine_fit(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """y = gamma * x + c by least squares; returns gamma, intercept, R^2 and Spearman rho."""
    from scipy.stats import spearmanr

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0:
        return {"gamma": float("nan"), "intercept": float("nan"), "r2": float("nan"), "spearman": float("nan")}
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rho = spearmanr(x, y).correlation
    return {"gamma": float(coef[0]), "intercept": float(coef[1]), "r2": float(r2), "spearman": float(rho)}
