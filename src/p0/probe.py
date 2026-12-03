"""Linear probes for H2c (prefix identity at the decision position; preregistration/PREREG_H2.md).

A multinomial logistic regression with an L2 penalty, cross-validated by task (folds of whole tasks), on the top
principal components of the training fold. The true labels and n_perm label permutations (within task) are fitted
together as one batched model, so that the permutation null costs one fit on a GPU.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch


def task_folds(groups: Sequence, n_folds: int) -> List[np.ndarray]:
    """Fold f holds out the tasks sorted(set(groups))[f::n_folds]; returns test masks."""
    g = np.asarray(groups)
    tasks = sorted(set(groups))
    return [np.isin(g, tasks[f::n_folds]) for f in range(n_folds)]


def permute_within(y: np.ndarray, groups: Sequence, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """[n_perm, n] label permutations, each shuffling the labels within every group."""
    g = np.asarray(groups)
    out = np.empty((n_perm, len(y)), dtype=np.int64)
    for p in range(n_perm):
        yp = y.copy()
        for t in np.unique(g):
            idx = np.where(g == t)[0]
            yp[idx] = y[rng.permutation(idx)]
        out[p] = yp
    return out


def _features(Xtr: torch.Tensor, Xte: torch.Tensor, n_pc: int):
    mu = Xtr.mean(0, keepdim=True)
    A = Xtr - mu
    k = min(n_pc, A.shape[0] - 1, A.shape[1])
    _, _, Vh = torch.linalg.svd(A, full_matrices=False)
    V = Vh[:k].T
    Ztr, Zte = A @ V, (Xte - mu) @ V
    sd = Ztr.std(0, keepdim=True).clamp_min(1e-6)
    return Ztr / sd, Zte / sd


def fit_predict(Ztr: torch.Tensor, Ytr: torch.Tensor, Zte: torch.Tensor, n_cls: int, lam: float,
                steps: int = 300, lr: float = 0.05) -> torch.Tensor:
    """Batched multinomial logistic regression. Ytr [P, n_tr] (P label sets). Returns predictions [P, n_te]."""
    P = Ytr.shape[0]
    W = torch.zeros(P, Ztr.shape[1], n_cls, device=Ztr.device, requires_grad=True)
    b = torch.zeros(P, 1, n_cls, device=Ztr.device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        logits = torch.einsum("nk,pkc->pnc", Ztr, W) + b
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, n_cls), Ytr.reshape(-1), reduction="sum") / Ztr.shape[0]
        loss = loss + lam * (W ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (torch.einsum("nk,pkc->pnc", Zte, W) + b).argmax(-1)


def probe_cv(X: torch.Tensor, y: np.ndarray, groups: Sequence, n_folds: int = 5, n_perm: int = 1000,
             lams=(1e-3, 1e-2, 1e-1, 1.0), n_pc: int = 64, seed: int = 0, steps: int = 300) -> Dict:
    """Cross-validated accuracy of the true labels and of n_perm within-group permutations.
    The L2 strength is chosen for each outer fold by an inner cross-validation over the training tasks (true labels)."""
    dev = X.device
    X = X.float()
    n_cls = int(y.max()) + 1
    rng = np.random.default_rng(seed)
    Yall = np.concatenate([y[None], permute_within(y, groups, n_perm, rng)])          # [1 + n_perm, n]
    Yall_t = torch.tensor(Yall, device=dev)
    correct = torch.zeros(Yall.shape[0], device=dev)
    chosen = []
    g = np.asarray(groups)
    for te in task_folds(groups, n_folds):
        tr = ~te
        Xtr, Xte = X[torch.tensor(tr, device=dev)], X[torch.tensor(te, device=dev)]
        # inner selection of the L2 strength on the training tasks
        inner = task_folds(g[tr], min(4, len(set(g[tr]))))
        score = []
        for lam in lams:
            c = 0
            for ite in inner:
                itr = ~ite
                Z1, Z2 = _features(Xtr[torch.tensor(itr, device=dev)], Xtr[torch.tensor(ite, device=dev)], n_pc)
                yt = torch.tensor(y[tr][itr], device=dev)[None]
                pred = fit_predict(Z1, yt, Z2, n_cls, lam, steps)
                c += int((pred[0] == torch.tensor(y[tr][ite], device=dev)).sum())
            score.append(c)
        lam = lams[int(np.argmax(score))]
        chosen.append(lam)
        Ztr, Zte = _features(Xtr, Xte, n_pc)
        pred = fit_predict(Ztr, Yall_t[:, torch.tensor(tr, device=dev)], Zte, n_cls, lam, steps)
        correct += (pred == Yall_t[:, torch.tensor(te, device=dev)]).float().sum(1)
    acc = (correct / len(y)).cpu().numpy()
    true, null = float(acc[0]), acc[1:]
    return {"acc": true, "null_mean": float(null.mean()), "null_q99": float(np.quantile(null, 0.99)),
            "null_sd": float(null.std(ddof=1)), "null_max": float(null.max()),
            "p": float((1 + np.sum(null >= true)) / (1 + len(null))), "lams": chosen, "chance": 1.0 / n_cls}
