"""Row-level view of the lineage comparison, to explain why the layer-0 query projection has a low median row cosine
to the base although its relative change is small (OLMo 2 1B: cosine 0.09 at relative difference 0.10).

For each post-trained checkpoint and each listed matrix it reports, over the rows of the base matrix:
  quantiles of the base row norms; the median row cosine (as in check_lineage.py); the cosine weighted by the
  squared base row norm; the share of the matrix's squared norm held by rows with cosine below 0.5; the median
  cosine and median relative change in each quartile of base row norm; the Spearman correlation between base row
  norm and row cosine; and the quantiles of the update row norms ||w_post - w_base||.
If the low median comes from many rows of small norm that a modest, fairly uniform update turns around, the weighted
cosine is high, the low-cosine rows hold a small share of the norm, the cosine rises with the row norm, and the update
row norms are similar across quartiles while the base row norms are not.

Offline, CPU only: reads the cached tensors through check_lineage.py's loader.
Usage: HF_HUB_OFFLINE=1 python scripts/diag_rows.py --config configs/phase1_pinned.yaml --family olmo2_1b
Writes <results_dir>/diagnostics/rows_<family>.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import check_lineage as L
from common import load_config, results_dir

MATRICES = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight", "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight", "model.layers.{mid}.self_attn.q_proj.weight",
            "model.layers.{last}.self_attn.q_proj.weight"]


KEEP_ROWS = ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight")


def _q(x, qs=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)):
    return {f"q{int(q * 100)}": float(np.quantile(x, q)) for q in qs}


def row_stats(a: torch.Tensor, b: torch.Tensor, keep_rows: bool = False, head_dim: int | None = None) -> dict:
    """a: base matrix, b: post matrix (rows = output units). keep_rows: also return the per-row arrays (base norm,
    update norm, cosine) for plotting. head_dim: also summarize rows in groups of head_dim (attention heads).
    The cosine of a row that is exactly zero is 0 by convention (torch's cosine_similarity), so exactly-zero rows are
    counted separately."""
    if a.shape != b.shape:
        n = min(a.shape[0], b.shape[0])
        a, b = a[:n], b[:n]
    a, b = a.double(), b.double()
    na = a.norm(dim=1).numpy()
    d = (b - a).norm(dim=1).numpy()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1).numpy()
    w = na ** 2
    rel_row = d / np.maximum(na, 1e-30)
    quart = np.quantile(na, [0.25, 0.5, 0.75])
    bins = np.digitize(na, quart)
    from scipy.stats import spearmanr
    zero_a, zero_b = (na == 0), (b.norm(dim=1).numpy() == 0)
    out = {
        "n_rows": int(a.shape[0]),
        "rel": float((b - a).norm() / a.norm()),
        "cos_median": float(np.median(cos)),
        "cos_weighted_by_sq_norm": float((w * cos).sum() / w.sum()),
        "share_of_sq_norm_in_rows_cos_below_0.5": float(w[cos < 0.5].sum() / w.sum()),
        "share_of_rows_cos_below_0.5": float((cos < 0.5).mean()),
        "spearman_rownorm_vs_cos": float(spearmanr(na, cos).correlation),
        "base_row_norm": _q(na),
        "update_row_norm": _q(d),
        "by_base_norm_quartile": [{"quartile": i + 1, "base_row_norm_median": float(np.median(na[bins == i])),
                                   "update_row_norm_median": float(np.median(d[bins == i])),
                                   "cos_median": float(np.median(cos[bins == i])),
                                   "rel_change_median": float(np.median(rel_row[bins == i]))} for i in range(4)],
        "n_zero_rows_base": int(zero_a.sum()), "n_zero_rows_post": int(zero_b.sum()),
        "n_zero_rows_both": int((zero_a & zero_b).sum()),
        "nonzero_rows_cos_median": float(np.median(cos[~zero_a])) if (~zero_a).any() else float("nan"),
    }
    if head_dim and a.shape[0] % head_dim == 0:
        h = a.shape[0] // head_dim
        out["heads"] = {"head_dim": head_dim,
                        "base_row_norm_median": [float(np.median(na[i * head_dim:(i + 1) * head_dim])) for i in range(h)],
                        "update_row_norm_median": [float(np.median(d[i * head_dim:(i + 1) * head_dim])) for i in range(h)],
                        "cos_median": [float(np.median(cos[i * head_dim:(i + 1) * head_dim])) for i in range(h)]}
    if keep_rows:
        out["rows"] = {"base_norm": [float(x) for x in na], "update_norm": [float(x) for x in d],
                       "cos": [float(x) for x in cos]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    fam = cfg["families"][args.family]
    bdir = L.local_dir(fam["base"])
    bidx = L.tensor_index(bdir)
    import json as _j
    cfgj = _j.loads((bdir / "config.json").read_text())
    n_layers = cfgj["num_hidden_layers"]
    names = [m.format(mid=n_layers // 2, last=n_layers - 1) for m in MATRICES]
    out = {"family": args.family, "base": fam["base"], "n_layers": n_layers, "posts": {}}
    base = {k: L.load(bidx, k) for k in names}
    for key, name in fam["post"].items():
        pidx = L.tensor_index(L.local_dir(name))
        rec = {"name": name, "matrices": {}}
        for k in names:
            a, b = base[k], L.load(pidx, k)
            if a is None or b is None:
                rec["matrices"][k] = {"missing": True}
                continue
            hd = cfgj.get("head_dim") or cfgj["hidden_size"] // cfgj["num_attention_heads"]
            rec["matrices"][k] = row_stats(a, b, keep_rows=k in KEEP_ROWS,
                                           head_dim=hd if ("q_proj" in k or "k_proj" in k) else None)
            s = rec["matrices"][k]
            print(f"{args.family:10s} {key:15s} {k:44s} rel {s['rel']:.3f}  cos_med {s['cos_median']:.3f}  "
                  f"cos_w {s['cos_weighted_by_sq_norm']:.3f}  share<0.5 {s['share_of_sq_norm_in_rows_cos_below_0.5']:.3f}"
                  f"  rho {s['spearman_rownorm_vs_cos']:.2f}", flush=True)
        out["posts"][key] = rec
    d = results_dir(cfg) / "diagnostics"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"rows_{args.family}.json").write_text(json.dumps(out, indent=1))
    print("wrote", d / f"rows_{args.family}.json")


if __name__ == "__main__":
    main()
