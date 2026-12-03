"""Summary numbers for the paper's row-level paragraph, from rows_<family>.json (diag_rows.py with per-row arrays):
for the layer-0 query and key projections of each family's final checkpoint, the share of coordinates (rows) whose
base norm is in the low group (Otsu threshold on log norm, per matrix), and how often a coordinate that is small in
the query projection is also small in the key projection, against the rate for large query coordinates.
Usage: python scripts/rows_summary.py <diagnostics dir> [--out file.json]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0.figures import _otsu_log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("diag")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for f in sorted(Path(a.diag).glob("rows_*.json")):
        d = json.loads(f.read_text())
        post = "final" if "final" in d["posts"] else "instruct_final"
        M = d["posts"][post]["matrices"]
        q = np.array(M["model.layers.0.self_attn.q_proj.weight"]["rows"]["base_norm"])
        k = np.array(M["model.layers.0.self_attn.k_proj.weight"]["rows"]["base_norm"])
        tq, tk = _otsu_log(q), _otsu_log(k)
        sq, sk_rows = q < tq, k < tk
        # map each query coordinate to the key coordinate it is multiplied with (grouped-query attention: query
        # head h uses key head h // (n_q_heads / n_kv_heads); the coordinate within the head is the same)
        hd = M["model.layers.0.self_attn.q_proj.weight"]["heads"]["head_dim"]
        group = len(q) // len(k)
        idx = np.arange(len(q))
        sk = sk_rows[(idx // hd // group) * hd + idx % hd]
        res[d["family"]] = {"threshold_q": tq, "threshold_k": tk, "share_small_q": float(sq.mean()),
                            "share_small_k": float(sk_rows.mean()), "kv_group": int(group), "share_small_both": float((sq & sk).mean()),
                            "p_k_small_given_q_small": float(sk[sq].mean()),
                            "p_k_small_given_q_large": float(sk[~sq].mean()),
                            "gap_decades_q": float(np.log10(np.median(q[~sq]) / np.median(q[sq])))}
        print(d["family"], {k2: round(v, 3) for k2, v in res[d["family"]].items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
