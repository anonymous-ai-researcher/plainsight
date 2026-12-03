"""Is a post checkpoint the base checkpoint up to a permutation (and sign) of the hidden dimensions?

Motivation (2026-11-25): for OLMo 2 1B, base vs Instruct gives row-wise cosine ~0 for every weight matrix while the
final-norm weight vectors still have cosine 0.99. That pattern is what a permuted hidden basis produces (a
function-preserving relabelling of residual dimensions, e.g. from a checkpoint-format conversion); truly unrelated
models would also differ in the norm weights.

Method: read the token-embedding matrices from the raw safetensors (no transformers loading), standardize each hidden
dimension (column) across the vocabulary, and correlate every base column with every post column (d x d). For a
pure permutation, each base column has one post column with |corr| ~ 1 and the argmax mapping is one-to-one.
Also prints the tensor names stored in each checkpoint (the OLMo 2 1B SFT/DPO files use different names).

Usage:  python scripts/check_permutation.py --family olmo2_1b [--posts sft,dpo,final]
Output: results/diagnostics/permutation_<family>.json  (+ perm_<family>_<post>.npy when a permutation is found)
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from check_lineage import local_dir, tensor_index, load
from common import load_config, model_name, results_dir

EMBED_HINTS = ("embed_tokens.weight", "wte.weight", "embeddings.weight", "word_embeddings.weight", "emb")


def find_embed_key(index: dict):
    for h in EMBED_HINTS:
        ks = [k for k in index if k.endswith(h) or h in k]
        if ks:
            return sorted(ks, key=len)[0]
    return None


def standardize(E: torch.Tensor) -> torch.Tensor:
    E = E - E.mean(0, keepdim=True)
    return E / E.norm(dim=0, keepdim=True).clamp_min(1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--family", required=True)
    ap.add_argument("--posts", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    fam = cfg["families"][a.family]
    posts = a.posts.split(",") if a.posts else list(fam["post"])
    od = results_dir(cfg) / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)

    bidx = tensor_index(local_dir(model_name(cfg, a.family, "base")))
    bkey = find_embed_key(bidx)
    Eb = load(bidx, bkey)
    print(f"[perm] base embedding {bkey} {tuple(Eb.shape)}; base has {len(bidx)} tensors, e.g. {sorted(bidx)[:4]}")
    out = {"family": a.family, "base_embed_key": bkey, "base_keys_sample": sorted(bidx)[:40], "posts": {}}
    for key in posts:
        name = model_name(cfg, a.family, key)
        pidx = tensor_index(local_dir(name))
        pkey = find_embed_key(pidx)
        rec = {"name": name, "n_tensors": len(pidx), "keys_sample": sorted(pidx)[:40], "embed_key": pkey}
        print(f"[perm] {key}: {len(pidx)} tensors, e.g. {sorted(pidx)[:6]}")
        if pkey is None:
            print(f"[perm] {key}: no embedding tensor found"); out["posts"][key] = rec; continue
        Ep = load(pidx, pkey)
        n = min(Eb.shape[0], Ep.shape[0])
        if Eb.shape[1] != Ep.shape[1]:
            # a fused or transposed layout: try the transpose
            if Ep.shape[0] == Eb.shape[1]:
                Ep = Ep.T
                n = min(Eb.shape[0], Ep.shape[0])
        if Eb.shape[1] != Ep.shape[1]:
            print(f"[perm] {key}: embedding shapes differ {tuple(Eb.shape)} vs {tuple(Ep.shape)}")
            rec["shape_mismatch"] = [list(Eb.shape), list(Ep.shape)]; out["posts"][key] = rec; continue
        A, B = standardize(Eb[:n]), standardize(Ep[:n])
        C = (A.T @ B).numpy()                                    # d x d column correlations
        diag = float(np.mean(np.diag(C)))
        best = np.abs(C).argmax(1)
        best_val = np.abs(C)[np.arange(C.shape[0]), best]
        bijective = len(set(best.tolist())) == C.shape[0]
        signs = np.sign(C[np.arange(C.shape[0]), best])
        rec.update({"identity_mean_corr": diag, "best_abs_corr_median": float(np.median(best_val)),
                    "best_abs_corr_min": float(best_val.min()),
                    "frac_best_above_0.9": float((best_val > 0.9).mean()),
                    "best_mapping_is_bijective": bool(bijective),
                    "frac_identity": float((best == np.arange(C.shape[0])).mean()),
                    "frac_negative_sign": float((signs < 0).mean())})
        print(f"[perm] {key}: identity corr {diag:.4f} | best |corr| median {np.median(best_val):.4f} "
              f"min {best_val.min():.4f} | >0.9: {100 * (best_val > 0.9).mean():.1f}% | one-to-one {bijective} | "
              f"identity {100 * (best == np.arange(C.shape[0])).mean():.1f}% | negative {100 * (signs < 0).mean():.1f}%")
        if bijective and (best_val > 0.9).mean() > 0.99 and not (best == np.arange(C.shape[0])).all():
            f = od / f"perm_{a.family}_{key}.npy"
            np.save(f, np.stack([best, signs]).astype(np.int64))
            rec["perm_file"] = str(f)
            print(f"[perm] {key}: permutation found and saved to {f}")
        out["posts"][key] = rec
    f = od / f"permutation_{a.family}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"[perm] wrote {f}")


if __name__ == "__main__":
    main()
