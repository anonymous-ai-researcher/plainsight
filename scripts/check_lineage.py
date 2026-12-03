"""Lineage check: is each post-trained checkpoint actually derived from the configured base checkpoint?

Reads raw tensors straight from the cached safetensors files (no transformers loading, no conversion), so it also
rules out loader artifacts. For each (base, post) pair it reports, per tensor:
  rel      ||W_post - W_base|| / ||W_base||    (fine-tuning: typically << 0.1; unrelated models: ~1.0 to 1.4)
  cos_med  median row-wise cosine similarity  (fine-tuning: close to 1; unrelated models: ~0)
plus the resolved commit hash of every repository, and the branch list of each base repository (to locate the
true parent if the main branch is not it).

Usage:
  python scripts/check_lineage.py --family olmo2_1b
  python scripts/check_lineage.py --family olmo3_7b
Output: results/diagnostics/lineage_<family>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import load_config, model_name, results_dir

KEYS = ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight",
        "model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight",
        "model.layers.{mid}.self_attn.o_proj.weight", "model.layers.{mid}.mlp.up_proj.weight",
        "model.layers.{last}.mlp.down_proj.weight"]


_REMOTE = {}   # local path of a not-yet-downloaded shard -> (repo, revision, filename)


def local_dir(name: str, revision: str | None = None) -> Path:
    """Metadata of a checkpoint. For sharded checkpoints only the JSON files (including the shard index) are
    downloaded here; load() then fetches just the shards that hold the compared tensors (a few of the 14 to 29 shards
    of a 13B or 32B model). Unsharded checkpoints are downloaded whole."""
    p = Path(name)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download
    from p0.models import split_ref
    name, rev = split_ref(name)
    revision = revision or rev
    d = Path(snapshot_download(name, revision=revision, allow_patterns=["*.json"]))
    for idxname in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        if (d / idxname).exists():
            for fn in set(json.loads((d / idxname).read_text())["weight_map"].values()):
                _REMOTE[str(d / fn)] = (name, revision, fn)
            return d
    # some checkpoints (e.g. OLMo 2 1B SFT/DPO) ship only pytorch_model*.bin
    return Path(snapshot_download(name, revision=revision,
                                  allow_patterns=["*.json", "*.safetensors", "pytorch_model*.bin"]))


def _fetch(f: Path) -> Path:
    """Download a shard on first use (no-op if it is already local)."""
    if f.exists() or str(f) not in _REMOTE:
        return f
    from huggingface_hub import hf_hub_download
    repo, rev, fn = _REMOTE[str(f)]
    return Path(hf_hub_download(repo, fn, revision=rev))


def commit_of(name: str):
    if Path(name).exists():
        return "local"
    try:
        from huggingface_hub import HfApi
        from p0.models import split_ref
        repo, rev = split_ref(name)
        return HfApi().model_info(repo, revision=rev).sha
    except Exception as e:  # noqa: BLE001
        return f"unavailable: {e}"


_BIN_CACHE = {}


def _bin(f: Path) -> dict:
    if f not in _BIN_CACHE:
        _BIN_CACHE.clear()          # keep at most one .bin shard in memory
        _BIN_CACHE[f] = torch.load(str(f), map_location="cpu", weights_only=True)
    return _BIN_CACHE[f]


def tensor_index(d: Path) -> dict:
    """tensor name -> file, for safetensors (single or sharded) and pytorch_model*.bin checkpoints."""
    for idxname in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx = d / idxname
        if idx.exists():
            return {k: d / v for k, v in json.loads(idx.read_text())["weight_map"].items()}
    out = {}
    from safetensors import safe_open
    for f in d.glob("*.safetensors"):
        with safe_open(str(f), "pt") as h:
            for k in h.keys():
                out[k] = f
    if not out:
        for f in d.glob("pytorch_model*.bin"):
            for k in _bin(f).keys():
                out[k] = f
    return out


def load(index: dict, key: str):
    if key not in index:
        return None
    f = _fetch(Path(index[key]))
    if str(f).endswith(".bin"):
        return _bin(f)[key].float()
    from safetensors import safe_open
    with safe_open(str(f), "pt") as h:
        return h.get_tensor(key).float()


def compare(a, b):
    if a is None or b is None:
        return {"missing": True}
    if a.shape != b.shape:
        n = min(a.shape[0], b.shape[0])
        a, b = a[:n], b[:n]
    rel = float((a - b).norm() / (a.norm() + 1e-12))
    if a.dim() == 1:
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        return {"rel": rel, "cos_med": cos}
    rc = torch.nn.functional.cosine_similarity(a, b, dim=-1)
    w = a.norm(dim=-1) ** 2
    # Reported next to the median (the gate keeps using the median): rows of small or zero norm can make the median
    # row cosine low although the matrix barely changes (development log 8.18); a zero row has cosine 0.
    return {"rel": rel, "cos_med": float(rc.median()), "cos_w": float((w * rc).sum() / w.sum()),
            "zero_rows_base": int((a.norm(dim=-1) == 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--family", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    fam = cfg["families"][a.family]
    base_name = model_name(cfg, a.family, "base")
    bdir = local_dir(base_name)
    bidx = tensor_index(bdir)
    n_layers = max(int(k.split(".")[2]) for k in bidx if k.startswith("model.layers.")) + 1
    keys = [k.format(mid=n_layers // 2, last=n_layers - 1) for k in KEYS]
    base_t = {k: load(bidx, k) for k in keys}
    out = {"family": a.family, "base": base_name, "base_commit": commit_of(base_name), "n_layers": n_layers,
           "posts": {}}
    try:
        from huggingface_hub import list_repo_refs
        if not Path(base_name).exists():
            from p0.models import split_ref
            out["base_branches"] = sorted(b.name for b in list_repo_refs(split_ref(base_name)[0]).branches)
    except Exception as e:  # noqa: BLE001
        out["base_branches"] = f"unavailable: {e}"
    print(f"[lineage] base {base_name} commit {out['base_commit']} ({n_layers} layers)")
    for key in fam["post"]:
        name = model_name(cfg, a.family, key)
        pidx = tensor_index(local_dir(name))
        res = {k: compare(base_t[k], load(pidx, k)) for k in keys}
        out["posts"][key] = {"name": name, "commit": commit_of(name), "tensors": res}
        print(f"[lineage] {key:16s} {name}")
        for k, v in res.items():
            if v.get("missing"):
                print(f"           {k:45s} missing")
            else:
                print(f"           {k:45s} rel {v['rel']:.4f}  cos_med {v['cos_med']:.4f}")
    if isinstance(out.get("base_branches"), list):
        br = out["base_branches"]
        print(f"[lineage] base repo has {len(br)} branches; first {br[:3]} ... last {br[-5:]}")
    od = results_dir(cfg) / "diagnostics"
    od.mkdir(parents=True, exist_ok=True)
    f = od / f"lineage_{a.family}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"[lineage] wrote {f}")


if __name__ == "__main__":
    main()
