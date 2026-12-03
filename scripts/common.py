"""Shared helpers for phase 0 scripts."""
from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import yaml  # noqa: E402

from p0.tasks import Instance, build_instances  # noqa: E402


def load_config(path: str | None = None) -> dict:
    path = path or str(ROOT / "configs" / "phase0.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # Numeric thresholds must be numbers: PyYAML reads e.g. "1.0e9" (no sign in the exponent) as a string.
    for k, v in (cfg.get("preregistered") or {}).items():
        if k.startswith(("c2_", "c3_", "min_", "valid_")):
            try:
                cfg["preregistered"][k] = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"preregistered.{k} must be a number, got {v!r}")
    cfg["_root"] = str(ROOT)
    cfg["_config_path"] = path if path != str(ROOT / "configs" / "phase0.yaml") else None
    return cfg


def results_dir(cfg: dict) -> Path:
    p = Path(cfg["_root"]) / cfg["results_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def dose_keys(cfg: dict, family: str):
    """Virtual model keys for the dose response (design doc 3.5): weights base + alpha * (post - base).
    alpha = 0 and alpha = 1 are the base and post checkpoints themselves and are not repeated."""
    d = (cfg.get("dose") or {}).get(family)
    if not d:
        return []
    return [dose_key(d["post"], a) for a in d["alphas"] if a not in (0, 1)]


def dose_key(post: str, alpha: float) -> str:
    return f"dose_{post}_a{int(round(alpha * 100)):03d}"


def parse_dose_key(key: str):
    """'dose_instruct_final_a025' -> ('instruct_final', 0.25)."""
    assert key.startswith("dose_"), key
    post, a = key[len("dose_"):].rsplit("_a", 1)
    return post, int(a) / 100.0


def model_name(cfg: dict, family: str, key: str) -> str:
    fam = cfg["families"][family]
    if key == "base":
        return fam["base"]
    if key.startswith("dose_"):
        post, a = parse_dose_key(key)
        return f"interpolation(alpha={a:g}) of {fam['base']} -> {fam['post'][post]}"
    return fam["post"][key]


def all_model_keys(cfg: dict, family: str, dose: bool = True):
    keys = ["base"] + list(cfg["families"][family]["post"].keys())
    return keys + (dose_keys(cfg, family) if dose else [])


def family_tokenizer(cfg: dict, family: str):
    from p0.models import load_tokenizer
    fam = cfg["families"][family]
    return load_tokenizer(fam["tokenizer"], pad=fam.get("pad"))


def family_devices(device: str, n: int):
    """Devices for one model: `device` itself, or cuda:0..n-1 inside a job that was given n GPUs."""
    if n <= 1 or not str(device).startswith("cuda"):
        return device
    return [f"cuda:{i}" for i in range(n)]


def load_family_model(cfg: dict, family: str, key: str, device):
    """Load a checkpoint (or a dose-response interpolation) with the family's settings."""
    from p0.models import load_interpolated, load_model
    fam = cfg["families"][family]
    attn = fam.get("attn_implementation")
    if key.startswith("dose_"):
        post, a = parse_dose_key(key)
        return load_interpolated(fam["base"], fam["post"][post], a, device, cfg["dtype"], attn)
    return load_model(model_name(cfg, family, key), device, cfg["dtype"], attn_implementation=attn)


def gate_names(cfg: dict, family: str, key: str):
    """Checkpoints whose tokenizer and embedding must be checked before running `key`."""
    fam = cfg["families"][family]
    if key.startswith("dose_"):
        post, _ = parse_dose_key(key)
        return [fam["base"], fam["post"][post]]
    return [model_name(cfg, family, key)]


def purge_from_cache(name: str) -> int:
    """Delete one repository's downloaded files from the Hugging Face cache (all revisions); returns bytes freed.
    Used after scoring the largest checkpoints (families.<f>.purge_after_scoring), whose weights are not needed by any
    later phase-1 step; only their scores are kept."""
    from huggingface_hub import scan_cache_dir
    from p0.models import split_ref
    repo, _ = split_ref(name)
    info = scan_cache_dir()
    hashes = [r.commit_hash for rp in info.repos if rp.repo_id == repo for r in rp.revisions]
    if not hashes:
        return 0
    strategy = info.delete_revisions(*hashes)
    freed = strategy.expected_freed_size
    strategy.execute()
    return freed


# ------------------------------------------------------------------------------------------ lineage gate
LINEAGE_MATRIX_SKIP = ("model.norm.weight",)   # 1-D norm weights stay similar even between unrelated models


def lineage_verdict(report: dict, min_cos: float):
    """Per post key: median over the checked weight matrices of the median row-wise cosine to the base, and pass
    if it is at least min_cos (fine-tuned descendants: about 0.9 or more; unrelated models: about 0)."""
    out = {}
    for key, rec in report.get("posts", {}).items():
        cos = [v["cos_med"] for k, v in rec["tensors"].items()
               if not v.get("missing") and k not in LINEAGE_MATRIX_SKIP]
        med = float(sorted(cos)[len(cos) // 2]) if cos else float("nan")
        out[key] = {"median_cos": med, "n_tensors": len(cos), "pass": bool(cos) and med >= min_cos}
    return out


def require_lineage(cfg: dict, family: str, keys=None):
    """Abort unless results/diagnostics/lineage_<family>.json exists for the configured base and shows every
    post-trained checkpoint in `keys` descending from it. Off unless the config has lineage.required: true.
    (Phase 0 used an unrelated base revision for OLMo 2 1B before this check existed; the pilot report R3-R6.)"""
    L = cfg.get("lineage") or {}
    if not L.get("required"):
        return None
    fam = cfg["families"][family]
    f = results_dir(cfg) / "diagnostics" / f"lineage_{family}.json"
    hint = f"run: python scripts/check_lineage.py --family {family}" + \
        (f" --config {cfg['_config_path']}" if cfg.get("_config_path") else "")
    if not f.exists():
        raise SystemExit(f"[lineage] {f} missing; {hint}")
    rep = json.loads(f.read_text())
    if rep.get("base") != fam["base"]:
        raise SystemExit(f"[lineage] {f} was made for base {rep.get('base')}, config has {fam['base']}; {hint}")
    verdict = lineage_verdict(rep, float(L.get("min_cos", 0.5)))
    posts = set()
    for k in (keys or fam["post"]):
        if k == "base":
            continue
        posts.add(parse_dose_key(k)[0] if k.startswith("dose_") else k)
    for k in sorted(posts):
        if k not in verdict:
            raise SystemExit(f"[lineage] {k} not in {f}; {hint}")
        if not verdict[k]["pass"]:
            raise SystemExit(f"[lineage] {family}/{k} does not descend from {fam['base']} "
                             f"(median row cosine {verdict[k]['median_cos']:.3f}); fix the base revision first")
    return verdict


def instances(cfg: dict, lang: str = "en"):
    """English: every instance of the config. Other languages (H2a): the conjugate tier-1 and tier-2 instances,
    with the entity names of data/h2/conjugate_entities.json."""
    if lang == "en":
        return build_instances(cfg)
    from p0.conjugate import build_conjugate_instances
    names = json.loads((ROOT / "data" / "h2" / "conjugate_entities.json").read_text())["names"][lang]
    return build_conjugate_instances(cfg, lang, names)


def write_jsonl_gz(path: Path, rows):
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl_gz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


# ------------------------------------------------------------------------------------------ family-level preparation
def system_prompt(cfg: dict, family: str):
    """Family override first (families.<f>.system_prompt), then the global default."""
    fam = cfg["families"][family]
    return fam["system_prompt"] if "system_prompt" in fam else cfg.get("system_prompt")


def family_terminators(cfg: dict, family: str, tok):
    """Terminator ids for a family: from the reference tokenizer and its chat template, plus the eos ids of the
    family reference checkpoint's generation config (e.g. <|im_end|> for Olmo 3). One set for all models."""
    from p0.prompts import terminator_ids
    extra = []
    try:
        from transformers import GenerationConfig
        from p0.models import split_ref
        repo, rev = split_ref(cfg["families"][family]["tokenizer"])
        g = GenerationConfig.from_pretrained(repo, **({"revision": rev} if rev else {}))
        e = g.eos_token_id
        extra = [e] if isinstance(e, int) else list(e or [])
    except Exception:
        pass
    return terminator_ids(tok, extra)


def prepare(cfg: dict, family: str, tok, ctx: str, insts, lang: str = "en"):
    """Render every instance in one context and compute candidates and the decision split.
    Returns a list of dicts: rendered, cands, prefix, ft_ids, ds_prompt (prompt ids + shared answer prefix).
    lang != "en": conjugate instances (H2a) rendered with conjugate.render_conj."""
    from p0.prompts import candidate_ids, decision_split, render
    sp = system_prompt(cfg, family)
    if lang != "en":
        from p0.conjugate import render_conj
    out = []
    for inst in insts:
        r = render(inst, ctx, tok, sp) if lang == "en" else render_conj(inst, lang, ctx, tok, sp)
        cands = candidate_ids(inst, r.answer_lead, tok)
        prefix, ft = decision_split(cands)
        out.append(dict(rendered=r, cands=cands, prefix=prefix, ft_ids=ft, ds_prompt=list(r.prompt_ids) + prefix))
    return out


def used_ids(prepared, term):
    s = set(int(t) for t in term)
    for p in prepared:
        s.update(p["rendered"].prompt_ids)
        for surf in p["cands"]:
            for ids in surf:
                s.update(ids)
    return s


def tokenizer_gate(cfg: dict, family: str, key: str, tok, used: set, out_path: Path):
    """Compare the checkpoint's own tokenizer with the family tokenizer before loading weights; abort on conflict."""
    from p0.models import load_model_config
    from p0.models import check_tokenizers, split_ref
    pad = [int(tok.pad_token_id)] if tok.pad_token_id is not None else []   # fed too; masked, so only rows matter
    reps = []
    for name in gate_names(cfg, family, key):
        repo, rev = split_ref(name)
        mc = load_model_config(repo, rev)
        rows = getattr(mc, "vocab_size", None) or getattr(getattr(mc, "text_config", None), "vocab_size")
        rep = check_tokenizers(tok, name, rows, used_ids=used, row_only_ids=pad)
        reps.append(rep)
        if not rep["ok"]:
            out_path.write_text(json.dumps(reps, indent=1, ensure_ascii=False))
            raise SystemExit(f"tokenizer check failed for {name}: {rep['issues']}")
    out_path.write_text(json.dumps(reps[0] if len(reps) == 1 else reps, indent=1, ensure_ascii=False))
    return reps[0] if len(reps) == 1 else reps
