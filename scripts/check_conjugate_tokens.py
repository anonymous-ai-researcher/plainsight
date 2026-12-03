"""Tokenization checks of the conjugate prompts (H2a) with each family's real tokenizer, every language, format, and
surface form. Offline; needs the tokenizer folders (fetch_meta.py output). The same three checks as for English:
  joint   prompt + answer encoded jointly equals prompt ids + answer ids (true token boundaries)
  term    answer + each terminator encodes as answer ids + [terminator] (the answer never merges with the stop)
  split   instances with at least two entities have at least two distinct first tokens at the decision position
Usage: python scripts/check_conjugate_tokens.py --meta /path/to/hf_meta_phase1 --out results_h2/tokcheck.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from common import load_config, system_prompt  # noqa: E402
from p0 import conjugate as C  # noqa: E402
from p0.models import load_tokenizer, split_ref  # noqa: E402
from p0.prompts import candidate_ids, decision_split, terminator_ids  # noqa: E402

FAMILIES = ("olmo2_1b", "olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b")
CONTEXTS = ("base", "chat", "chat_cue")


def check_family(cfg, fam, meta: Path, names, langs=C.LANGS, stride: int = 1):
    repo, _ = split_ref(cfg["families"][fam]["tokenizer"])
    tok = load_tokenizer(str(meta / repo))
    term = terminator_ids(tok)
    term_txt = {t: tok.decode([t]) for t in term}
    sp = system_prompt(cfg, fam)
    issues, n = [], {"instances": 0, "forms": 0}
    for L in langs:
        insts = C.build_conjugate_instances(cfg, L, names[L])
        for ctx in CONTEXTS:
            special = ctx == "base"
            for inst in insts[::stride]:
                r = C.render_conj(inst, L, ctx, tok, sp)
                cands = candidate_ids(inst, r.answer_lead, tok)
                _, ft = decision_split(cands)
                n["instances"] += 1
                if len(inst.entities) > 1 and len(ft) < 2:
                    issues.append(dict(kind="split", lang=L, ctx=ctx, uid=inst.uid, n_first=len(ft)))
                for (ename, forms), surf in zip(inst.entities, cands):
                    for form, ids in zip(forms, surf):
                        n["forms"] += 1
                        j = tok(r.text + r.answer_lead + form, add_special_tokens=special)["input_ids"]
                        if j != r.prompt_ids + ids:
                            issues.append(dict(kind="joint", lang=L, ctx=ctx, uid=inst.uid, form=form))
                        for t, tt in term_txt.items():
                            jt = tok(r.answer_lead + form + tt, add_special_tokens=False)["input_ids"]
                            if jt != ids + [t]:
                                issues.append(dict(kind="term", lang=L, ctx=ctx, uid=inst.uid, form=form, term=tt))
    return {"family": fam, "tokenizer": repo, "counts": n, "n_issues": len(issues), "issues": issues[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "phase1_pinned.yaml"))
    ap.add_argument("--names", default=str(ROOT / "data" / "h2" / "conjugate_entities.json"))
    ap.add_argument("--out", default=str(ROOT / "results_h2" / "tokcheck.json"))
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--langs", default=None, help="comma-separated (default: all)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    names = json.loads(Path(a.names).read_text())["names"]
    langs = tuple(a.langs.split(",")) if a.langs else C.LANGS
    reps = [check_family(cfg, f, Path(a.meta), names, langs=langs, stride=a.stride) for f in a.families.split(",")]
    for r in reps:
        kinds = {}
        for i in r["issues"]:
            kinds[i["kind"]] = kinds.get(i["kind"], 0) + 1
        print(f"{r['family']}: {r['counts']}, issues {r['n_issues']} {kinds}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(reps, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
