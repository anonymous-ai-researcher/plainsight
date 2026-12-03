"""Tokenization checks of the A7 confirmation tasks with each family's real tokenizer (offline; the tokenizer folders
of fetch_meta.py), in the completion format used by A7: joint and separate encoding agree, no answer merges with a
terminator, and every instance has at least two first tokens at the decision position.
Usage: python scripts/check_a7_tokens.py --meta /path/to/hf_meta_phase1 --out results_a7/tokcheck.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import load_config, prepare, system_prompt  # noqa: F401
from p0.models import load_tokenizer, split_ref
from p0.prompts import candidate_ids, decision_split, render, terminator_ids
from p0.tasks import build_instances

FAMILIES = ("olmo2_1b", "olmo2_7b", "olmo3_7b", "tulu3_8b", "qwen25_7b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--config", default="configs/a7.yaml")
    ap.add_argument("--out", default="results_a7/tokcheck.json")
    ap.add_argument("--contexts", default="base", help="comma-separated formats (A8 adds chat)")
    ap.add_argument("--families", default=",".join(FAMILIES), help="comma-separated (A9: olmo2_13b,olmo2_32b,gemma2_9b)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    insts = [i for i in build_instances(cfg) if i.split == "confirm"]
    reps = []
    for fam in a.families.split(","):
        repo, _ = split_ref(cfg["families"][fam]["tokenizer"])
        tok = load_tokenizer(str(Path(a.meta) / repo))
        term = {t: tok.decode([t]) for t in terminator_ids(tok)}
        issues, n_forms = [], 0
        for inst, ctx in ((i, c) for c in a.contexts.split(",") for i in insts):
            r = render(inst, ctx, tok, system_prompt(cfg, fam))
            cands = candidate_ids(inst, r.answer_lead, tok)
            _, ft = decision_split(cands)
            if len(ft) < 2:
                issues.append(dict(kind="split", uid=inst.uid, n_first=len(ft)))
            for (_, forms), surf in zip(inst.entities, cands):
                for form, ids in zip(forms, surf):
                    n_forms += 1
                    # BOS only where the rendered prompt has it (Tulu's chat template has none, its completion format has)
                    bos = (tok.bos_token_id is not None and r.prompt_ids[:1] == [tok.bos_token_id]
                           and not r.text.startswith(tok.bos_token or "\x00"))
                    joint = ([tok.bos_token_id] if bos else []) + tok(r.text + r.answer_lead + form,
                                                                      add_special_tokens=False)["input_ids"]
                    if joint != r.prompt_ids + ids:
                        issues.append(dict(kind="joint", uid=inst.uid, form=form))
                    for t, tt in term.items():
                        if tok(r.answer_lead + form + tt, add_special_tokens=False)["input_ids"] != ids + [t]:
                            issues.append(dict(kind="term", uid=inst.uid, form=form, term=tt))
        reps.append(dict(family=fam, contexts=a.contexts, n_instances=len(insts), n_forms=n_forms, n_issues=len(issues), issues=issues[:100]))
        print(f"{fam}: {len(insts)} instances, {n_forms} forms, issues {len(issues)} "
              f"{sorted({(i['kind'], i.get('form')) for i in issues})[:12]}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(reps, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
