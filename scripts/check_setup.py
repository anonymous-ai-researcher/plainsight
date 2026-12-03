"""Step 1 sanity check, no GPU needed: environment, Hugging Face access, tokenizers, rendered prompts,
candidate tokenization, terminator tokens, and the instance counts.

Usage: python scripts/check_setup.py
Writes results/setup_check.json and prints a short report. Fix every FAIL before running anything else.
"""
from __future__ import annotations

import json
from collections import Counter

from common import (all_model_keys, family_terminators, family_tokenizer, instances, load_config, model_name, prepare,
                    results_dir, system_prompt, tokenizer_gate, used_ids)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--offline", action="store_true", help="skip Hugging Face hub access checks (local paths)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    report = {"checks": [], "families": {}}

    def check(name, ok, detail=""):
        report["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    import torch
    import transformers
    check("torch", True, torch.__version__)
    import re
    ver = tuple(int(x) for x in re.findall(r"\d+", transformers.__version__)[:2])
    check("transformers>=4.57 (needed for Olmo 3)", ver >= (4, 57), transformers.__version__)
    from p0.viz import FONT_DIR
    check("figure fonts bundled", any(FONT_DIR.glob("FiraSans-*.ttf")), str(FONT_DIR))
    check("cuda available", torch.cuda.is_available(), f"{torch.cuda.device_count()} GPUs")

    insts = instances(cfg)
    cnt = Counter((i.tier, i.family, i.task) for i in insts)
    report["instances"] = {f"{k[0]}/{k[1]}/{k[2]}": v for k, v in sorted(cnt.items())}
    check("instances built", len(insts) > 0, f"{len(insts)} instances, {len(cnt)} tasks")

    from huggingface_hub import model_info
    for fam, fc in cfg["families"].items():
        famrep = {}
        for key in ([] if a.offline else ["base"] + list(fc["post"])):
            name = model_name(cfg, fam, key)
            try:
                from p0.models import split_ref
                repo, rev = split_ref(name)
                info = model_info(repo, revision=rev)
                check(f"hub access {name}", True, info.sha[:8] if info.sha else "")
            except Exception as e:
                check(f"hub access {name}", False, str(e)[:200])
        tok = family_tokenizer(cfg, fam)
        term = family_terminators(cfg, fam, tok)
        famrep["terminators"] = [(t, tok.decode([t])) for t in term]
        famrep["system_prompt"] = system_prompt(cfg, fam)
        check(f"{fam}: chat template present", tok.chat_template is not None)
        from p0.prompts import chat_suffix_texts
        eots = sorted({tok(sfx, add_special_tokens=False)["input_ids"][0] for sfx in chat_suffix_texts(tok) if sfx})
        check(f"{fam}: chat end-of-turn tokens in terminators", all(e in term for e in eots),
              str([(e, tok.decode([e])) for e in eots]))
        try:
            prepared = {ctx: prepare(cfg, fam, tok, ctx, insts) for ctx in cfg["contexts"]}
        except Exception as e:  # e.g. a chat template that rejects a system message
            check(f"{fam}: prompts render in every context", False, str(e)[:300])
            continue
        # Beginning-of-sequence audit: which formats start with the tokenizer's BOS (recorded, not judged).
        bos = tok.bos_token_id
        famrep["starts_with_bos"] = {ctx: (bos is not None and bool(prepared[ctx]) and
                                           prepared[ctx][0]["rendered"].prompt_ids[:1] == [bos])
                                     for ctx in cfg["contexts"]}
        famrep["pad_token"] = (tok.pad_token_id, tok.pad_token)
        used = set().union(*(used_ids(p, term) for p in prepared.values()))
        gate_dir = results_dir(cfg) / "setup_tokcheck"
        gate_dir.mkdir(exist_ok=True)
        for key in all_model_keys(cfg, fam):
            try:
                rep = tokenizer_gate(cfg, fam, key, tok, used, gate_dir / f"{fam}__{key}.json")
                reps = rep if isinstance(rep, list) else [rep]
                check(f"{fam}/{key}: tokenizer gate", True,
                      f"{sum(len(r['vocab_conflicts']) for r in reps)} unused vocab conflicts, 0 used")
            except SystemExit as e:
                check(f"{fam}/{key}: tokenizer gate", False, str(e)[:300])
        samples = {}
        seen = set()
        for ctx in cfg["contexts"]:
            for inst, p in zip(insts, prepared[ctx]):
                if (inst.task, ctx) in seen:
                    continue
                seen.add((inst.task, ctx))
                r = p["rendered"]
                flat = [tuple(ids) for surf in p["cands"] for ids in surf]
                dup = len(flat) - len(set(flat))
                samples[f"{inst.task}/{ctx}"] = {
                    "text_tail": r.text[-300:], "n_prompt_tokens": len(r.prompt_ids),
                    "max_answer_tokens": max(len(x) for x in flat), "duplicate_surfaces": dup,
                    "decision_prefix": tok.decode(p["prefix"]), "n_first_divergence_tokens": len(p["ft_ids"])}
                if dup:
                    check(f"{fam}/{inst.task}/{ctx}: distinct surfaces", False, f"{dup} duplicates")
                if len(p["ft_ids"]) < 2 and len(inst.entities) > 1:
                    check(f"{fam}/{inst.task}/{ctx}: answers diverge at the decision position", False,
                          f"only {len(p['ft_ids'])} divergence token")
        famrep["samples"] = samples
        report["families"][fam] = famrep
        print(f"--- {fam} chat prompt example ---\n{samples[next(iter(samples))]['text_tail']}\n---")
    out = results_dir(cfg) / "setup_check.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    n_fail = sum(not c["ok"] for c in report["checks"])
    print(f"\n{n_fail} FAIL(s). Report: {out}")


if __name__ == "__main__":
    main()
