"""Phase 1 real-tokenizer battery: every family, every instance (phase-0 tasks, held-out tasks, single-answer
tasks), every context, every surface form."""
import json, sys, time
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from common import family_terminators, instances, load_config, prepare, system_prompt
from p0.models import load_tokenizer, auto_tokenizer, split_ref
from pathlib import Path

cfg = load_config("/tmp/phase1_local.yaml")
insts = instances(cfg)
fams = sys.argv[1].split(",") if len(sys.argv) > 1 else list(cfg["families"])
out = {}
for fam in fams:
    t0 = time.time()
    f = cfg["families"][fam]
    tok = load_tokenizer(f["tokenizer"], pad=f.get("pad"))
    term = family_terminators(cfg, fam, tok)
    rep = dict(n_inst=len(insts), terminators=[(t, tok.decode([t])) for t in term], bos=(tok.bos_token_id, tok.bos_token),
               pad=(tok.pad_token_id, tok.pad_token), system_prompt=system_prompt(cfg, fam), fail=Counter(), examples={},
               decision=Counter(), n_answers=0, own_tok_checked=[])
    P = {c: prepare(cfg, fam, tok, c, insts) for c in cfg["contexts"]}
    for c, Pc in P.items():
        rep["examples"][c] = {sp: Pc[[i.split for i in insts].index(sp)]["rendered"].text[-400:]
                              for sp in sorted({i.split for i in insts})}
        rep[f"starts_with_bos_{c}"] = Counter(bool(p["rendered"].prompt_ids[:1] == [tok.bos_token_id]) for p in Pc)
        for inst, p in zip(insts, Pc):
            r = p["rendered"]
            if len(inst.entities) > 1 and len(p["ft_ids"]) < 2:
                rep["fail"][f"decision<2:{c}:{inst.task}"] += 1
            rep["decision"][len(p["ft_ids"]) >= 2] += 1
            add = (c == "base")
            for surf in p["cands"]:
                for ids in surf:
                    rep["n_answers"] += 1
                    j = tok(r.text + tok.decode(ids), add_special_tokens=add)["input_ids"]
                    if j != r.prompt_ids + ids:
                        rep["fail"][f"joint!=separate:{c}:{inst.task}"] += 1
                    for t in term:
                        k = tok(r.text + tok.decode(ids) + tok.decode([t]), add_special_tokens=add)["input_ids"]
                        if k[: len(r.prompt_ids) + len(ids)] != r.prompt_ids + ids:
                            rep["fail"][f"merge-with-terminator:{c}:{inst.task}:{tok.decode([t])!r}"] += 1
    # each checkpoint's own tokenizer reproduces the prompts (where it ships tokenizer.json)
    for name in [f["base"]] + list(f["post"].values()):
        if not (Path(name) / "tokenizer.json").exists():
            continue
        own = auto_tokenizer(name)
        bad = 0
        for c, Pc in P.items():
            for p in Pc[::4]:
                if own(p["rendered"].text, add_special_tokens=(c == "base"))["input_ids"] != p["rendered"].prompt_ids:
                    bad += 1
        rep["own_tok_checked"].append((Path(name).name, bad))
        if bad:
            rep["fail"][f"own-tokenizer-differs:{Path(name).name}"] += bad
    rep["seconds"] = round(time.time() - t0)
    out[fam] = rep
    print(fam, "answers", rep["n_answers"], "fails", dict(rep["fail"]), "own", rep["own_tok_checked"], rep["seconds"], "s", flush=True)
json.dump({k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for k, v in out.items()},
          open(f"p1check/battery_{'_'.join(fams)}.json", "w"), indent=1, default=str)
