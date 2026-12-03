"""A11: the A8 operating points on full sampled answers (preregistration/PREREG_A11.md).

For one family, the 28 confirmation tasks (completion format), n_samples sampled continuations per prompt under each
method, decoded until a terminator or max_new tokens:
  (T, min_p act at the decision step only, as in A8; later tokens at T = 1. Secondary: temp_all, minp_all apply them
   at every generated token.)
  post     the post-trained model at T = 1
  steer    the A8 steering operating point (alpha times the registered A6 vector at the A7 layer, added to the residual
           at the decision position during the prompt's forward pass only; later tokens attend to the edited state
           through the cache, no other position is edited), then T = 1
  temp     the A8 temperature operating point, applied at every generated token
  minp     the A8 min-p operating point (temperature T, then min-p m), at every generated token
  base     the base model at T = 1 (reference)
A sample is valid if its tokens are one valid answer's tokens (after the shared answer prefix, as scored) followed by
a terminator; the answer's entity is recorded. Secondary lenient
parse: decoded text up to the first newline or punctuation equals a surface form (case-insensitive). Operating points are read from the A8 summary (not re-chosen).
Writes results_dir/gen/{family}__gen.jsonl.gz (per prompt and method: entity counts, n valid, n samples) and meta.
A11c (reported): --context chat runs the same design in the plain chat format at the A8 chat operating points, with
the chat discovery file; outputs gen/{family}__chat__gen.jsonl.gz.
Usage: python scripts/run_gen.py --config configs/gen.yaml --family olmo2_7b --device cuda:0 [--context chat]
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time

import torch

from common import (family_terminators, family_tokenizer, instances, load_config, load_family_model, prepare,
                    require_lineage, results_dir, tokenizer_gate, used_ids, write_jsonl_gz)
from p0.models import decoder_layers, layer_output_tensor
from p0.patching import _device_guard
from p0.scoring import _pad_left


def method_params(cell: str):
    """A8 cell name -> (alpha, T, min_p)."""
    m = re.match(r"steer_a(.+)$", cell)
    if m:
        return float(m.group(1)), 1.0, None
    m = re.match(r"temp_T(.+)$", cell)
    if m:
        return 0.0, float(m.group(1)), None
    m = re.match(r"minp_m(.+)_T(.+)$", cell)
    if m:
        return 0.0, float(m.group(2)), float(m.group(1))
    raise ValueError(cell)


def transform(z: torch.Tensor, T: float, min_p):
    lp = torch.log_softmax(z.float() / T, dim=-1)
    if min_p is not None:
        keep = lp >= lp.max(dim=-1, keepdim=True).values + torch.log(torch.tensor(min_p, device=lp.device))
        lp = torch.log_softmax(torch.where(keep, lp, torch.full_like(lp, -float("inf"))), dim=-1)
    return lp


def match_text(text: str, surfaces: list):
    """Lenient parse (secondary): the text up to the first of newline . , ! ; stripped and lower-cased, equal to one
    entity's surface form (surfaces: per entity, the lower-cased surface strings without the shared prefix)."""
    t = re.split(r"[\n.,!;]", text, maxsplit=1)[0].strip().lower()
    for e, ss in enumerate(surfaces):
        if t in ss:
            return e
    return None


def match(gen: list, cands: list, n_prefix: int, terms: set):
    """Entity index if gen = one surface form's tokens after the shared prefix, then a terminator; else None."""
    for e, surfs in enumerate(cands):
        for s in surfs:
            rest = list(s[n_prefix:])
            k = len(rest)
            if len(gen) > k and gen[:k] == rest and gen[k] in terms:
                return e
    return None


@torch.no_grad()
def sample(model, prompts, pad, device, n, T, min_p, max_new, terms, gen, layer=None, vec=None, every=False):
    """n samples for each prompt; returns, per prompt, a list of n token lists (up to and including a terminator).
    (T, min_p) act at the decision step only (as in A8), or at every step if every=True; other steps use T = 1."""
    ids, mask, _ = _pad_left(prompts, pad, device)
    ids, mask = ids.repeat_interleave(n, 0), mask.repeat_interleave(n, 0)
    hook = None
    if vec is not None:
        def h(_m, _i, out):
            x = layer_output_tensor(out)
            if x.shape[1] > 1:                       # the prompt's forward pass only: edit the decision position
                x[:, -1, :] += vec.to(x.device, x.dtype)
            return out
        hook = decoder_layers(model)[layer].register_forward_hook(h)
    try:
        with _device_guard(model):
            pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
            out = model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            if hook is not None:
                hook.remove(); hook = None
            pkv, z = out.past_key_values, out.logits[:, -1, :]
            B = ids.shape[0]
            toks = torch.zeros(B, 0, dtype=torch.long, device=ids.device)
            done = torch.zeros(B, dtype=torch.bool, device=ids.device)
            tt = torch.tensor(sorted(terms), device=ids.device)
            for step in range(max_new):
                lp = transform(z, T, min_p) if (step == 0 or every) else transform(z, 1.0, None)
                nxt = torch.multinomial(lp.exp(), 1, generator=gen).squeeze(1)
                nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
                toks = torch.cat([toks, nxt[:, None]], 1)
                done = done | torch.isin(nxt, tt)
                if bool(done.all()):
                    break
                mask = torch.cat([mask, torch.ones(B, 1, dtype=mask.dtype, device=mask.device)], 1)
                pos = pos[:, -1:] + 1
                out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos, past_key_values=pkv,
                            use_cache=True, logits_to_keep=1)
                pkv, z = out.past_key_values, out.logits[:, -1, :]
    finally:
        if hook is not None:
            hook.remove()
    res = []
    for r in range(B):
        g = toks[r].tolist()
        cut = next((i for i, t in enumerate(g) if t in terms), None)
        res.append(g if cut is None else g[:cut + 1])
    return [res[i * n:(i + 1) * n] for i in range(len(prompts))]


def kv_chunk(model, device, max_len: int, n: int, frac: float = 0.5) -> int:
    """Samples per forward batch that fit in frac of the free memory (KV cache of max_len tokens, x1.5 slack)."""
    if not str(device).startswith("cuda"):
        return n
    c = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    kvh = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    per = 2 * c.num_hidden_layers * kvh * hd * 2 * max_len * 1.5
    free = torch.cuda.mem_get_info(torch.device(device))[0]
    return int(max(1, min(n, frac * free // per)))


def main():
    from p0.reserve import reserve_gpu_memory
    reserve_gpu_memory()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--context", default="base", choices=["base", "chat"],
                    help="base = completion format (A11); chat = plain chat format (A11c, reported)")
    ap.add_argument("--limit", type=int, default=None, help="quick tests: first N prompts (*_test files)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    G, A7 = cfg["gen"], cfg["a7"]
    fam = a.family
    post_key = cfg["families"][fam]["main_post"]
    layer = A7["layers"][fam]["steer"]
    rd = results_dir(cfg)
    out_dir = rd / "gen"
    out_dir.mkdir(exist_ok=True)
    ctx = a.context
    tag = "" if ctx == "base" else f"__{ctx}"
    sfx = "_test" if a.limit else ""
    t0 = time.time()
    S = json.loads((rd.parent / G["pareto_results_dir"] / "analysis_pareto" / "summary_pareto.json").read_text())
    ops = {m: S["families"][fam][ctx]["operating_points"][m]["cell"] for m in ("steer", "temp", "minp")}
    require_lineage(cfg, fam, ["base", post_key])
    tok = family_tokenizer(cfg, fam)
    insts = [i for i in instances(cfg) if i.split == "confirm"]
    if a.limit:
        insts = insts[:a.limit]
    P = prepare(cfg, fam, tok, ctx, insts)
    terms = set(int(t) for t in family_terminators(cfg, fam, tok))
    used = used_ids(P, terms)
    for key in ("base", post_key):
        tokenizer_gate(cfg, fam, key, tok, used, out_dir / f"{fam}{tag}__gen_tokcheck_{key}.json")
    disc = rd.parent / A7["discovery_results_dir"] / "budget" / f"{fam}__{post_key}__{ctx}__discovery.pt"
    basis = torch.load(disc, weights_only=False)["basis"]
    u, mu = basis[layer]["U"][:, 0].float(), basis[layer]["mu"].float()
    v = (u @ mu) * u
    gen = torch.Generator(device=a.device if a.device.startswith("cuda") else "cpu").manual_seed(cfg["seed"] + 1111)
    n, mx, bs, pad = int(G["n_samples"]), int(G["max_new"]), int(G["prompt_batch"]), tok.pad_token_id
    rows = {i: {"uid": x.uid, "task": x.task, "template_id": x.template_id, "n_entities": len(P[i]["cands"]),
                "methods": {}} for i, x in enumerate(insts)}

    surf = []
    for p in P:
        k = len(p["prefix"])
        surf.append([set(tok.decode(ids[k:]).strip().lower() for ids in ents) for ents in p["cands"]])

    def tally(ents):
        cnt = {}
        for e in ents:
            if e is not None:
                cnt[str(e)] = cnt.get(str(e), 0) + 1
        return cnt

    max_len = max(len(p["ds_prompt"]) for p in P) + mx

    def run(model, name, alpha, T, min_p, every=False):
        ch = kv_chunk(model, a.device, max_len, n)
        for s in range(0, len(P), bs):
            idx = list(range(s, min(s + bs, len(P))))
            outs = [[] for _ in idx]
            for c0 in range(0, n, ch):
                part = sample(model, [P[i]["ds_prompt"] for i in idx], pad, a.device, min(ch, n - c0), T, min_p,
                              mx, terms, gen, layer=layer if alpha else None, vec=alpha * v if alpha else None,
                              every=every)
                for o, q in zip(outs, part):
                    o.extend(q)
            for i, gs in zip(idx, outs):
                c1 = tally([match(g, P[i]["cands"], len(P[i]["prefix"]), terms) for g in gs])
                c2 = tally([match_text(tok.decode([t for t in g if t not in terms]), surf[i]) for g in gs])
                rows[i]["methods"][name] = {"counts": c1, "n_valid": sum(c1.values()), "n": len(gs),
                                            "counts_text": c2, "n_valid_text": sum(c2.values()),
                                            "ex": [tok.decode(g) for g in gs[:3]]}
        print(f"[{name}] {len(P)} prompts, chunk {ch}, {time.time() - t0:.0f}s", flush=True)

    post = load_family_model(cfg, fam, post_key, a.device)
    run(post, "post", 0.0, 1.0, None)
    for m in ("steer", "temp", "minp"):
        al, T, mp = method_params(ops[m])
        run(post, m, al, T, mp)
    for m in ("temp", "minp"):                     # secondary: the same (T, min_p) at every generated token
        al, T, mp = method_params(ops[m])
        run(post, f"{m}_all", al, T, mp, every=True)
    del post
    gc.collect()
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    base = load_family_model(cfg, fam, "base", a.device)
    run(base, "base", 0.0, 1.0, None)
    write_jsonl_gz(out_dir / f"{fam}{tag}__gen{sfx}.jsonl.gz", [rows[i] for i in range(len(P))])
    (out_dir / f"{fam}{tag}__gen_meta{sfx}.json").write_text(json.dumps(dict(
        family=fam, context=ctx, post=post_key, layer=layer, operating_points=ops, n_samples=n, max_new=mx,
        steer_norm=float(v.norm()), n_prompts=len(P), seconds=time.time() - t0), indent=1))
    print(f"[done] gen {fam} {ctx}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
