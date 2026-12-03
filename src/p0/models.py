"""Model loading and access to decoder layers, final norm, and unembedding."""
from __future__ import annotations

from typing import List

import json

import torch


def split_ref(name: str):
    """'repo@revision' -> ('repo', 'revision'); a plain repo name or a local path -> (name, None).
    Used for checkpoints whose correct version is a branch rather than main (OLMo 2 1B base, see
    the pilot report R6)."""
    from pathlib import Path
    if "@" in name and not Path(name).exists():
        repo, rev = name.split("@", 1)
        return repo, rev
    return name, None


# Released checkpoints whose config.json carries a pre-release model_type for an architecture that transformers knows
# under its final name. Olmo-3-7B-RL-Zero-Mix (commit 73b2b1a5) declares "olmo2-retrofit" / Olmo2RetrofitForCausalLM;
# its config.json is otherwise key-for-key identical to Olmo-3-7B-RL-Zero-General's (olmo3, same layer_types, sliding
# window, rope settings) and its weight names are the same, so it is loaded as olmo3. Checked in the offline analysis machine on the
# downloaded metadata (development log 8.13). Each alias requires keys that only the target architecture has.
MODEL_TYPE_ALIASES = {"olmo2-retrofit": ("olmo3", "Olmo3ForCausalLM", ("layer_types", "sliding_window"))}


def load_model_config(name: str, revision=None):
    """AutoConfig, with MODEL_TYPE_ALIASES applied. Returns a transformers config object."""
    from transformers import AutoConfig, PretrainedConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    kw = {"revision": revision} if revision else {}
    d, _ = PretrainedConfig.get_config_dict(name, **kw)
    mt = d.get("model_type")
    if mt in MODEL_TYPE_ALIASES:
        target, arch, required = MODEL_TYPE_ALIASES[mt]
        missing = [k for k in required if k not in d]
        if missing:
            raise ValueError(f"{name}: model_type {mt!r} is aliased to {target!r} but the config lacks {missing}")
        d = dict(d, model_type=target, architectures=[arch])
        return CONFIG_MAPPING[target].from_dict(d)
    return AutoConfig.from_pretrained(name, **kw)


def _from_pretrained(name: str, dtype: str, revision=None, attn_implementation=None):
    """Load a causal LM on the CPU. transformers 5.x uses `dtype`, 4.x `torch_dtype`. attn_implementation=None tries
    sdpa then the library default; a family can force an implementation (Gemma 2 needs "eager": its attention-logit
    soft-capping is not applied by the sdpa kernel, which would change the model's outputs)."""
    from transformers import AutoModelForCausalLM

    torch_dtype = _DTYPES[dtype]
    kw = {"revision": revision} if revision else {}
    kw["config"] = load_model_config(name, revision)   # fails loudly on an unknown model_type
    attn_opts = [{"attn_implementation": attn_implementation}] if attn_implementation else \
        [{"attn_implementation": "sdpa"}, {}]
    for dkey in ("dtype", "torch_dtype"):
        for extra in attn_opts:
            try:
                return AutoModelForCausalLM.from_pretrained(name, **{dkey: torch_dtype}, **extra, **kw)
            except (ValueError, TypeError):
                continue
    raise RuntimeError(f"could not load {name}")


_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _finish(model, devices, dtype):
    model.to(_DTYPES[dtype])
    devices = [devices] if isinstance(devices, (str, torch.device)) else list(devices)
    if len(devices) == 1:
        model.to(devices[0])
    else:
        split_across(model, devices)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_model(name: str, device, dtype: str = "bfloat16", revision: str | None = None,
               attn_implementation: str | None = None):
    """device: one device ("cuda:0", "cpu") or a list of devices; with several, the decoder layers are split across
    them (split_across), and every cross-device transfer goes through host memory."""
    name, rev = split_ref(name)
    model = _from_pretrained(name, dtype, revision or rev, attn_implementation)
    return _finish(model, device, dtype)


@torch.no_grad()
def interpolate_into(base, post, alpha: float):
    """In place: base parameters <- base + alpha * (post - base), computed in float32 and cast back.
    alpha = 0 and alpha = 1 copy the endpoints exactly. Parameter names and shapes must match exactly; tied
    parameters (e.g. tied embeddings) are visited once because named_parameters de-duplicates shared tensors."""
    bp = dict(base.named_parameters())
    pp = dict(post.named_parameters())
    if set(bp) != set(pp):
        raise ValueError(f"parameter names differ: only base {sorted(set(bp) - set(pp))[:5]}, "
                         f"only post {sorted(set(pp) - set(bp))[:5]}")
    for k, b in bp.items():
        q = pp[k]
        if b.shape != q.shape:
            raise ValueError(f"shape mismatch for {k}: {tuple(b.shape)} vs {tuple(q.shape)}")
        if alpha == 0:
            continue
        if alpha == 1:
            b.data.copy_(q.data)
        else:
            b.data.copy_((b.data.float() + alpha * (q.data.float() - b.data.float())).to(b.dtype))
    return base


def load_interpolated(base_name: str, post_name: str, alpha: float, device, dtype: str = "bfloat16",
                      attn_implementation: str | None = None):
    """Weight interpolation theta_base + alpha * (theta_post - theta_base) (dose response, design doc 3.5), as in
    Jang, Kim, Lee (2026). Both checkpoints are loaded on the CPU, interpolated there, then placed on device(s)."""
    bn, brev = split_ref(base_name)
    pn, prev = split_ref(post_name)
    base = _from_pretrained(bn, dtype, brev, attn_implementation)
    post = _from_pretrained(pn, dtype, prev, attn_implementation)
    interpolate_into(base, post, float(alpha))
    del post
    return _finish(base, device, dtype)


# ------------------------------------------------------------------------------------- multi-device placement
def _move(obj, device):
    """Recursively move tensors in args/kwargs to `device`, GPU-to-GPU through host memory (see patching.safe_to)."""
    if isinstance(obj, torch.Tensor):
        if obj.device == device:
            return obj
        if obj.device.type == "cuda" and device.type == "cuda":
            return obj.cpu().to(device)
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move(o, device) for o in obj)
    if isinstance(obj, list):
        return [_move(o, device) for o in obj]
    if isinstance(obj, dict):
        return {k: _move(v, device) for k, v in obj.items()}
    return obj


def _attach_mover(module, device):
    dev = torch.device(device)

    def pre_hook(_m, args, kwargs):
        return _move(args, dev), _move(kwargs, dev)

    module._p0_device = dev
    return module.register_forward_pre_hook(pre_hook, with_kwargs=True)


def _tied(model) -> bool:
    try:
        return model.get_output_embeddings().weight is model.get_input_embeddings().weight
    except AttributeError:
        return False


def split_across(model, devices):
    """Pipeline placement without accelerate: decoder layers are split into contiguous blocks over `devices`; the
    embedding and rotary module go to the first device, the final norm and unembedding to the last (with tied
    embeddings, the input embedding goes to the last device too, so the shared weight lives in one place). Every
    placed module gets a forward pre-hook that moves its inputs to its own device through host memory, because
    direct GPU-to-GPU copies silently corrupted data on one of our servers (the pilot report R5)."""
    devices = [torch.device(d) for d in devices]
    inner = model.model
    known = {"embed_tokens", "layers", "norm", "rotary_emb"}
    children = {name for name, _ in inner.named_children()}
    if not children <= known:
        raise NotImplementedError(f"split_across does not know how to place {sorted(children - known)}")
    layers = decoder_layers(model)
    n, k = len(layers), len(devices)
    bounds = [round(i * n / k) for i in range(k + 1)]
    model._p0_hooks = []
    for di in range(k):
        for li in range(bounds[di], bounds[di + 1]):
            layers[li].to(devices[di])
            model._p0_hooks.append(_attach_mover(layers[li], devices[di]))
    first, last = devices[0], devices[-1]
    emb_dev = last if _tied(model) else first
    inner.embed_tokens.to(emb_dev)
    model._p0_hooks.append(_attach_mover(inner.embed_tokens, emb_dev))
    for name in ("rotary_emb",):
        m = getattr(inner, name, None)
        if m is not None:
            m.to(emb_dev)
            model._p0_hooks.append(_attach_mover(m, emb_dev))
    # The decoder body computes positions, masks and rotary embeddings from its inputs before the first layer, on
    # the device of the hidden states (the embedding's). Callers create input ids, masks and positions on the
    # first device; with tied embeddings the embedding lives on the last device, so move every input of the
    # decoder body to the embedding's device first (Gemma 2: development log 8.22).
    model._p0_hooks.append(_attach_mover(inner, emb_dev))
    inner.norm.to(last)
    model._p0_hooks.append(_attach_mover(inner.norm, last))
    head = model.get_output_embeddings()
    head.to(last)
    model._p0_hooks.append(_attach_mover(head, last))
    # Any remaining parameters or buffers (none in the supported architectures) must not stay on the CPU.
    for pname, prm in model.named_parameters():
        if prm.device.type == "cpu" and any(d.type != "cpu" for d in devices):
            raise RuntimeError(f"parameter {pname} was not placed")
    model._p0_devices = devices
    return model


def input_device(model):
    """Device on which to create input ids: the embedding's device."""
    return next(model.get_input_embeddings().parameters()).device


_TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json", "tokenizer_config.json")


def _has_tokenizer_files(repo: str, rev=None) -> bool:
    from pathlib import Path as _P
    if _P(repo).is_dir():
        return any((_P(repo) / f).exists() for f in _TOKENIZER_FILES)
    from huggingface_hub import list_repo_files
    return any(f.split("/")[-1] in _TOKENIZER_FILES for f in list_repo_files(repo, revision=rev))


def auto_tokenizer(name: str):
    """AutoTokenizer for repo[@rev]. The model config is passed explicitly so that MODEL_TYPE_ALIASES apply (without it,
    AutoTokenizer reads config.json itself and fails on a pre-release model_type)."""
    from transformers import AutoTokenizer

    repo, rev = split_ref(name)
    kw = {"revision": rev} if rev else {}
    try:
        cfg = load_model_config(repo, rev)
    except (OSError, ValueError):   # a tokenizer-only repository without config.json
        cfg = None
    return AutoTokenizer.from_pretrained(repo, **kw, **({"config": cfg} if cfg is not None else {}))


def load_tokenizer(name: str, pad: str | None = None):
    """pad="eos" forces the eos token as padding (for families whose tokenizer's pad id lies beyond the base
    model's embedding rows; padding positions are masked, so the choice does not change any result)."""
    tok = auto_tokenizer(name)
    if tok.pad_token_id is None or pad == "eos":
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


def decoder_layers(model) -> List[torch.nn.Module]:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return list(inner.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):  # GPT-2 style (tests only)
        return list(model.transformer.h)
    raise AttributeError("cannot find decoder layers")


def final_norm(model) -> torch.nn.Module:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "norm"):
        return inner.norm
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f
    raise AttributeError("cannot find final norm")


def unembed(model) -> torch.nn.Module:
    return model.get_output_embeddings()


def readout(model, h: torch.Tensor) -> torch.Tensor:
    """Logits from a residual-stream vector exactly as the model computes its own output: final norm, unembedding,
    and final-logit soft-capping where the architecture uses it (Gemma 2: tanh(z / c) * c). Used by the logit lens,
    so that the lens at the last layer equals the model's output for every family."""
    head = unembed(model)
    z = head(final_norm(model)(h.to(next(head.parameters()).dtype))).float()
    cap = getattr(model.config, "final_logit_softcapping", None)
    if cap:
        z = torch.tanh(z / cap) * cap
    return z


def layer_output_tensor(output):
    """Decoder layers return a tensor in recent transformers and a tuple in older ones."""
    return output[0] if isinstance(output, tuple) else output


def replace_layer_output(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + tuple(output[1:])
    return new_hidden


def vocab_conflicts(ref_tok, other_tok) -> List[int]:
    """Ids whose string differs between two tokenizers (either direction), including added/special tokens."""
    a, b = ref_tok.get_vocab(), other_tok.get_vocab()
    ai = {v: k for k, v in a.items()}
    bi = {v: k for k, v in b.items()}
    return sorted(i for i in set(ai) | set(bi) if ai.get(i) != bi.get(i))


def _repo_file(repo: str, rev, fname: str):
    from pathlib import Path as _P
    if _P(repo).is_dir():
        f = _P(repo) / fname
        return f if f.exists() else None
    from huggingface_hub import hf_hub_download
    try:
        return _P(hf_hub_download(repo, fname, revision=rev))
    except Exception:  # noqa: BLE001
        return None


def compare_vocab_files(ref_tok, repo: str, rev=None):
    """For a checkpoint that ships vocab.json + merges.txt but no tokenizer.json (OLMo-2-0325-32B-SFT): rebuilding a
    fast tokenizer from these files uses the GPT-2 default pre-tokenizer, not the cl100k-style split the family was
    trained with, so text encodes differently even though every id means the same string. What the gate needs is
    the id -> string map, so compare the files themselves: vocab.json plus the added tokens of tokenizer_config.json
    against the reference vocabulary, and merges.txt against the reference BPE merges. Returns (conflict ids,
    merges_equal), or None when the files are not there."""
    vf, mf, cf = (_repo_file(repo, rev, f) for f in ("vocab.json", "merges.txt", "tokenizer_config.json"))
    if vf is None:
        return None
    other = {k: int(v) for k, v in json.loads(vf.read_text()).items()}
    if cf is not None:
        for i, d in json.loads(cf.read_text()).get("added_tokens_decoder", {}).items():
            other[d["content"]] = int(i)
    oi = {v: k for k, v in other.items()}
    ri = {v: k for k, v in ref_tok.get_vocab().items()}
    conflicts = sorted(i for i in set(ri) | set(oi) if ri.get(i) != oi.get(i))
    merges_equal = None
    if mf is not None:
        mine = [ln for ln in mf.read_text(encoding="utf-8").split("\n") if ln and not ln.startswith("#version")]
        ref = json.loads(ref_tok.backend_tokenizer.to_str())["model"].get("merges", [])
        ref = [" ".join(x) if isinstance(x, list) else x for x in ref]
        merges_equal = mine == ref
    return conflicts, merges_equal


def check_tokenizers(ref_tok, other_name: str, model_vocab_rows: int, used_ids=None, row_only_ids=()) -> dict:
    """Verify that a model can be fed ids produced by the family's reference tokenizer.

    Fails if (i) plain text tokenizes differently, (ii) the reference vocabulary exceeds the embedding rows, or
    (iii) any id in used_ids maps to a different string in the checkpoint's own tokenizer. Conflicting ids that are
    never used are reported but do not fail the check."""
    report = {"other": other_name, "ok": True, "issues": [], "vocab_conflicts": [], "used_conflicts": []}
    repo, rev = split_ref(other_name)
    if _repo_file(repo, rev, "tokenizer.json") is None and _repo_file(repo, rev, "vocab.json") is not None:
        conf, merges_equal = compare_vocab_files(ref_tok, repo, rev)
        report["compared"] = "vocabulary files (no tokenizer.json)"
        ri = {v: k for k, v in ref_tok.get_vocab().items()}
        report["vocab_conflicts"] = [(i, ri.get(i), None) for i in conf]
        if merges_equal is False:
            report["ok"] = False
            report["issues"].append("merges.txt differs from the reference BPE merges")
        if used_ids is not None:
            bad = sorted(set(conf) & set(int(x) for x in used_ids))
            report["used_conflicts"] = [(i, ri.get(i), None) for i in bad]
            if bad:
                report["ok"] = False
                report["issues"].append(f"{len(bad)} used ids mean different strings for this checkpoint")
        other = None
    else:
        try:
            other = auto_tokenizer(other_name)
        except Exception as e:  # noqa: BLE001
            if _has_tokenizer_files(repo, rev):
                # the checkpoint ships a tokenizer that cannot be loaded: the comparison cannot be made, so fail
                report["ok"] = False
                report["issues"].append(f"tokenizer present but not loadable: {e}")
            else:  # some checkpoints ship no tokenizer; then only the vocab-size check applies
                report["issues"].append(f"no tokenizer: {e}")
            other = None
    probe = [
        "The quick brown fox jumps over the lazy dog. 0123456789",
        "Question: Name a U.S. state.\nAnswer: New Hampshire",
        "Côte d'Ivoire, São Tomé and Príncipe; 42, 101, 500.",
    ]
    if other is not None:
        for s in probe:
            a = ref_tok(s, add_special_tokens=False)["input_ids"]
            b = other(s, add_special_tokens=False)["input_ids"]
            if a != b:
                report["ok"] = False
                report["issues"].append(f"plain-text tokenization differs on: {s!r}")
        conf = vocab_conflicts(ref_tok, other)
        ri, oi = ({v: k for k, v in t.get_vocab().items()} for t in (ref_tok, other))
        report["vocab_conflicts"] = [(i, ri.get(i), oi.get(i)) for i in conf]
        if used_ids is not None:
            bad = sorted(set(conf) & set(int(x) for x in used_ids))
            report["used_conflicts"] = [(i, ri.get(i), oi.get(i)) for i in bad]
            if bad:
                report["ok"] = False
                report["issues"].append(f"{len(bad)} used ids mean different strings for this checkpoint: "
                                        f"{report['used_conflicts'][:10]}")
    # Every id we feed must exist in the checkpoint's embedding. With used_ids given, only those are checked (a
    # tokenizer may define added tokens, e.g. a padding token, beyond the base model's rows that we never feed);
    # without them the whole reference vocabulary must fit.
    # row_only_ids (the padding id) must exist in the embedding but may mean anything: padded positions are masked.
    max_id = max((int(x) for x in list(used_ids) + list(row_only_ids)), default=0) if used_ids is not None \
        else max(len(ref_tok) - 1, 0)
    if max_id >= model_vocab_rows:
        report["ok"] = False
        what = "a used id" if used_ids is not None else f"reference tokenizer size {len(ref_tok)}"
        report["issues"].append(f"{what} ({max_id}) exceeds embedding rows {model_vocab_rows}")
    return report
