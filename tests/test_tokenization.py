"""Regression tests for the issues found with the real Olmo tokenizers (2026-11-23).

Always run: decision split, vocabulary-conflict detection, multi-turn end-of-turn terminators.
Run when P0_HF_META points to the downloaded tokenizer/config folders (hf_meta/): the real-tokenizer gates."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from p0.prompts import decision_split  # noqa: E402


def test_decision_split_shared_space():
    # " 7" -> [space, 7] for all numeric answers: decision state is after the space
    cands = [[[220, 22]], [[220, 23]], [[220, 24]]]
    prefix, ft = decision_split(cands)
    assert prefix == [220] and ft == [22, 23, 24]


def test_decision_split_no_shared_prefix_and_cap():
    assert decision_split([[[5, 6]], [[7]]]) == ([], [5, 7])
    # identical first tokens but one answer has a single token: never consume a whole answer
    assert decision_split([[[5]], [[5, 9]]]) == ([], [5])
    # multiple surfaces of one entity count too
    assert decision_split([[[1, 2], [1, 3]], [[1, 4]]]) == ([1], [2, 3, 4])


def test_vocab_conflicts_detects_added_token_remap():
    from p0.models import vocab_conflicts

    class T:
        def __init__(self, v):
            self.v = v

        def get_vocab(self):
            return self.v

    a = T({"a": 0, "b": 1, "<functions>": 5})
    b = T({"a": 0, "b": 1, "<|user|>": 5, "<functions>": 7})
    assert vocab_conflicts(a, b) == [5, 7]


def test_terminators_include_nonfinal_end_of_turn(tmp_path):
    """A template that ends the FINAL assistant turn with eos but intermediate turns with <|im_end|> (Olmo 3)."""
    sys.path.insert(0, str(ROOT / "tests"))
    import tiny
    d = tiny.build(str(tmp_path))
    from p0.models import load_tokenizer
    from p0.prompts import terminator_ids
    tok = load_tokenizer(str(d / "tok"))
    tok.chat_template = (
        "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] }}"
        "{% if m['role'] == 'assistant' and loop.last %}{{ eos_token }}{% else %}{{ '<|im_end|>\n' }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}")
    term = terminator_ids(tok)
    assert tok.convert_tokens_to_ids("<|im_end|>") in term
    assert tok.eos_token_id in term


HF = os.environ.get("P0_HF_META")


@pytest.mark.skipif(not HF, reason="set P0_HF_META=/path/to/hf_meta to run the real-tokenizer gates")
def test_real_tokenizers_gate_and_render():
    import yaml
    from common import family_terminators, load_config, prepare, used_ids
    from p0.models import check_tokenizers, load_tokenizer
    cfg = load_config()
    insts = None
    from common import instances
    insts = instances(cfg)
    for fam, f in cfg["families"].items():
        from p0.models import split_ref
        loc = lambda name: str(Path(HF) / split_ref(name)[0].split("/")[-1])  # noqa: E731
        tok = load_tokenizer(loc(f["tokenizer"]))
        cfg["families"][fam]["tokenizer"] = loc(f["tokenizer"])
        term = family_terminators(cfg, fam, tok)
        P = {c: prepare(cfg, fam, tok, c, insts) for c in ("base", "chat", "chat_cue")}
        used = set().union(*(used_ids(p, term) for p in P.values()))
        for name in [f["base"]] + list(f["post"].values()):
            rep = check_tokenizers(tok, loc(name), 10 ** 9, used_ids=used)
            assert rep["ok"], (name, rep["issues"])
            own = load_tokenizer(loc(name))
            for c, Pc in P.items():
                for p in Pc[::7]:
                    assert own(p["rendered"].text, add_special_tokens=(c == "base"))["input_ids"] == p["rendered"].prompt_ids
        if "<|im_end|>" in (tok.chat_template or ""):
            assert tok.convert_tokens_to_ids("<|im_end|>") in term
        for c, Pc in P.items():
            for inst, p in zip(insts, Pc):
                if len(inst.entities) > 1:
                    assert len(p["ft_ids"]) >= 2, (fam, c, inst.uid)
            # prompt + answer tokenized jointly == separately (exact answer probabilities need true boundaries)
            for p in Pc[::5]:
                r = p["rendered"]
                for surf in p["cands"]:
                    for ids in surf[:1]:
                        j = tok(r.text + tok.decode(ids), add_special_tokens=(c == "base"))["input_ids"]
                        assert j == r.prompt_ids + ids, (fam, c, tok.decode(ids))


@pytest.mark.skipif(not HF, reason="set P0_HF_META to a directory with the real tokenizers")
def test_real_tokenizers_phase1_heldout_tasks():
    """Phase 1 held-out and single-answer tasks with the real OLMo 2 and Olmo 3 tokenizers, every surface form:
    prompt + answer tokenized jointly equals separately; answer + terminator never merges; answers diverge at the
    decision position; the checkpoints' own tokenizers reproduce the prompts."""
    from common import family_terminators, instances, load_config, prepare, used_ids
    from p0.models import check_tokenizers, load_tokenizer, split_ref
    cfg = load_config(str(ROOT / "configs" / "phase1.yaml"))
    insts = [i for i in instances(cfg) if i.split == "heldout"]
    assert len(insts) == 192
    loc = lambda name: str(Path(HF) / split_ref(name)[0].split("/")[-1])  # noqa: E731
    for fam in ("olmo2_1b", "olmo3_7b"):
        f = cfg["families"][fam]
        tok = load_tokenizer(loc(f["tokenizer"]))
        cfg["families"][fam]["tokenizer"] = loc(f["tokenizer"])
        term = family_terminators(cfg, fam, tok)
        P = {c: prepare(cfg, fam, tok, c, insts) for c in ("base", "chat", "chat_cue")}
        used = set().union(*(used_ids(p, term) for p in P.values()))
        names = [f["base"]] + [v for v in f["post"].values() if Path(loc(v)).exists()]
        for name in names:
            rep = check_tokenizers(tok, loc(name), 10 ** 9, used_ids=used)
            assert rep["ok"], (name, rep["issues"])
            own = load_tokenizer(loc(name))
            for c, Pc in P.items():
                for p in Pc[::3]:
                    assert own(p["rendered"].text, add_special_tokens=(c == "base"))["input_ids"] == \
                        p["rendered"].prompt_ids
        for c, Pc in P.items():
            for inst, p in zip(insts, Pc):
                assert len(p["ft_ids"]) >= 2, (fam, c, inst.uid)
                r = p["rendered"]
                for surf in p["cands"]:
                    for ids in surf:
                        j = tok(r.text + tok.decode(ids), add_special_tokens=(c == "base"))["input_ids"]
                        assert j == r.prompt_ids + ids, (fam, c, tok.decode(ids))
                        for t in term:
                            k = tok(r.text + tok.decode(ids) + tok.decode([t]),
                                    add_special_tokens=(c == "base"))["input_ids"]
                            assert k[: len(r.prompt_ids) + len(ids)] == r.prompt_ids + ids, \
                                (fam, c, tok.decode(ids), repr(tok.decode([t])))
