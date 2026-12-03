"""Phase 1 tests: held-out tasks and single-answer controls, phase-0 invariance, cross-task partners (A4), split
placement, interpolation, readout for every architecture (Gemma 2 soft-capping), tokenizer row checks, lineage gate,
dose keys, and the analysis additions (A4, A5, tier 0, dose) on synthetic results."""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

PHASE0_FINGERPRINT = (443, "694cdce35280e817190e9288856525c781ebec738f64deecc5edf0c4e15acce0")


# ------------------------------------------------------------------------------------------------ tasks
def test_phase0_instances_unchanged():
    """The phase-0 config must still build byte-identical instances (fields that existed in phase 0)."""
    from common import instances, load_config
    insts = instances(load_config())

    def old(i):
        d = dataclasses.asdict(i)
        d.pop("split"); d.pop("correct")
        return json.dumps(d, ensure_ascii=False)
    h = hashlib.sha256("\n".join(old(i) for i in insts).encode()).hexdigest()
    assert (len(insts), h) == PHASE0_FINGERPRINT
    assert {i.split for i in insts} == {"phase0"}


def _phase1_instances():
    from common import instances, load_config
    return instances(load_config(str(ROOT / "configs" / "phase1.yaml")))


def test_heldout_and_single_answer_sets():
    from p0 import data_lists as D
    from p0.tasks import HELDOUT_KNOWLEDGE_TASKS, HELDOUT_KNOWLEDGE_TEMPLATES, KNOWLEDGE_TASKS
    assert len(D.US_STATE_CAPITALS) == 50 and len(D.EU_MEMBER_STATES) == 27 and len(D.GREEK_LETTERS) == 24
    assert len(D.ZODIAC_SIGNS) == 12 and len(D.MONTHS) == 12 and len(D.SOUTH_AMERICAN_COUNTRIES) == 12
    assert len(D.CONTINENTS) == 7 and len(D.AUSTRALIAN_STATES) == 6 and len(D.EU_CAPITALS) == 27
    assert len(HELDOUT_KNOWLEDGE_TEMPLATES) == 20 == len(set(HELDOUT_KNOWLEDGE_TEMPLATES))
    assert not set(HELDOUT_KNOWLEDGE_TASKS) & set(KNOWLEDGE_TASKS)
    insts = _phase1_instances()
    assert len({i.uid for i in insts}) == len(insts)
    held = [i for i in insts if i.split == "heldout" and i.tier == 2]
    assert len(held) == 8 * 20
    for i in insts:
        if i.split != "heldout":
            continue
        canon = [n for n, _ in i.entities]
        surf = [s for _, ss in i.entities for s in ss]
        assert len(canon) == len(set(canon)), i.uid
        assert len(surf) == len(set(surf)), i.uid          # no surface form belongs to two entities
    single = [i for i in insts if i.tier == 0]
    assert len(single) == 32
    for i in single:
        assert i.correct is not None and 0 <= i.correct < len(i.entities)
    ans = {i.task: i.entities[i.correct][0] for i in single}
    assert ans == {"capital_of_france": "Paris", "first_us_president": "George Washington",
                   "closest_planet_to_sun": "Mercury", "element_symbol_fe": "Iron",
                   "capital_of_california": "Sacramento", "first_greek_letter": "Alpha", "zodiac_ram": "Aries",
                   "shortest_month": "February"}


def test_cross_task_partners():
    from run_patching import partners, select
    insts = [i for i in _phase1_instances() if i.split == "heldout" and i.tier == 2]
    insts = select(insts, 20)
    shuffle, cross = partners(insts)
    for j, i in enumerate(insts):
        assert insts[shuffle[j]].task == i.task and shuffle[j] != j
        c = insts[cross[j]]
        assert c.task != i.task and c.tier == i.tier
    assert partners(insts) == (shuffle, cross)               # deterministic
    # a tier with a single task has no cross-task partner
    one = [i for i in insts if i.task == "months"]
    assert all(c is None for c in partners(one)[1])


# ------------------------------------------------------------------------------------------------ tiny models
ARCHS = ["llama", "olmo2", "olmo3", "qwen2", "gemma2"]


def _tiny(arch, seed=0, vocab=300, layers=4, tie=None):
    from transformers import CONFIG_MAPPING, AutoModelForCausalLM
    kw = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
              num_key_value_heads=2, vocab_size=vocab, max_position_embeddings=256, head_dim=16,
              eos_token_id=1, bos_token_id=2, pad_token_id=0)
    if tie is not None:
        kw["tie_word_embeddings"] = tie
    c = CONFIG_MAPPING[arch](**kw)
    if arch == "gemma2":
        c._attn_implementation = "eager"
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(c).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@pytest.mark.parametrize("arch", ARCHS)
def test_readout_equals_output_and_lens(arch):
    """readout(final residual) must equal the model's own logits for every architecture, including Gemma 2's
    final-logit soft-capping; hence the logit lens at the last layer equals the output."""
    from p0.models import readout
    from p0.scoring import decision_states
    m = _tiny(arch)
    with torch.no_grad():                # large logits, so that Gemma 2's soft-capping (cap 30) actually matters
        m.model.norm.weight.fill_(40.0 if arch != "gemma2" else 150.0)
    ids = torch.randint(3, 300, (3, 11))
    with torch.no_grad():
        out = m(input_ids=ids, output_hidden_states=True)
        hs = out.hidden_states[-1]          # already final-normed in HF; recompute from the last layer instead
    store = {}
    h = m.model.layers[-1].register_forward_hook(lambda _m, _i, o: store.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad():
        logits = m(input_ids=ids).logits
    h.remove()
    z = readout(m, store["x"])
    assert torch.allclose(z, logits.float(), atol=1e-4)
    prompts = [list(map(int, r)) for r in ids]
    res = decision_states(m, prompts, [[5, 6, 7]] * 3, 0, "cpu", temps=[1.0], lens=True, max_batch=2)
    for r in res:
        assert r["lens_n1"][-1] == pytest.approx(r["ft_n1"], rel=1e-4)
        assert r["lens_kl"][-1] == pytest.approx(0.0, abs=1e-5)
    if arch == "gemma2":
        cap = m.config.final_logit_softcapping
        assert cap
        raw = m.get_output_embeddings()(m.model.norm(store["x"])).float()
        assert raw.abs().max() > 1.5 * cap                      # the cap is active in this test
        assert not torch.allclose(raw, logits.float(), atol=1e-2)


@pytest.mark.parametrize("arch", ARCHS)
def test_split_across_identical(arch):
    """Pipeline placement over two devices (here both CPU, which exercises the hooks and placement logic) must not
    change scores, first-token statistics or the lens."""
    from p0.models import split_across
    from p0.scoring import decision_states, score_sequences
    m1 = _tiny(arch, seed=3)
    m2 = _tiny(arch, seed=3)
    split_across(m2, ["cpu", "cpu"])
    assert len(m2._p0_hooks) == 4 + 5             # 4 layers + embedding + rotary + decoder body + norm + head
    prompts = [[5, 9, 11, 40, 41], [7, 8, 9], [12, 13, 14, 15, 16, 17]]
    items = [((k, 0, 0), p, [20, 21]) for k, p in enumerate(prompts)]
    a = score_sequences(m1, items, [1, 4], 0, "cpu", 64, 2)
    b = score_sequences(m2, items, [1, 4], 0, "cpu", 64, 2)
    for k in a:
        assert a[k][0] == pytest.approx(b[k][0], abs=1e-5) and a[k][1] == pytest.approx(b[k][1], abs=1e-5)
    da = decision_states(m1, prompts, [[5, 6, 7]] * 3, 0, "cpu", [1.0, 2.0], lens=True, max_batch=2)
    db = decision_states(m2, prompts, [[5, 6, 7]] * 3, 0, "cpu", [1.0, 2.0], lens=True, max_batch=2)
    for x, y in zip(da, db):
        assert x["ft_n1"] == pytest.approx(y["ft_n1"], rel=1e-5)
        assert np.allclose(x["lens_n1"], y["lens_n1"], rtol=1e-5)


def test_split_refuses_unknown_architecture():
    from p0.models import split_across
    m = _tiny("llama")
    m.model.add_module("extra_module", torch.nn.Linear(2, 2))
    with pytest.raises(NotImplementedError):
        split_across(m, ["cpu", "cpu"])


def test_move_is_recursive():
    from p0.models import _move
    x = (torch.ones(2), {"a": [torch.zeros(1), 3]}, None)
    y = _move(x, torch.device("cpu"))
    assert torch.equal(y[0], x[0]) and y[1]["a"][1] == 3 and y[2] is None


@pytest.mark.parametrize("arch,tie", [("llama", False), ("gemma2", True)])
def test_interpolation(arch, tie):
    from p0.models import interpolate_into
    a, b = _tiny(arch, seed=1, tie=tie), _tiny(arch, seed=2, tie=tie)
    if tie:
        assert a.get_output_embeddings().weight is a.get_input_embeddings().weight
    pa = {k: v.clone() for k, v in a.named_parameters()}
    pb = {k: v.clone() for k, v in b.named_parameters()}
    m = _tiny(arch, seed=1, tie=tie)
    interpolate_into(m, b, 0.0)
    assert all(torch.equal(v, pa[k]) for k, v in m.named_parameters())
    interpolate_into(m, b, 1.0)
    assert all(torch.equal(v, pb[k]) for k, v in m.named_parameters())
    m = _tiny(arch, seed=1, tie=tie)
    interpolate_into(m, b, 0.5)
    for k, v in m.named_parameters():
        assert torch.allclose(v, 0.5 * (pa[k] + pb[k]), atol=1e-6)
    m = _tiny(arch, seed=1, tie=tie)
    interpolate_into(m, b, 1.25)
    for k, v in m.named_parameters():
        assert torch.allclose(v, pa[k] + 1.25 * (pb[k] - pa[k]), atol=1e-5)
    if tie:   # the shared tensor was updated once, and stays shared
        assert m.get_output_embeddings().weight is m.get_input_embeddings().weight
    c = _tiny("qwen2")
    with pytest.raises(ValueError):
        interpolate_into(_tiny("llama"), c if arch != "qwen2" else _tiny("llama", layers=2), 0.5)


def test_interpolation_bf16_endpoints_exact():
    from p0.models import interpolate_into
    a, b = _tiny("olmo2", seed=1).to(torch.bfloat16), _tiny("olmo2", seed=2).to(torch.bfloat16)
    pa = {k: v.clone() for k, v in a.named_parameters()}
    interpolate_into(a, b, 1.0)
    assert all(torch.equal(v, w) for (_, v), (_, w) in zip(a.named_parameters(), b.named_parameters()))
    a = _tiny("olmo2", seed=1).to(torch.bfloat16)
    interpolate_into(a, b, 0.5)
    for (k, v), (_, w) in zip(a.named_parameters(), b.named_parameters()):
        lo, hi = torch.minimum(pa[k], w), torch.maximum(pa[k], w)
        assert bool(((v >= lo) & (v <= hi)).all()), k


# ------------------------------------------------------------------------------------------------ patching (A4)
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import tiny as T
    d = tmp_path_factory.mktemp("tiny1")
    T.build(str(d))
    from p0.models import load_model, load_tokenizer
    tok = load_tokenizer(str(d / "tok"))
    return tok, load_model(str(d / "base"), "cpu", "float32"), load_model(str(d / "post"), "cpu", "float32")


def test_cross_task_variant(tiny):
    """cross_task with a donor equal to the prompt itself must equal the 'last' patch; with another donor it must
    equal 'shuffle' when shuffle uses the same donor."""
    tok, base, post = tiny
    from p0.patching import patch_screen
    from p0.prompts import render
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False}})[:4]
    prompts = [render(i, "chat", tok).prompt_ids for i in insts]
    fts = [[5, 6, 7, 8]] * 4
    recs = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2,
                        variants=("last", "shuffle", "cross_task", "random"), cross_partner=[0, 1, 2, 3])
    for r in recs:
        assert r["layers"]["cross_task"] == r["layers"]["last"]
    recs = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2,
                        variants=("shuffle", "cross_task"), cross_partner=[1, 0, 3, 2])
    for r in recs:
        assert r["layers"]["cross_task"] == r["layers"]["shuffle"]
    with pytest.raises(ValueError):
        patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", variants=("cross_task",))


def test_random_control_unchanged_by_new_variant(tiny):
    """Adding cross_task must not change the random control's draws (phase-0 reproducibility)."""
    tok, base, post = tiny
    from p0.patching import patch_screen
    from p0.prompts import render
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False}})[:4]
    prompts = [render(i, "chat", tok).prompt_ids for i in insts]
    fts = [[5, 6, 7, 8]] * 4
    a = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2, seed=5,
                     variants=("last", "all", "shuffle", "random"))
    b = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2, seed=5,
                     variants=("last", "all", "shuffle", "cross_task", "random"), cross_partner=[2, 3, 0, 1])
    for x, y in zip(a, b):
        assert x["layers"]["random"] == y["layers"]["random"]


# ------------------------------------------------------------------------------------------------ gates and keys
def test_row_check_and_pad(tiny):
    tok, base, post = tiny
    from p0.models import check_tokenizers, vocab_conflicts
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tok.save_pretrained(td)
        rows = len(tok)
        ok = check_tokenizers(tok, td, rows, used_ids={5, 6}, row_only_ids=[rows - 1])
        assert ok["ok"]
        bad = check_tokenizers(tok, td, rows - 1, used_ids={5, 6}, row_only_ids=[rows - 1])
        assert not bad["ok"]                       # padding id beyond the embedding rows
        bad = check_tokenizers(tok, td, 10, used_ids={5, 60})
        assert not bad["ok"]                       # a used id beyond the rows
        ok = check_tokenizers(tok, td, 61, used_ids={5, 60})
        assert ok["ok"]                            # unused vocabulary beyond the rows is allowed


def test_dose_keys_and_names():
    from common import all_model_keys, dose_key, load_config, model_name, parse_dose_key
    cfg = load_config(str(ROOT / "configs" / "phase1.yaml"))
    keys = all_model_keys(cfg, "olmo3_7b")
    dk = [k for k in keys if k.startswith("dose_")]
    assert dk == ["dose_instruct_final_a025", "dose_instruct_final_a050", "dose_instruct_final_a075",
                  "dose_instruct_final_a125"]
    assert parse_dose_key("dose_instruct_final_a125") == ("instruct_final", 1.25)
    assert dose_key("final", 0.5) == "dose_final_a050"
    assert "alpha=0.25" in model_name(cfg, "olmo3_7b", "dose_instruct_final_a025")
    assert all_model_keys(cfg, "qwen25_7b") == ["base", "final"]
    assert all_model_keys(load_config(), "olmo3_7b") == ["base", "instruct_sft", "instruct_dpo", "instruct_final",
                                                         "rlzero_general"]


def test_lineage_gate(tmp_path):
    from common import lineage_verdict, load_config, require_lineage
    good = {"rel": 0.25, "cos_med": 0.97}
    bad = {"rel": 1.2, "cos_med": 0.01}
    rep = {"base": None, "posts": {
        "sft": {"tensors": {"model.norm.weight": {"rel": 0.1, "cos_med": 0.99}, "a": good, "b": good,
                            "model.layers.0.self_attn.q_proj.weight": {"rel": 0.25, "cos_med": 0.2}}},
        "dpo": {"tensors": {"model.norm.weight": {"rel": 0.1, "cos_med": 0.993}, "a": bad, "b": bad, "c": bad}},
        "final": {"tensors": {"lm_head.weight": {"missing": True}, "a": good}}}}
    v = lineage_verdict(rep, 0.5)
    assert v["sft"]["pass"] and not v["dpo"]["pass"] and v["final"]["pass"]
    assert v["dpo"]["n_tensors"] == 3                  # the 1-D norm weight is not counted
    cfg = load_config(str(ROOT / "configs" / "phase1.yaml"))
    cfg["results_dir"] = str(tmp_path)
    with pytest.raises(SystemExit, match="missing"):
        require_lineage(cfg, "olmo2_7b")
    (tmp_path / "diagnostics").mkdir()
    rep["base"] = "someone/else"
    (tmp_path / "diagnostics" / "lineage_olmo2_7b.json").write_text(json.dumps(rep))
    with pytest.raises(SystemExit, match="was made for base"):
        require_lineage(cfg, "olmo2_7b")
    rep["base"] = cfg["families"]["olmo2_7b"]["base"]
    (tmp_path / "diagnostics" / "lineage_olmo2_7b.json").write_text(json.dumps(rep))
    with pytest.raises(SystemExit, match="does not descend"):
        require_lineage(cfg, "olmo2_7b")
    assert require_lineage(cfg, "olmo2_7b", ["base", "sft", "final", "dose_final_a050"])["sft"]["pass"]
    assert require_lineage(load_config(), "olmo2_1b") is None          # phase 0: gate off


# ------------------------------------------------------------------------------------------------ analysis
def _write(path, rows):
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _synthetic_results(rdir: Path, rng):
    """Scores for base, final, and two dose points; tier 1 (phase0), tier 2 (phase0 + heldout), tier 0; one patching
    screen with the cross_task variant in which the true donor clearly beats the cross-task donor."""
    (rdir / "scores").mkdir(parents=True)
    (rdir / "patching").mkdir()
    insts = []
    for t in range(3):
        for j in range(6):
            insts.append(dict(uid=f"r/t{t}/{j}", tier=1, task=f"t{t}", split="phase0", n=5))
    for t in range(3):
        for j in range(6):
            insts.append(dict(uid=f"k/p{t}/{j}", tier=2, task=f"p{t}", split="phase0", n=8))
    for t in range(4):
        for j in range(6):
            insts.append(dict(uid=f"k/h{t}/{j}", tier=2, task=f"h{t}", split="heldout", n=8))
    for t in range(2):
        for j in range(4):
            insts.append(dict(uid=f"s/z{t}/{j}", tier=0, task=f"z{t}", split="heldout", n=6, correct=1))
    sharp = {"base": 0.0, "dose_final_a050": 1.0, "final": 2.0}
    for key, a in sharp.items():
        for ctx in ("base", "chat"):
            rows = []
            for i in insts:
                z = rng.normal(size=i["n"]) * (1 + a + (0.2 if ctx == "chat" else 0))
                if i["tier"] == 0:
                    z[1] += 2 + 2 * a
                lp = z - np.logaddexp.reduce(z) + np.log(0.9)
                p = np.exp(lp - np.logaddexp.reduce(lp))
                N1 = float(np.exp(-(p * np.log(p)).sum()))
                L = 4
                rows.append(dict(uid=i["uid"], tier=i["tier"], task=i["task"], split=i["split"],
                                 correct=i.get("correct"), n_entities=i["n"], entity_logp=lp.tolist(),
                                 valid_mass=0.9, N1=N1, N2=N1, ft_n1=N1, ft_vm=0.9,
                                 temp_curve=[[T, 0.9 if T <= 1 else 0.5, N1 * T] for T in (0.5, 1.0, 2.0)],
                                 lens_n1=[N1] * L, lens_vm=[0.9] * L, lens_kl=[0.0] * L, resid_rms=[1.0] * L))
            _write(rdir / "scores" / f"fam__{key}__{ctx}.jsonl.gz", rows)
    prow = []
    for i in insts:
        if i["split"] != "heldout" or i["tier"] != 2:
            continue
        base, post = (0.9, 6.0), (0.9, 2.0)
        layers = {"last": [], "all": [], "shuffle": [], "cross_task": [], "random": []}
        for l in range(4):
            good = (0.9, 2.0 + l * 1.3)                   # recovers 0%, 33%, 65%, 98% of log-gap? (in N1 space)
            layers["last"].append(good); layers["all"].append(good); layers["shuffle"].append(good)
            layers["cross_task"].append((0.9, 2.0 + rng.uniform(0, 0.1)))
            layers["random"].append((0.9, 2.0 + rng.uniform(0, 0.1)))
        prow.append(dict(uid=i["uid"], tier=2, task=i["task"], split="heldout", base=base, post_clean=post,
                         layers=layers))
    _write(rdir / "patching" / "fam__final__base.jsonl.gz", prow)


def test_analysis_phase1_additions(tmp_path):
    import yaml
    rdir = tmp_path / "res"
    _synthetic_results(rdir, np.random.default_rng(0))
    cfg = {"seed": 1, "results_dir": str(rdir),
           "families": {"fam": {"tokenizer": "x", "base": "x", "post": {"final": "y"}, "main_post": "final",
                                "lines": {"instruct": ["final"]}}},
           "dose": {"fam": {"post": "final", "alphas": [0, 0.5, 1.0]}},
           "analysis": {"n_boot": 200, "n_perm": 500}, "tasks": {},
           "preregistered": {"c2_ci_width_max_fraction": 0.25, "c3_alpha": 0.01, "min_gap_for_recovery": 0.1,
                             "valid_mass_tolerance": 0.02}}
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    env = dict(**__import__("os").environ, MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze.py"), "--config", str(cp)], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-3000:]
    s = json.loads((rdir / "analysis" / "summary.json").read_text())
    splits = {(d["post"], d["tier"], d["split"]) for d in s["decomposition"]}
    assert ("final", 2, "heldout") in splits and ("final", 2, "all") in splits and ("final", 1, "heldout") not in splits
    assert all("share_defined" in d for d in s["decomposition"])
    assert ("dose_final_a050", 1, "all") in splits
    # tier 0 is not part of the decomposition, and is summarized on its own
    assert {d["model"] for d in s["single_answer"]} == {"base", "final"}
    sa = {(d["model"], d["context"]): d["p_correct"]["est"] for d in s["single_answer"]}
    assert sa[("final", "chat")] > sa[("base", "base")]
    # dose curve covers alpha 0, 0.5, 1 in order, and G grows with alpha
    curve = [c for c in s["dose"][0]["curve"] if c["tier"] == 1]
    assert [c["alpha"] for c in curve] == [0.0, 0.5, 1.0]
    assert curve[0]["G"]["est"] < curve[1]["G"]["est"] < curve[2]["G"]["est"]
    # A4: the true donor beats the cross-task donor; the same-task shuffle is reported but does not block
    P = s["pass"]
    assert P["c3_a4"]["fam/final/base"]["pass"]
    assert not P["c3_patching"]["fam/final/base"]["pass"]       # pre-registered C3 still uses the shuffle control
    lay = [x for x in s["patching"][0]["layers"]]
    assert all("p_vs_cross_task" in x and "p_holm_a4" in x for x in lay)
    assert P["c3_a4"]["fam/final/base"]["passing_layers"] == [l["layer"] for l in lay
                                                              if l["last_recovery"] >= 0.5]
    # A5 entry for the held-out split
    assert "c2_a5/fam/tier2/heldout" in P
    # stage gaps follow the configured line: base -> final only
    assert {(g["frm"], g["to"]) for g in s["stage_gaps"]} == {("base", "final")}


def test_lineage_fetches_only_needed_shards(tmp_path, monkeypatch):
    """With a shard index, check_lineage must download only the shards holding the compared tensors."""
    import huggingface_hub
    from safetensors.torch import save_file
    import check_lineage as CL
    remote = tmp_path / "remote"
    remote.mkdir()
    save_file({"a": torch.ones(2, 2)}, str(remote / "s1.safetensors"))
    save_file({"b": torch.zeros(3, 3)}, str(remote / "s2.safetensors"))
    (remote / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "s1.safetensors",
                                                                                   "b": "s2.safetensors"}}))
    (remote / "config.json").write_text("{}")
    meta = tmp_path / "meta"
    fetched = []

    def fake_snapshot(name, revision=None, allow_patterns=None):
        assert allow_patterns == ["*.json"]
        meta.mkdir(exist_ok=True)
        for f in remote.glob("*.json"):
            (meta / f.name).write_text(f.read_text())
        return str(meta)

    def fake_download(repo, fn, revision=None):
        fetched.append(fn)
        return str(remote / fn)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    d = CL.local_dir("org/model@abc")
    idx = CL.tensor_index(d)
    assert set(idx) == {"a", "b"} and not (d / "s1.safetensors").exists()
    assert torch.equal(CL.load(idx, "b"), torch.zeros(3, 3))
    assert fetched == ["s2.safetensors"]


# ------------------------------------------------------------------------------- loading quirks of the real checkpoints
def test_model_type_alias_loads_identically(tmp_path):
    """Olmo-3-7B-RL-Zero-Mix declares model_type "olmo2-retrofit" (unknown to transformers) with an otherwise olmo3
    config: it must load as olmo3 and give the same outputs; an alias whose target-specific keys are missing fails."""
    import json as _json
    from p0.models import load_model, load_model_config
    m = _tiny("olmo3", seed=3)
    m.save_pretrained(tmp_path / "ref")
    m.save_pretrained(tmp_path / "retro")
    cf = tmp_path / "retro" / "config.json"
    c = _json.loads(cf.read_text())
    c["model_type"], c["architectures"] = "olmo2-retrofit", ["Olmo2RetrofitForCausalLM"]
    cf.write_text(_json.dumps(c))
    assert type(load_model_config(str(tmp_path / "retro"))).__name__ == "Olmo3Config"
    a = load_model(str(tmp_path / "ref"), "cpu", "float32")
    b = load_model(str(tmp_path / "retro"), "cpu", "float32")
    ids = torch.randint(3, 300, (2, 9))
    with torch.no_grad():
        assert torch.equal(a(input_ids=ids).logits, b(input_ids=ids).logits)
    del c["layer_types"]
    cf.write_text(_json.dumps(c))
    with pytest.raises(ValueError):
        load_model_config(str(tmp_path / "retro"))


def _write_vocab_only_repo(tok, d, mutate=None):
    """A checkpoint that ships vocab.json + merges.txt + tokenizer_config.json but no tokenizer.json (like
    OLMo-2-0325-32B-SFT)."""
    import json as _json
    d.mkdir()
    js = _json.loads(tok.backend_tokenizer.to_str())
    added = {t["id"] for t in js.get("added_tokens", [])}
    vocab = {k: v for k, v in tok.get_vocab().items() if v not in added}
    merges = [" ".join(x) if isinstance(x, list) else x for x in js["model"]["merges"]]
    if mutate == "id":
        k = sorted(vocab, key=vocab.get)[50]
        k2 = sorted(vocab, key=vocab.get)[51]
        vocab[k], vocab[k2] = vocab[k2], vocab[k]
    if mutate == "merges":
        merges = merges[1:] + merges[:1]
    (d / "vocab.json").write_text(_json.dumps(vocab))
    (d / "merges.txt").write_text("#version: 0.2\n" + "\n".join(merges) + "\n")
    (d / "tokenizer_config.json").write_text(_json.dumps({"added_tokens_decoder": {
        str(t["id"]): {"content": t["content"], "special": t.get("special", True)} for t in js.get("added_tokens", [])}}))
    return sorted(vocab, key=vocab.get)


def test_gate_compares_vocab_files_without_tokenizer_json(tmp_path, tiny):
    """No tokenizer.json: the gate compares vocabulary, added tokens and merges (rebuilding a tokenizer from these files
    would use the GPT-2 pre-tokenizer and encode text differently although every id means the same string)."""
    from p0.models import check_tokenizers
    tok = tiny[0]
    if tok.backend_tokenizer is None or "merges" not in tok.backend_tokenizer.to_str():
        pytest.skip("tiny tokenizer is not BPE")
    _write_vocab_only_repo(tok, tmp_path / "same")
    rep = check_tokenizers(tok, str(tmp_path / "same"), 10 ** 9, used_ids=range(len(tok)))
    assert rep["ok"] and rep["compared"].startswith("vocabulary files") and rep["vocab_conflicts"] == []
    order = _write_vocab_only_repo(tok, tmp_path / "swapped", mutate="id")
    rep = check_tokenizers(tok, str(tmp_path / "swapped"), 10 ** 9, used_ids=range(len(tok)))
    assert not rep["ok"] and len(rep["used_conflicts"]) == 2
    rep = check_tokenizers(tok, str(tmp_path / "swapped"), 10 ** 9, used_ids=[0])
    assert rep["ok"] and len(rep["vocab_conflicts"]) == 2           # unused conflicts are reported, do not fail
    _write_vocab_only_repo(tok, tmp_path / "merges", mutate="merges")
    rep = check_tokenizers(tok, str(tmp_path / "merges"), 10 ** 9, used_ids=[0])
    assert not rep["ok"] and "merges" in " ".join(rep["issues"])


def test_gate_fails_on_unloadable_tokenizer(tmp_path, tiny):
    """A checkpoint that ships a tokenizer.json the library cannot load must fail the gate (the old behaviour treated
    it like a checkpoint without a tokenizer and passed)."""
    from p0.models import check_tokenizers
    d = tmp_path / "broken"
    d.mkdir()
    (d / "tokenizer.json").write_text("{not json")
    (d / "tokenizer_config.json").write_text("{}")
    rep = check_tokenizers(tiny[0], str(d), 10 ** 9, used_ids=[0])
    assert not rep["ok"] and "not loadable" in " ".join(rep["issues"])
    e = tmp_path / "none"
    e.mkdir()
    rep = check_tokenizers(tiny[0], str(e), 10 ** 9, used_ids=[0])
    assert rep["ok"] and "no tokenizer" in " ".join(rep["issues"])


def test_diag_rows_explains_low_median_cosine():
    """diag_rows.row_stats: many small-norm rows turned around by a uniform small update give a low median row cosine
    with a high norm-weighted cosine and a small norm share of low-cosine rows; a uniformly rotated matrix does not."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from diag_rows import row_stats
    g = torch.Generator().manual_seed(0)
    a = torch.randn(400, 64, generator=g)
    a[:300] *= 0.02                                   # three quarters of the rows have tiny norm
    b = a + 0.05 * torch.randn(400, 64, generator=g)  # same-size update on every row
    s = row_stats(a, b)
    assert s["cos_median"] < 0.5 and s["cos_weighted_by_sq_norm"] > 0.95
    assert s["share_of_sq_norm_in_rows_cos_below_0.5"] < 0.05 and s["spearman_rownorm_vs_cos"] > 0.5
    q = s["by_base_norm_quartile"]
    assert q[0]["cos_median"] < 0.5 < q[3]["cos_median"]
    assert 0.5 < q[0]["update_row_norm_median"] / q[3]["update_row_norm_median"] < 2.0
    c = row_stats(a[300:], torch.randn(100, 64, generator=g))   # unrelated matrix: low everywhere
    assert c["cos_median"] < 0.3 and c["cos_weighted_by_sq_norm"] < 0.3


def test_diag_rows_zero_rows_and_heads():
    """Exactly-zero rows are counted (their cosine is 0 by convention) and excluded from the nonzero-row median;
    per-head summaries group rows by head_dim; the lineage comparison reports the weighted cosine and zero rows."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_lineage import compare
    from diag_rows import row_stats
    g = torch.Generator().manual_seed(1)
    a = torch.randn(16, 8, generator=g)
    a[:8] = 0                                         # two heads of four rows are exactly zero and stay zero
    b = a.clone()
    b[8:] += 0.01 * torch.randn(8, 8, generator=g)
    s = row_stats(a, b, keep_rows=True, head_dim=4)
    assert s["n_zero_rows_base"] == s["n_zero_rows_both"] == 8 and s["cos_median"] < 0.5
    assert s["nonzero_rows_cos_median"] > 0.99 and s["cos_weighted_by_sq_norm"] > 0.99
    assert s["heads"]["cos_median"][:2] == [0.0, 0.0] and min(s["heads"]["cos_median"][2:]) > 0.99
    assert len(s["rows"]["cos"]) == 16
    c = compare(a, b)
    assert c["zero_rows_base"] == 8 and c["cos_med"] < 0.5 < c["cos_w"]


def test_split_moves_decoder_inputs_to_tied_embedding_device(monkeypatch):
    """Tied embeddings (Gemma 2) put the embedding on the last device, while callers create input ids, masks and
    positions on the first. The decoder body must move all of its inputs (including position_ids, used by the
    rotary embedding before the first layer) to the embedding's device. On srvA the missing move gave 'tensors on
    cuda:0 and cuda:1' in Gemma2RotaryEmbedding (development log 8.22). With CPU devices the mismatch cannot occur,
    so the test records which modules move position_ids to which device."""
    from p0 import models as Mo
    m = _tiny("gemma2", seed=4, tie=True)
    assert Mo._tied(m)
    seen = []
    orig = Mo._move

    def spy(obj, device):
        if isinstance(obj, dict) and "position_ids" in obj:
            seen.append(str(device))
        return orig(obj, device)

    monkeypatch.setattr(Mo, "_move", spy)
    Mo.split_across(m, ["cpu", "cpu"])
    ids = torch.randint(3, 300, (2, 7))
    with torch.no_grad():
        m(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=torch.arange(7).expand(2, 7))
    assert seen, "no module moved the decoder inputs (position_ids) before the rotary embedding"
    inner_hooks = [h for h in m.model._forward_pre_hooks.values()]
    assert inner_hooks, "decoder body has no input-moving pre-hook"
    rot = getattr(m.model, "rotary_emb", None)
    assert rot is None or rot._forward_pre_hooks, "rotary embedding has no input-moving pre-hook"


def test_run_queue_waits_for_free_memory(tmp_path):
    """run_queue with min_free_mib hands out only GPUs with enough free memory (another user's process occupied
    GPUs 2 and 3 on srvA and two Tulu jobs ran out of memory, development log 8.22)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_phase0 as R
    busy = {"2": 7000, "3": 7000}
    seen = []
    jobs = [(f"j{i}", [sys.executable, "-c", "import os; print(os.environ['CUDA_VISIBLE_DEVICES'])"], 1)
            for i in range(3)]
    orig_popen = R.subprocess.Popen

    def popen(cmd, **kw):
        seen.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
        return orig_popen(cmd, **kw)

    R.subprocess.Popen = popen
    try:
        failed = R.run_queue(jobs, ["2", "3", "5"], tmp_path, min_free_mib=18000,
                             free_mib=lambda g: busy.get(g, 20000))
    finally:
        R.subprocess.Popen = orig_popen
    assert failed == [] and set(seen) == {"5"}          # every job ran on the one GPU with enough free memory


def test_run_queue_caps_gpus_in_use(tmp_path):
    """max_gpus: with eight GPUs listed and a cap of four, never more than four single-GPU jobs run at once, and all
    jobs finish (development log 8.36)."""
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_phase0 import run_queue
    marker = tmp_path / "running"
    marker.mkdir()
    cmd = [_s.executable, "-c",
           "import os,time,pathlib;d=pathlib.Path(%r);f=d/str(os.getpid());f.touch();"
           "n=len(list(d.iterdir()));open(%r,'a').write(f'{n}\\n');time.sleep(0.6);f.unlink()"
           % (str(marker), str(tmp_path / "counts"))]
    jobs = [(f"j{i}", cmd, 1) for i in range(10)]
    failed = run_queue(jobs, [str(g) for g in range(8)], tmp_path, max_gpus=4, poll=0.1)
    counts = [int(x) for x in (tmp_path / "counts").read_text().split()]
    assert failed == [] and len(counts) == 10 and max(counts) <= 4 and max(counts) >= 2


def test_gpu_free_mib_falls_back_when_nvidia_smi_fails(monkeypatch):
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_phase0 as R
    calls = []

    class Out:
        def __init__(self, s): self.stdout = s

    def fake_run(cmd, **kw):
        calls.append(cmd[0])
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-x"
        return Out("warning line\n40960\n")
    monkeypatch.setattr(R.subprocess, "run", fake_run)
    assert R.gpu_free_mib("GPU-x") == 40960 and calls == ["nvidia-smi", R.sys.executable]
