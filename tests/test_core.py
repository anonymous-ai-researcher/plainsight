"""Unit tests: data lists, metrics, prompts, exact scoring against an unbatched reference, lens, patching hooks."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from p0 import data_lists as D  # noqa: E402
from p0.metrics import hill1, hill2, shapley_2x2, valid_mass, within_set  # noqa: E402


def test_list_lengths():
    assert len(D.US_STATES) == 50 and len(set(D.US_STATES)) == 50
    assert len(D.ELEMENTS) == 118
    assert len(D.AFRICAN_COUNTRIES) == 54
    assert len(D.US_PRESIDENTS) == 45
    assert len(D.PLANETS) == 8 and len(D.CANADIAN_PROVINCES) == 10
    assert len(D.SAMANTA_TASKS) == 15
    assert len(D.SAMANTA_TASKS["prime_under_50"][1]) == 15
    assert len(D.SAMANTA_TASKS["prime_under_200"][1]) == 46
    assert len(D.SAMANTA_PREFIXES) == len(set(D.SAMANTA_PREFIXES))


def test_no_surface_shared_across_entities():
    from p0.tasks import KNOWLEDGE_TASKS
    for task, (_, ents) in KNOWLEDGE_TASKS.items():
        seen = {}
        for name, surfaces in ents:
            for s in surfaces:
                assert s not in seen, (task, s, name, seen.get(s))
                seen[s] = name


def test_hill_numbers():
    assert hill1(np.log([0.25] * 4)) == pytest.approx(4.0)
    assert hill2(np.log([0.25] * 4)) == pytest.approx(4.0)
    assert hill1([0.0, -1e9]) == pytest.approx(1.0, abs=1e-6)
    lp = np.log([0.1, 0.2, 0.3])  # unnormalized: valid mass 0.6
    assert valid_mass(lp) == pytest.approx(0.6)
    assert within_set(lp).sum() == pytest.approx(1.0)
    assert hill1(lp) == hill1(np.log([1, 2, 3]))  # scale invariant


def test_shapley_sums_to_gap():
    rng = np.random.default_rng(0)
    for _ in range(100):
        L = rng.normal(size=4)
        d = shapley_2x2(*L)
        assert d["context"] + d["weights"] == pytest.approx(d["G"])


def test_instances_build():
    from p0.tasks import build_instances
    cfg = {"tasks": {"jang": True, "rng": True, "samanta": True, "samanta_n_prefixes": 20, "knowledge": True}}
    insts = build_instances(cfg)
    assert len({i.uid for i in insts}) == len(insts)
    for i in insts:
        if i.target is not None:
            assert sum(i.target) == pytest.approx(1.0)
            assert len(i.target) == len(i.entities)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import tiny as T
    d = tmp_path_factory.mktemp("tiny")
    T.build(str(d))
    from p0.models import load_model, load_tokenizer
    tok = load_tokenizer(str(d / "tok"))
    base = load_model(str(d / "base"), "cpu", "float32")
    post = load_model(str(d / "post"), "cpu", "float32")
    return d, tok, base, post


def _ref_logprob(model, ids, cand, term):
    with torch.no_grad():
        x = torch.tensor([ids + cand])
        lp = torch.log_softmax(model(input_ids=x).logits[0].float(), -1)
    s = sum(lp[len(ids) - 1 + j, t].item() for j, t in enumerate(cand))
    e = torch.logsumexp(lp[len(ids) + len(cand) - 1, term], 0).item()
    return s, e


def test_scoring_matches_unbatched_reference(tiny):
    d, tok, base, post = tiny
    from p0.prompts import candidate_ids, render, terminator_ids
    from p0.scoring import score_sequences
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": True,
                                       "knowledge_tasks": ["us_states"]}})[:3] + \
        build_instances({"tasks": {"jang": False, "rng": False, "samanta": False, "knowledge": True,
                                   "knowledge_tasks": ["us_states"]}})[:2]
    term = terminator_ids(tok)
    assert len(term) >= 2
    for ctx in ("chat", "base"):
        items = []
        for k, inst in enumerate(insts):
            r = render(inst, ctx, tok)
            for e, surf in enumerate(candidate_ids(inst, r.answer_lead, tok)):
                for s, ids in enumerate(surf):
                    items.append(((k, e, s), r.prompt_ids, ids))
        got = score_sequences(post, items, term, tok.pad_token_id, "cpu", max_tokens=600, max_batch=7)
        for key, p, c in items[:: max(1, len(items) // 25)]:
            ref = _ref_logprob(post, p, c, term)
            assert got[key][0] == pytest.approx(ref[0], abs=1e-3)
            assert got[key][1] == pytest.approx(ref[1], abs=1e-3)


def test_lens_last_layer_equals_output(tiny):
    d, tok, base, post = tiny
    from p0.prompts import render
    from p0.scoring import decision_states
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False}})[:4]
    prompts = [render(i, "chat", tok).prompt_ids for i in insts]
    fts = [[5, 6, 7]] * len(prompts)
    res = decision_states(post, prompts, fts, tok.pad_token_id, "cpu", temps=[1.0, 2.0], lens=True, max_batch=3)
    for r in res:
        assert r["lens_vm"][-1] == pytest.approx(r["ft_vm"], rel=1e-4)
        assert r["lens_n1"][-1] == pytest.approx(r["ft_n1"], rel=1e-4)
        assert r["lens_kl"][-1] == pytest.approx(0.0, abs=1e-5)
        t1 = [c for c in r["temp_curve"] if c[0] == 1.0][0]
        assert t1[1] == pytest.approx(r["ft_vm"], rel=1e-5)


def test_patching_identity_and_self_patch(tiny):
    d, tok, base, post = tiny
    from p0.patching import patch_screen
    from p0.prompts import render
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False}})[:4]
    prompts = [render(i, "chat", tok).prompt_ids for i in insts]
    fts = [[5, 6, 7, 8]] * len(prompts)
    # Patching a model with its own activations must leave the output unchanged.
    recs = patch_screen(post, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2,
                        variants=("last", "all"))
    for r in recs:
        for v in ("last", "all"):
            for vm, n1 in r["layers"][v]:
                assert vm == pytest.approx(r["post"][0], rel=1e-4)
                assert n1 == pytest.approx(r["post"][1], rel=1e-4)
    # Patching base 'all' positions at the last layer reproduces the base residual stream entering the final norm.
    recs = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", max_batch=2,
                        variants=("last", "all", "shuffle", "random"))
    assert all(len(r["layers"]["random"]) == 4 for r in recs)


def test_patching_two_devices_identical(tiny):
    """base_device != device takes the cross-device branch (residuals moved to the post device); on CPU we force it
    with 'cpu:0' vs 'cpu'. Results must be identical to the single-device run."""
    d, tok, base, post = tiny
    from p0.patching import patch_screen
    from p0.prompts import render
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False}})[:4]
    prompts = [render(i, "chat", tok).prompt_ids for i in insts]
    fts = [[5, 6, 7, 8]] * len(prompts)
    kw = dict(max_batch=2, variants=("last", "all", "shuffle", "random"), seed=3)
    a = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu", **kw)
    b = patch_screen(base, post, prompts, fts, [1, 0, 3, 2], tok.pad_token_id, "cpu:0", base_device="cpu", **kw)
    for ra, rb in zip(a, b):
        assert ra["base"] == pytest.approx(rb["base"]) and ra["post"] == pytest.approx(rb["post"])
        for v in ra["layers"]:
            for x, y in zip(ra["layers"][v], rb["layers"][v]):
                assert x == pytest.approx(y, rel=1e-6, abs=1e-9)


def test_queue_gives_two_gpus_to_a_job(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_phase0 import run_queue
    py = sys.executable
    show = [py, "-c", "import os; print('CVD=' + os.environ['CUDA_VISIBLE_DEVICES'])"]
    jobs = [("one_a", show, 1), ("two_b", show, 2), ("two_c", show, 2), ("one_d", show, 1)]
    failed = run_queue(jobs, ["g0", "g1", "g2"], tmp_path)
    assert failed == []
    seen = {n: (tmp_path / f"{n}.log").read_text().strip() for n, _, _ in jobs}
    assert seen["one_a"].count(",") == 0 and seen["one_d"].count(",") == 0
    assert seen["two_b"].count(",") == 1 and seen["two_c"].count(",") == 1
    for n in ("two_b", "two_c"):
        g = seen[n].split("=")[1].split(",")
        assert len(set(g)) == 2 and set(g) <= {"g0", "g1", "g2"}


def test_split_ref():
    from p0.models import split_ref
    assert split_ref("allenai/OLMo-2-0425-1B@stage2-ingredient3-step23852-tokens51B") == \
        ("allenai/OLMo-2-0425-1B", "stage2-ingredient3-step23852-tokens51B")
    assert split_ref("allenai/Olmo-3-1025-7B") == ("allenai/Olmo-3-1025-7B", None)
