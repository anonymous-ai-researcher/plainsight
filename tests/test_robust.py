"""A13 to A15 (preregistration/PREREG_A13_A15.md): samplers, prompt variants, generic corpus, model-level smoke runs, analyses."""
from __future__ import annotations

import gzip
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from run_trunc import stats, top_invalid, truncate  # noqa: E402


# ------------------------------------------------------------------------------------------------------ samplers
def test_truncation_matches_transformers_warpers():
    from transformers.generation.logits_process import MinPLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    g = torch.Generator().manual_seed(0)
    z = torch.randn(6, 300, generator=g) * 3
    z[0, :5] = torch.tensor([5.0, 5.0, 4.0, 1.0, 0.5])         # ties at the top
    for T in (1.0, 1.7):
        lp = torch.log_softmax(z / T, dim=-1)
        for p in (0.5, 0.9, 0.99):
            ref = torch.isfinite(TopPLogitsWarper(p, min_tokens_to_keep=1)(None, lp.clone()))
            assert torch.equal(truncate(lp, "topp", p), ref), (T, p)
        for k in (1, 3, 20):
            ref = torch.isfinite(TopKLogitsWarper(k)(None, lp.clone()))
            mine = truncate(lp, "topk", k)
            assert (mine >= ref).all() and mine.sum(-1).ge(k).all()        # ties at the k-th value are kept
        for m in (0.02, 0.2):
            ref = torch.isfinite(MinPLogitsWarper(m)(None, lp.clone()))
            assert torch.equal(truncate(lp, "minp", m), ref), (T, m)


def test_stats_with_truncation_renormalizes_and_records_kept_set():
    lp = torch.log_softmax(torch.tensor([[3.0, 2.0, 1.0, 0.0, -5.0]]), dim=-1)
    ft = [[1, 2, 4]]
    inv = top_invalid(lp, ft)
    assert inv == [0]
    keep = truncate(lp, "topk", 3)                                  # keeps tokens 0, 1, 2
    vm, n1, mask, inv_kept = stats(lp, ft, keep, inv)[0]
    q = torch.softmax(torch.tensor([3.0, 2.0, 1.0]), 0)
    assert math.isclose(vm, float(q[1] + q[2]), rel_tol=1e-5)
    r = torch.tensor([q[1], q[2]]) / (q[1] + q[2])
    assert math.isclose(n1, float(torch.exp(-(r * r.log()).sum())), rel_tol=1e-5)
    assert mask == 0b011 and inv_kept == 1                          # ft_ids[0], ft_ids[1] kept; token 0 kept
    keep1 = truncate(lp, "topk", 1)                                 # only the invalid top token
    vm1, n11, mask1, inv1 = stats(lp, ft, keep1, inv)[0]
    assert vm1 == 0.0 and math.isnan(n11) and mask1 == 0 and inv1 == 1


# ------------------------------------------------------------------------------------------------- prompt variants
def test_fewshot_variants():
    from p0.prompts import DEMOS, DEMOS_ALT, FEWSHOT_HEADER, FEWSHOT_INTRO, fewshot_header
    assert fewshot_header("base") == FEWSHOT_HEADER == fewshot_header("base_k3")
    assert fewshot_header("base_k0") == FEWSHOT_INTRO
    assert fewshot_header("base_k5").startswith(FEWSHOT_HEADER) and fewshot_header("base_k5").count("Question:") == 5
    assert fewshot_header("base_alt3").count("Question:") == 3
    with pytest.raises(ValueError):
        fewshot_header("base_k6")
    from p0 import data_a7 as D7
    from p0 import tasks as T
    answers = set()
    for d in (T.KNOWLEDGE_TASKS, T.HELDOUT_KNOWLEDGE_TASKS):
        for v in d.values():
            for x in v:
                if isinstance(x, (list, tuple)) and len(x) > 3:
                    for e in x:
                        answers |= set(e[1]) if isinstance(e, (list, tuple)) else {e}
    for _, (_, ents, *_r) in D7.A7_TASKS.items():
        for n, forms in ents:
            answers |= set(forms)
    for _, a in DEMOS + DEMOS_ALT:
        assert a not in answers, a


def test_render_registered_context_unchanged():
    from p0.prompts import FEWSHOT_HEADER, render
    from p0.tasks import Instance

    class Tok:
        def __call__(self, text, add_special_tokens=True):
            return {"input_ids": [ord(c) for c in text]}
    inst = Instance(uid="u", tier=2, family="k", task="t", template_id="0", question="Name a planet.",
                    reply_hint="name", prefill="", entities=[("Mars", ["Mars"])])
    r = render(inst, "base", Tok())
    assert r.text == FEWSHOT_HEADER + "Question: Name a planet.\nAnswer:" and r.answer_lead == " "
    r0 = render(inst, "base_k0", Tok())
    assert r0.text.endswith("Question: Name a planet.\nAnswer:") and r0.text.count("Question:") == 1


# ------------------------------------------------------------------------------------------------- generic corpus
def test_generic_corpus():
    from run_generic import read_passages
    P = read_passages(ROOT / "data" / "generic" / "passages.txt")
    assert len(P) == 204 and len(set(P)) == len(P)
    banned = re.compile(r"\b(chess|sunday|monday|red|blue|violin|piano|planet|mars|jupiter|helium|oxygen)\b", re.I)
    assert not [p for p in P if banned.search(p)]
    assert all("?" not in p for p in P)


# ------------------------------------------------------------------------------------------------ model smoke runs
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import tiny as T
    from p0.models import load_model, load_tokenizer
    d = tmp_path_factory.mktemp("tiny_robust")
    T.build(str(d))
    tok = load_tokenizer(str(d / "tok"))
    return tok, load_model(str(d / "base"), "cpu", "float32"), load_model(str(d / "post"), "cpu", "float32")


def _prompts(tok):
    from p0.prompts import candidate_ids, decision_split, render
    from p0.tasks import build_instances
    insts = build_instances({"tasks": {"jang": True, "rng": False, "samanta": False, "knowledge": False,
                                       "knowledge_heldout": False, "single_answer": False}})[:6]
    P = []
    for i in insts:
        r = render(i, "base", tok)
        prefix, ft = decision_split(candidate_ids(i, r.answer_lead, tok))
        P.append(dict(ds_prompt=list(r.prompt_ids) + prefix, ft_ids=ft, pad=tok.pad_token_id))
    return P


def test_trunc_run_post_smoke(tiny):
    from run_trunc import run_base, run_post
    tok, base, post = tiny
    P = _prompts(tok)
    d = post.config.hidden_size
    v = torch.randn(d, generator=torch.Generator().manual_seed(1)) * 0.5
    C = {"temps": [1.0, 2.0], "min_p": [0.1], "top_p": [0.9, 1.0], "top_k": [2, 1000], "alphas": [0, 1.0]}
    clean, lpft, inv, cells = run_post(post, P, 1, v, C, "cpu", 4096, 4)
    assert len(cells) == len(P)
    for c, cl, p in zip(cells, clean, P):
        assert c["steer_a0"] == cl and c["temp_T1"][:2] == cl
        assert c["topk_k1000_T1"][:2] == pytest.approx(cl)          # keeping everything changes nothing
        assert c["topk_k1000_T1"][2] == (1 << len(p["ft_ids"])) - 1
        assert set(c) >= {"minp_m0.1_T2", "topp_p0.9_T2", "topk_k2_T1", "steer_a1"}
    sb, lb = run_base(base, P, "cpu", 4096, 4)
    assert len(sb) == len(P) and all(len(x) == len(p["ft_ids"]) for x, p in zip(lb, P))


def test_generic_steer_smoke(tiny):
    from p0 import budget as B
    from run_generic import generic_prompts, residuals, run_steer
    tok, base, post = tiny
    G = generic_prompts(tok, ["Heads Tails A B C", "probability of the number"], [0.5, 1.0])
    assert len(G) == 4 and len(G[0]["ids"]) < len(G[1]["ids"])
    Hb = residuals(base, [g["ids"] for g in G], 1, tok.pad_token_id, "cpu", 4096, 4)
    Hp = residuals(post, [g["ids"] for g in G], 1, tok.pad_token_id, "cpu", 4096, 4)
    U, mu = B.difference_basis(Hb - Hp, 1)
    vg = (U[:, 0] @ mu) * U[:, 0]
    assert vg.shape == (post.config.hidden_size,) and float(vg.norm()) > 0
    P = _prompts(tok)
    clean, cells = run_steer(post, P, 1, {"steer": vg, "gen": -vg}, [0, 1.0], "cpu", 4096, 4)
    assert all(c["steer_a0"] == cl == c["gen_a0"] for c, cl in zip(cells, clean))


# ---------------------------------------------------------------------------------------------------- analyses
def _cfg(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "robust.yaml").read_text())
    cfg["results_dir"] = str(tmp_path / "results_robust")
    p = tmp_path / "robust.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return cfg, p


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _run(script, cfg_path):
    r = subprocess.run([sys.executable, script, "--config", str(cfg_path), "--n_boot", "300"], cwd=ROOT / "scripts",
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_analyze_trunc_synthetic(tmp_path):
    cfg, cp = _cfg(tmp_path)
    rng = np.random.default_rng(0)
    for fam in cfg["a7"]["layers"]:
        rows = []
        for ctx in ("base", "chat"):
            for s, nt in (("select", 6), ("test", 10), ("single", 3)):
                for t in range(nt):
                    for j in range(5):
                        e = rng.normal(0, 0.05)
                        cell = lambda g, dv, extra=None: [0.9 + dv, math.exp(0.5 + g + e)] + (extra or [])  # noqa: E731
                        cells = {"steer_a0": cell(0, 0), "steer_a1": cell(0.3, -0.01), "temp_T1": cell(0, 0),
                                 "temp_T2": cell(0.15, -0.015), "minp_m0.1_T1": cell(0, 0, [0b111, 0]),
                                 "minp_m0.1_T2": cell(0.5, -0.01, [0b111, 1]), "topp_p0.9_T1": cell(0, 0, [0b011, 0]),
                                 "topp_p0.9_T2": cell(0.35, -0.01, [0b011, 1]), "topk_k3_T1": cell(0, 0, [0b001, 0]),
                                 "topk_k3_T2": cell(0.2, -0.01, [0b001, 0])}
                        rows.append(dict(uid=f"{ctx}{s}{t}{j}", task=f"{s}{t}", tier=2, set=s, context=ctx,
                                         ft_ids=[1, 2, 3], base=[0.9, math.exp(1.2 + e)], base_lp_ft=[-1.0, -1.1, -1.2],
                                         post_clean=cell(0, 0), post_lp_ft=[-0.1, -3, -4], top_invalid=0, cells=cells))
        _write(Path(cfg["results_dir"]) / "trunc" / f"{fam}__trunc.jsonl.gz", rows)
    _run("analyze_trunc.py", cp)
    S = json.loads((Path(cfg["results_dir"]) / "analysis_trunc" / "summary_trunc.json").read_text())
    E = S["families"]["olmo2_7b"]["base"]
    assert E["operating_points"]["topp"]["cell"] == "topp_p0.9_T2"
    assert E["operating_points"]["topp"]["mechanism"]["alt_kept"] == pytest.approx(2 / 3)
    assert E["operating_points"]["topk"]["mechanism"]["invalid_kept"] == 0
    assert E["tests"]["topp_vs_temp"]["p_holm"] < 0.01 and "p_two" in E["tests"]["minp_vs_topp"]
    assert S["predictions"]["minp_vs_topk"]["held_in"] == 3


def test_analyze_generic_synthetic(tmp_path):
    cfg, cp = _cfg(tmp_path)
    rng = np.random.default_rng(1)
    for fam in cfg["a7"]["layers"]:
        rows = []
        for s, nt in (("select", 6), ("test", 10), ("single", 3)):
            for t in range(nt):
                for j in range(5):
                    e = rng.normal(0, 0.05)
                    cell = lambda g, dv: [0.9 + dv, math.exp(0.5 + g + e)]  # noqa: E731
                    cells = {"steer_a0": cell(0, 0), "steer_a1": cell(0.4, -0.01), "gen_a0": cell(0, 0),
                             "gen_a1": cell(0.1, -0.01)}
                    for k in range(5):
                        cells[f"rand{k}_a0"] = cell(0, 0)
                        cells[f"rand{k}_a1"] = cell(0.0, -0.002)
                    rows.append(dict(uid=f"{s}{t}{j}", task=f"{s}{t}", tier=2, set=s, context="base",
                                     base=[0.9, math.exp(1.3 + e)], post_clean=cell(0, 0), cells=cells))
        d = Path(cfg["results_dir"]) / "generic"
        _write(d / f"{fam}__generic.jsonl.gz", rows)
        (d / f"{fam}__generic_meta.json").write_text(json.dumps(dict(
            layer=1, norm_v=2.0, norm_v_g_raw=1.0, cos_v_vg=0.2, cos_null_q99=0.05, cos_null_mean=0.01,
            mu_g_along_v=0.1, mu_g_norm=1.0, n_passages=204, n_generic_prompts=408)))
    _run("analyze_generic.py", cp)
    S = json.loads((Path(cfg["results_dir"]) / "analysis_generic" / "summary_generic.json").read_text())
    E = S["families"]["qwen25_7b"]
    assert E["operating_points"]["steer"]["recovery"] == pytest.approx(0.4 / 0.8, rel=0.05)
    assert E["operating_points"]["gen"]["recovery"] == pytest.approx(0.1 / 0.8, rel=0.1)
    assert S["predictions"]["steer_vs_gen"]["held_in"] == 3


def test_analyze_shots_synthetic(tmp_path):
    cfg, cp = _cfg(tmp_path)
    C = cfg["a15"]
    rng = np.random.default_rng(2)
    for fam in C["families"]:
        post = cfg["families"][fam]["main_post"]
        for key in ("base", post):
            for ctx in C["contexts"]:
                rows = []
                for tier in (1, 2):
                    for t in range(8):
                        for j in range(6):
                            lnb = 2.0 - (0.8 if key != "base" else 0) - (0.2 if ctx == "chat" and key != "base" else 0)
                            ln = lnb + rng.normal(0, 0.05)
                            rows.append(dict(uid=f"{tier}{t}{j}", tier=tier, task=f"{tier}t{t}", N1=math.exp(ln),
                                             valid_mass=0.9))
                _write(Path(cfg["results_dir"]) / "shots" / f"{fam}__{key}__{ctx}.jsonl.gz", rows)
    r = subprocess.run([sys.executable, "analyze_shots.py", "--config", str(cp), "--n_boot", "300",
                        "--main_summary", str(tmp_path / "none.json")], cwd=ROOT / "scripts", capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    S = json.loads((Path(cfg["results_dir"]) / "analysis_shots" / "summary_shots.json").read_text())
    x = S["families"]["olmo2_7b"]["variants"]["base"]["tier1"]
    assert x["G"]["est"] == pytest.approx(1.0, abs=0.05) and x["format_share"]["est"] == pytest.approx(0.1, abs=0.05)
    assert S["predictions"]["i_max_share"]["violations"] == [] and S["predictions"]["ii_sign"]["checked"] > 0
