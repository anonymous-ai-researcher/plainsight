"""A11: sampled answers at the A8 operating points (parsing, sampling with a KV cache, steering, analysis)."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import run_gen as RG  # noqa: E402
import analyze_gen as AG  # noqa: E402


def test_method_params_and_transform():
    assert RG.method_params("steer_a1.25") == (1.25, 1.0, None)
    assert RG.method_params("temp_T1.25") == (0.0, 1.25, None)
    assert RG.method_params("minp_m0.2_T4") == (0.0, 4.0, 0.2)
    z = torch.tensor([[2.0, 1.0, 0.0, -3.0]])
    lp = RG.transform(z, 1.0, 0.5)
    assert torch.isinf(lp[0, 1:]).all() and abs(float(lp[0, 0])) < 1e-6
    assert torch.allclose(RG.transform(z, 2.0, None).exp().sum(), torch.tensor(1.0))


def test_strict_and_lenient_match():
    cands = [[[5, 6], [7]], [[5, 8]]]            # entity 0: "5 6" or "7"; entity 1: "5 8"; shared prefix [5]
    terms = {99}
    assert RG.match([6, 99], cands, 1, terms) == 0
    assert RG.match([8, 99], cands, 1, terms) == 1
    assert RG.match([6, 3, 99], cands, 1, terms) is None     # extra text before the terminator
    assert RG.match([6], cands, 1, terms) is None            # no terminator
    surf = [{"hearts"}, {"spades", "spade"}]
    assert RG.match_text(" Spades.\nmore", surf) == 1
    assert RG.match_text("hearts, spades", surf) == 0
    assert RG.match_text("The hearts", surf) is None


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tiny import build
    from transformers import AutoModelForCausalLM, AutoTokenizer
    d = build(str(tmp_path_factory.mktemp("tiny")))
    m = AutoModelForCausalLM.from_pretrained(d / "post").eval()
    return m, AutoTokenizer.from_pretrained(d / "tok")


def test_cached_sampling_matches_full_recompute(tiny):
    m, tok = tiny
    prompts = [tok("Heads Tails A B")["input_ids"], tok("C")["input_ids"]]      # different lengths: left padding
    g = torch.Generator().manual_seed(0)
    out = RG.sample(m, prompts, tok.pad_token_id, "cpu", 2, 1e-4, None, 6, {-1}, g, every=True)
    for p, gs in zip(prompts, out):
        seq = list(p)
        for t in gs[0]:
            with torch.no_grad():
                nxt = int(m(torch.tensor([seq])).logits[0, -1].argmax())
            assert t == nxt
            seq.append(t)
        assert gs[0] == gs[1]                                                    # near-greedy: identical samples


def test_steering_acts_on_the_prompt_pass_only(tiny):
    m, tok = tiny
    p = [tok("Heads Tails")["input_ids"]]
    d = m.config.hidden_size
    vec = torch.zeros(d); vec[0] = 50.0

    g = torch.Generator().manual_seed(0)
    a = RG.sample(m, p, tok.pad_token_id, "cpu", 1, 1e-4, None, 4, {-1}, g, every=True)[0][0]
    g = torch.Generator().manual_seed(0)
    b = RG.sample(m, p, tok.pad_token_id, "cpu", 1, 1e-4, None, 4, {-1}, g, layer=1, vec=vec, every=True)[0][0]
    assert a[0] != b[0] or a != b                                                # the edit changes the decision
    # reference without a cache: the edit sits at the decision position only (later positions unedited, but they
    # attend to the edited state there, as the cached run does)
    k = len(p[0]) - 1

    def h(_m, _i, out):
        x = out[0] if isinstance(out, tuple) else out
        x[:, k, :] += vec
        return out
    hk = m.model.layers[1].register_forward_hook(h)
    seq = list(p[0])
    try:
        for t in b:
            with torch.no_grad():
                nxt = int(m(torch.tensor([seq])).logits[0, -1].argmax())
            assert t == nxt
            seq.append(t)
    finally:
        hk.remove()
    assert len(m.model.layers[1]._forward_hooks) == 0


def _rows(n_tasks=10, per=4, seed=0):
    rng = np.random.default_rng(seed)
    R = []
    for t in range(n_tasks):
        for j in range(per):
            meth = {}
            for name, k in (("base", 4), ("post", 1), ("steer", 3), ("temp", 2), ("minp", 2), ("temp_all", 2),
                            ("minp_all", 1)):
                c = {str(e): int(rng.integers(5, 15)) for e in range(k)}
                meth[name] = {"counts": c, "n_valid": sum(c.values()), "n": 60, "counts_text": c,
                              "n_valid_text": sum(c.values())}
            R.append({"uid": f"{t}_{j}", "task": f"t{t}", "template_id": j, "n_entities": 5, "methods": meth})
    return R


def test_analysis_detects_planted_sampled_advantage(tmp_path):
    rd = tmp_path / "results_gen"; (rd / "gen").mkdir(parents=True)
    pr = tmp_path / "results_pareto" / "analysis_pareto"; pr.mkdir(parents=True)
    ops = {m: {"cell": c, "gain": g} for m, c, g in (("steer", "steer_a1", 0.5), ("temp", "temp_T1.25", 0.2),
                                                      ("minp", "minp_m0.1_T2", 0.3))}
    (pr / "summary_pareto.json").write_text(json.dumps({"families": {"fa": {"base": {"operating_points": ops},
                                                                          "chat": {"operating_points": ops}}}}))
    for name in ("fa__gen.jsonl.gz", "fa__chat__gen.jsonl.gz"):
        with gzip.open(rd / "gen" / name, "wt") as f:
            for r in _rows():
                f.write(json.dumps(r) + "\n")
    cfg = {"seed": 13, "results_dir": str(rd), "a7": {"layers": {"fa": {"steer": 1}}},
           "gen": {"pareto_results_dir": "results_pareto", "primary": ["fa"], "alpha": 0.01}}
    cp = tmp_path / "c.yaml"
    import yaml
    cp.write_text(yaml.safe_dump(cfg))
    sys.argv = ["x", "--config", str(cp), "--n_boot", "500"]
    AG.main()
    S = json.loads((rd / "analysis_gen" / "summary_gen.json").read_text())["families"]["fa"]
    assert S["methods"]["steer"]["logn1"]["est"] > S["methods"]["temp"]["logn1"]["est"]
    assert S["a11"] is True and S["agreement_spearman"] > 0.9
    assert S["methods"]["post"]["logn1"]["est"] == 0.0
    sys.argv = ["x", "--config", str(cp), "--n_boot", "500", "--context", "chat"]
    AG.main()
    C = json.loads((rd / "analysis_gen" / "summary_gen__chat.json").read_text())
    assert C["context"] == "chat" and C["families"]["fa"]["a11c_reported"] is True
    assert (rd / "analysis_gen" / "summary_gen.json").exists()


def test_decision_step_only_transform(tiny):
    """every=False: the near-greedy temperature acts at the first step only; with every=True all steps are greedy."""
    m, tok = tiny
    p = [tok("Heads Tails")["input_ids"]]
    firsts, rests = set(), set()
    for s in range(6):
        g = torch.Generator().manual_seed(s)
        o = RG.sample(m, p, tok.pad_token_id, "cpu", 1, 1e-7, None, 4, {-1}, g)[0][0]
        firsts.add(o[0]); rests.add(tuple(o[1:]))
    assert len(firsts) == 1 and len(rests) > 1
