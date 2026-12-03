"""Bounded-budget patching (phase 2, amendment A6): exactness of every edit on tiny models."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from p0 import budget as B  # noqa: E402
from p0.models import decoder_layers  # noqa: E402
from p0.patching import run_patched  # noqa: E402
from p0.scoring import _forward_last_k, _pad_left  # noqa: E402

ARCHS = ["llama", "olmo2", "olmo3", "qwen2"]


def _tiny(arch, seed=0, vocab=300, layers=4):
    from transformers import CONFIG_MAPPING, AutoModelForCausalLM
    c = CONFIG_MAPPING[arch](hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
                             num_key_value_heads=2, vocab_size=vocab, max_position_embeddings=256, head_dim=16,
                             eos_token_id=1, bos_token_id=2, pad_token_id=0, tie_word_embeddings=False)
    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_config(c).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def _pair(arch):
    """post = base with perturbed attention and MLP weights; embeddings, norms and unembedding shared."""
    base = _tiny(arch, seed=0)
    post = _tiny(arch, seed=0)
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for n, p in post.named_parameters():
            if any(s in n for s in ("self_attn", "mlp")):
                p.add_(0.5 * p.std() * torch.randn(p.shape, generator=g))
    return base, post


def _inputs(n=3, T=9):
    g = torch.Generator().manual_seed(1)
    seqs = [torch.randint(3, 300, (T - j,), generator=g).tolist() for j in range(n)]
    return _pad_left(seqs, 0, "cpu")


def _logits(m, ids, mask, pos):
    with torch.no_grad():
        return _forward_last_k(m, ids, mask, pos, 1)[:, -1, :].float()


@pytest.mark.parametrize("arch", ARCHS)
def test_no_edit_and_identity_edits(arch):
    base, post = _pair(arch)
    ids, mask, pos = _inputs()
    ref = _logits(post, ids, mask, pos)
    assert torch.allclose(B.run_edited(post, ids, mask, pos, []), ref, atol=1e-5)
    c = B.capture(post, ids, mask, pos)
    assert torch.allclose(c["logits"], ref, atol=1e-5)
    d = c["resid"].shape[-1]
    # replacing the decision-position residual by itself, the MLP output by itself, own heads, own neurons, own scale
    edits = [("resid", 1, torch.eye(d), c["resid"][1]), ("mlp", 2, c["mlp"][2]),
             ("heads", 0, [0, 3], B.head_contributions(post, c["z"][0], 0, [0, 3])),
             ("neurons", torch.tensor([1, 7]), c["down_in"][:, [1, 7]]), ("norm_scale", c["final_rms"])]
    assert torch.allclose(B.run_edited(post, ids, mask, pos, edits), ref, atol=1e-4)


@pytest.mark.parametrize("arch", ARCHS)
def test_full_rank_copy_equals_residual_patch(arch):
    """k = d copies the whole residual (equals the unbounded last-position patch); k = 0 changes nothing."""
    base, post = _pair(arch)
    ids, mask, pos = _inputs()
    cb = B.capture(base, ids, mask, pos)
    d = cb["resid"].shape[-1]
    for l in (0, 2):
        def fn(h, l=l):
            h = h.clone(); h[:, -1, :] = cb["resid"][l]; return h
        want = run_patched(post, ids, mask, pos, l, fn)
        got = B.run_edited(post, ids, mask, pos, [("resid", l, torch.eye(d), cb["resid"][l])])
        assert torch.allclose(got, want, atol=1e-4)
        same = B.run_edited(post, ids, mask, pos, [("resid", l, torch.zeros(d, d), cb["resid"][l])])
        assert torch.allclose(same, _logits(post, ids, mask, pos), atol=1e-5)


@pytest.mark.parametrize("arch", ARCHS)
def test_all_components_from_base_give_base_output(arch):
    """With shared embeddings, norms and unembedding, copying every head and every MLP output of the base model at
    the decision position, at every layer, makes the decision-position residual equal to the base model's, hence
    the output equal to the base model's. This checks the head split (W_O slices) and the MLP edit exactly."""
    base, post = _pair(arch)
    ids, mask, pos = _inputs()
    cb = B.capture(base, ids, mask, pos)
    H, _ = B.n_heads(post)
    L = len(decoder_layers(post))
    edits = []
    for l in range(L):
        edits.append(("heads", l, list(range(H)), B.head_contributions(base, cb["z"][l], l, range(H))))
        edits.append(("mlp", l, cb["mlp"][l]))
    got = B.run_edited(post, ids, mask, pos, edits)
    assert torch.allclose(got, cb["logits"], atol=1e-3), float((got - cb["logits"]).abs().max())
    # and a strict subset does not
    part = B.run_edited(post, ids, mask, pos, edits[:2])
    assert not torch.allclose(part, cb["logits"], atol=1e-3)


@pytest.mark.parametrize("arch", ARCHS)
def test_head_contributions_sum_to_o_proj(arch):
    base, _ = _pair(arch)
    ids, mask, pos = _inputs()
    c = B.capture(base, ids, mask, pos)
    H, _ = B.n_heads(base)
    W = B.attn_out_proj(decoder_layers(base)[1]).weight
    full = c["z"][1] @ W.T.float()
    assert torch.allclose(B.head_contributions(base, c["z"][1], 1, range(H)).sum(1), full, atol=1e-5)


def test_norm_scale_matches_manual():
    """norm_scale(r) multiplies the final-norm output by rms(x_post) / r."""
    base, post = _pair("llama")
    ids, mask, pos = _inputs()
    cp = B.capture(post, ids, mask, pos)
    r = cp["final_rms"] * 2.0          # pretend the base rms is twice as large: the output must halve
    got = B.run_edited(post, ids, mask, pos, [("norm_scale", r)])
    from p0.models import final_norm, unembed
    h = cp["resid"][-1]
    want = unembed(post)(final_norm(post)(h[:, None, :]) * 0.5)[:, -1, :]
    assert torch.allclose(got, want.float(), atol=1e-4)


def test_difference_basis_and_random_basis():
    g = torch.Generator().manual_seed(0)
    A = torch.randn(64, 2, generator=g)
    delta = torch.randn(40, 2, generator=g) @ A.T            # rank 2
    U, mu = B.difference_basis(delta, 4)
    P2 = B.projector(U[:, :2])
    assert torch.allclose(delta @ P2, delta, atol=1e-4)      # the top 2 directions span the differences
    assert torch.allclose(mu, delta.mean(0), atol=1e-5)
    Q = B.random_basis(64, 8, g)
    assert torch.allclose(Q.T @ Q, torch.eye(8), atol=1e-5)


def test_entropy_neurons_found():
    """A planted neuron whose output direction is flat over the vocabulary (low LogitVar) and large is found first."""
    m = _tiny("llama")
    WU = B.unembed(m).weight
    with torch.no_grad():
        WU[:, 0] = 0.3                     # coordinate 0 adds the same logit to every token: zero LogitVar
        e = torch.zeros(WU.shape[1]); e[0] = 1.0
        Wd = B.down_proj(m).weight
        Wd[:, 17] = 50 * e
        B.final_norm(m).weight.fill_(1.0)
    ent = B.entropy_neurons(m, n=3, var_quantile=0.1)
    assert ent["idx"][0] == 17


def test_readout_swap_same_model_is_identity():
    from p0.models import readout
    base, post = _pair("llama")
    ids, mask, pos = _inputs()
    cb = B.capture(base, ids, mask, pos)
    cp = B.capture(post, ids, mask, pos)
    pb, bp = B.readout_swap(base, post, cb["resid"][-1], cp["resid"][-1])
    assert torch.allclose(bp, cp["logits"] * 0 + readout(post, cb["resid"][-1][:, None, :])[:, -1, :].float(), atol=1e-5)
    # shared readout in this pair: the base readout of the post residual is the post output
    assert torch.allclose(pb, cp["logits"], atol=1e-4)


def test_analyze_screen_synthetic():
    """A copy that recovers 80% at layer 1, k = 2 and nothing elsewhere passes A6 there and only there; the Shapley
    split of additive I1 = 0.2 and I2 = 0.5 gaps is 0.2, 0.5, residual 0.3."""
    import math
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_budget as AB
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        g = 1.0 + 0.2 * rng.random()
        post = (0.9, math.exp(1.0)); base = (0.9, math.exp(1.0 + g))
        def at(f, noise=0.02):
            return (0.9, math.exp(1.0 + f * g + noise * rng.standard_normal()))
        cells = {}
        for l in range(3):
            for k in (1, 2):
                good = (l == 1 and k == 2)
                cells[f"rank_copy|{l}|{k}"] = at(0.8 if good else 0.0)
                cells[f"rank_cross|{l}|{k}"] = at(0.0)
                cells[f"rank_steer|{l}|{k}"] = at(0.0)
                for r in range(3):
                    cells[f"rank_random{r}|{l}|{k}"] = at(0.0)
                    cells[f"rank_steer_random{r}|{l}|{k}"] = at(0.0)
        for m in (1, 2):
            cells[f"comp_copy|{m}"] = at(0.1); cells[f"comp_cross|{m}"] = at(0.0)
            for r in range(3):
                cells[f"comp_random{r}|{m}"] = at(0.0)
        cells.update(i1=at(0.2, 0), i2=at(0.5, 0), i1_i2=at(0.7, 0), i1_norm=at(0.1, 0), i1_neurons=at(0.1, 0),
                     swap_post_resid_base_readout=at(0.0), swap_base_resid_post_readout=(0.9, math.exp(1.0 + g)))
        for r in range(3):
            cells[f"i1_neurons_random{r}"] = at(0.0, 0)
        rows.append(dict(task=f"t{i % 4}", base=base, post_clean=post, cells=cells))
    out = AB.analyze_screen(rows, 3, 20000, 0.01, 0.02, rng, 200)
    assert out["rank_passing"] == [(1, 2)] and out["minimal"]["min_k"] == 2
    assert out["comp_passing"] == [] and out["minimal"]["min_m"] is None
    assert abs(out["shapley"]["i1"]["est"] - 0.2) < 1e-6 and abs(out["shapley"]["i2"]["est"] - 0.5) < 1e-6
    assert abs(out["shapley"]["residual"]["est"] - 0.3) < 1e-6


def _synthetic_rows(rng, n=60, good=(1, 2)):
    import math
    rows = []
    for i in range(n):
        g = 1.0 + 0.2 * rng.random()
        post = (0.9, math.exp(1.0)); base = (0.9, math.exp(1.0 + g))
        def at(f, noise=0.02):
            return (0.9, math.exp(1.0 + f * g + noise * rng.standard_normal()))
        cells = {}
        for l in range(3):
            for k in (1, 2):
                cells[f"rank_copy|{l}|{k}"] = at(0.8 if (l, k) == good else 0.0)
                cells[f"rank_cross|{l}|{k}"] = at(0.0)
                cells[f"rank_steer|{l}|{k}"] = at(0.0)
                for r in range(3):
                    cells[f"rank_random{r}|{l}|{k}"] = at(0.0)
                    cells[f"rank_steer_random{r}|{l}|{k}"] = at(0.0)
        for m in (1, 2):
            cells[f"comp_copy|{m}"] = at(0.1); cells[f"comp_cross|{m}"] = at(0.0)
            for r in range(3):
                cells[f"comp_random{r}|{m}"] = at(0.0)
        cells.update(i1=at(0.2, 0), i2=at(0.5, 0), i1_i2=at(0.7, 0), i1_norm=at(0.1, 0), i1_neurons=at(0.1, 0),
                     swap_post_resid_base_readout=at(0.0), swap_base_resid_post_readout=(0.9, math.exp(1.0 + g)))
        for r in range(3):
            cells[f"i1_neurons_random{r}"] = at(0.0, 0)
        rows.append(dict(uid=f"u{i}", task=f"t{i % 4}", base=base, post_clean=post, cells=cells))
    return rows


def test_analysis_of_a_screen_does_not_depend_on_other_screens(tmp_path, monkeypatch):
    """Each screen has its own random stream (development log 8.30): adding another screen to the results directory
    leaves every Monte Carlo p-value and bootstrap interval of the first screen unchanged."""
    import json
    import numpy as np
    import yaml
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_budget as AB
    from common import write_jsonl_gz
    cfg = yaml.safe_load((ROOT / "configs" / "phase1_pinned.yaml").read_text())
    cfg["results_dir"] = str(tmp_path / "res")
    cfg["budget"]["n_random"] = 3
    cp = tmp_path / "cfg.yaml"; cp.write_text(yaml.safe_dump(cfg))
    bdir = tmp_path / "res" / "budget"; bdir.mkdir(parents=True)
    write_jsonl_gz(bdir / "zfam__final__base__heldout.jsonl.gz", _synthetic_rows(np.random.default_rng(1)))
    run = lambda: (monkeypatch.setattr(sys, "argv", ["x", "--config", str(cp), "--n_perm", "2000", "--n_boot", "50"]),
                   AB.main(), json.loads((tmp_path / "res" / "analysis_budget" / "summary_budget.json").read_text()))[-1]
    alone = run()["screens"]["zfam__final__base"]
    write_jsonl_gz(bdir / "afam__final__base__heldout.jsonl.gz", _synthetic_rows(np.random.default_rng(2), good=(2, 1)))
    both = run()["screens"]
    assert set(both) == {"afam__final__base", "zfam__final__base"}       # the new screen is analysed first
    assert json.dumps(both["zfam__final__base"], sort_keys=True) == json.dumps(alone, sort_keys=True)
