"""A12 (exploratory): steering rank statistics on a tiny model, the analysis on planted rows, the stage queue."""
import gzip
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

from p0 import budget as B  # noqa: E402
from p0.scoring import _forward_last_k, _pad_left  # noqa: E402
from run_margin import margin_cells  # noqa: E402
from run_margin_all import stage_keys  # noqa: E402
from run_pareto import edits_add  # noqa: E402
from run_rank import rank_stats  # noqa: E402
from test_budget import _tiny  # noqa: E402


def test_cells_match_direct_computation():
    m = _tiny("olmo2", seed=3)
    g = torch.Generator().manual_seed(0)
    prompts = [torch.randint(3, 300, (n,), generator=g).tolist() for n in (7, 5, 9, 6)]
    fts = [[10, 11, 12, 13], [20, 21, 22], [30, 31, 32, 33, 34], [40, 41]]
    v = torch.randn(64, generator=g)
    cells = margin_cells(m, prompts, fts, 0, 2, v, [0.5, 1.0], 2, "cpu", 10_000, 3, torch.Generator().manual_seed(1))
    assert set(cells[0]) == {"post", "steer_a0.5", "steer_a1", "rand0_a0.5", "rand1_a0.5", "rand0_a1", "rand1_a1"}
    for i, p in enumerate(prompts):
        ids, mask, pos = _pad_left([p], 0, "cpu")
        lp = torch.log_softmax(_forward_last_k(m, ids, mask, pos, 1)[0, -1].float(), -1)
        ref = rank_stats(lp, fts[i])
        assert max(abs(a - b) for a, b in zip(ref["valid_lp"], cells[i]["post"]["valid_lp"])) < 1e-4
        assert ref["valid_rank"] == cells[i]["post"]["valid_rank"] and ref["inv"][0] == cells[i]["post"]["inv"][0]
        c = B.capture(m, ids, mask, pos, want_heads=False)
        z = B.run_edited(m, ids, mask, pos, edits_add(2, torch.eye(64), c["resid"][2].float(), 1.0 * v))
        st = rank_stats(torch.log_softmax(z[0].float(), -1), fts[i])
        assert max(abs(a - b) for a, b in zip(st["valid_lp"], cells[i]["steer_a1"]["valid_lp"])) < 1e-4
        # the edit does something, and random directions differ from the steering vector
        assert max(abs(a - b) for a, b in zip(ref["valid_lp"], st["valid_lp"])) > 1e-4
        assert cells[i]["rand0_a1"]["valid_lp"] != cells[i]["steer_a1"]["valid_lp"]


def _row(lp, inv):
    """A rank row from valid log-probabilities and the log-probability of the top invalid token."""
    order = sorted(range(len(lp)), key=lambda i: -lp[i])
    rank = [0] * len(lp)
    n_above = 0
    for pos, i in enumerate(order):
        rank[i] = pos + (1 if inv > lp[i] else 0)
    return {"valid_lp": lp, "valid_rank": rank, "top": [0, max(max(lp), inv), max(lp) >= inv], "inv": [999, inv, 0],
            "n_inv_above_k": [0] * len(lp)}


def _w(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_analysis_recovers_a_planted_margin_reduction(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "margin.yaml").read_text())
    cfg["results_dir"] = str(tmp_path / "results_margin")
    cfg["margin"].update(rank_results_dir="results_rank", steer_families=["olmo2_7b"], stage_families=["olmo2_7b"],
                         alphas=[1.25], n_random=2)
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    g = torch.Generator().manual_seed(0)
    base, post, sft, dpo, steer = [], [], [], [], []
    for t in range(8):
        for j in range(5):
            meta = dict(uid=f"k/t{t}/{j}", task=f"t{t}", tier=2, template_id=str(j), set="confirm", context="base")
            b = sorted((-1.2 - 0.6 * torch.rand(4, generator=g)).tolist(), reverse=True)
            b = [b[0] + 0.3] + b[1:]
            z = math.log(sum(math.exp(x) for x in b) / 0.8)
            b = [x - z for x in b]                                       # valid mass 0.8
            gap = [b[0] - x for x in b]
            mk = lambda k, inv: [(-0.05 if i == 0 else -0.05 - k * gap[i] - 0.3 * (k > 1)) for i in range(4)]
            base.append(dict(meta, model="base", ft_ids=[1, 2, 3, 4], **_row(b, -6.0)))
            post.append(dict(meta, model="post", ft_ids=[1, 2, 3, 4], **_row(mk(3.0, 0), -9.0)))
            sft.append(dict(meta, model="sft", ft_ids=[1, 2, 3, 4], **_row(mk(1.2, 0), -7.0)))
            dpo.append(dict(meta, model="dpo", ft_ids=[1, 2, 3, 4], **_row(mk(2.5, 0), -8.5)))
            cells = {"post": _row(mk(3.0, 0), -9.0), "steer_a1.25": _row(mk(1.5, 0), -8.0),
                     "rand0_a1.25": _row(mk(3.0, 0), -9.0), "rand1_a1.25": _row(mk(3.0, 0), -9.0)}
            steer.append(dict(meta, ft_ids=[1, 2, 3, 4], cells=cells))
    _w(tmp_path / "results_rank" / "rank" / "olmo2_7b__base.jsonl.gz", base)
    _w(tmp_path / "results_rank" / "rank" / "olmo2_7b__post.jsonl.gz", post)
    _w(tmp_path / "results_margin" / "rank" / "olmo2_7b__sft.jsonl.gz", sft)
    _w(tmp_path / "results_margin" / "rank" / "olmo2_7b__dpo.jsonl.gz", dpo)
    _w(tmp_path / "results_margin" / "margin" / "olmo2_7b__steer.jsonl.gz", steer)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_margin.py"), "--config", str(tmp_path / "c.yaml"),
                        "--n_boot", "300"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    S = json.loads((tmp_path / "results_margin" / "analysis_margin" / "summary_margin.json").read_text())
    E = S["steer"]["olmo2_7b"]["base|confirm"]
    assert S["steer"]["olmo2_7b"]["_max_abs_diff_post_vs_a10"] == 0
    assert E["post"]["margin"]["est"] > E["steer_a1.25"]["margin"]["est"] > E["base"]["margin"]["est"]
    red = E["steer_a1.25"]["margin_reduction"]
    assert red["ci_task"]["lo"] > 0 and red["t_task"] < 1e-3
    assert abs(E["rand_a1.25"]["margin_reduction"]["ci_task"]["est"]) < 1e-9
    assert E["steer_a1.25"]["tau_post"]["est"] > 0.99            # the planted edit keeps the order
    St = S["stage"]["olmo2_7b"]["base|confirm"]
    m = [St[k]["margin"]["est"] for k in ("base", "sft", "dpo", "final")]
    assert m[0] < m[1] < m[2] < m[3]
    assert St["dpo"]["margin_increase"]["ci_task"]["lo"] > 0


def test_stage_keys_are_the_intermediate_checkpoints():
    cfg = yaml.safe_load((ROOT / "configs" / "margin.yaml").read_text())
    assert stage_keys(cfg, "olmo2_7b") == ["sft", "dpo"]
    k = stage_keys(cfg, "olmo3_7b")
    assert "instruct_final" not in k and {"instruct_sft", "instruct_dpo", "think_sft", "think_final",
                                           "rlzero_general", "rlzero_math"} <= set(k) and len(k) == 10
    assert stage_keys(cfg, "qwen25_7b") == []
