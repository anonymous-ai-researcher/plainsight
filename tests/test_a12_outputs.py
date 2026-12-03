"""A12 outputs: macros and tables must agree with summary_margin.json, and the figure must pass the audit."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUM = ROOT / "results/a12_margin/analysis_margin/summary_margin.json"


def test_a12_outputs(tmp_path):
    (tmp_path / "tables").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_a12_outputs.py"), "--summary", str(SUM), "--config",
                        str(ROOT / "configs/margin.yaml"), "--paper", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    S = json.loads(SUM.read_text())
    mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (tmp_path / "tables/a12_macros.tex").read_text()))
    c = S["steer"]["olmo2_7b"]["base|confirm"]
    red = c["steer_a1.25"]["margin_reduction"]["ci_task"]["est"]
    assert mac["ATwelveRedOTwoSeven"] == f"{red:.2f}"
    frac = 100 * red / (c["post"]["margin"]["est"] - c["base"]["margin"]["est"])
    assert mac["ATwelveFracOTwoSeven"] == f"{frac:.0f}"
    assert abs(red - (c["post"]["margin"]["est"] - c["steer_a1.25"]["margin"]["est"])) < 1e-6
    for f in ("olmo2_7b", "tulu3_8b", "qwen25_7b"):   # steering narrows, random directions do not
        k = {"olmo2_7b": "1.25", "tulu3_8b": "1", "qwen25_7b": "1.25"}[f]
        assert S["steer"][f]["base|confirm"][f"steer_a{k}"]["margin_reduction"]["ci_task"]["lo"] > 0
        assert S["steer"][f]["base|confirm"][f"rand_a{k}"]["margin_reduction"]["ci_task"]["est"] < 0
    st = S["stage"]["olmo2_32b"]["chat|confirm"]
    share = 100 * (st["sft"]["margin"]["est"] - st["base"]["margin"]["est"]) / (st["final"]["margin"]["est"] - st["base"]["margin"]["est"])
    assert mac["ATwelveShareSFTChatOTwoThirtyTwo"] == f"{share:.0f}"
    assert mac["ATwelveChatSFTLargest"] == "seven" and mac["ATwelveCompDPOLargest"] == "four"
    assert len(set(mac)) == len(re.findall(r"\\newcommand", (tmp_path / "tables/a12_macros.tex").read_text()))
    assert (tmp_path / "figures/a12.pdf").exists()
