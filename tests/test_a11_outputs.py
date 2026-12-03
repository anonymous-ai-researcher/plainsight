"""A11 outputs: the paper figure renders without layout issues and the paired gains agree with the A11 summary."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results" / "a11_generation_chat"


@pytest.mark.skipif(not (ART / "analysis_gen" / "summary_gen__chat.json").exists(), reason="no A11c artifacts")
def test_a11_outputs(tmp_path):
    (tmp_path / "tables").mkdir(); (tmp_path / "figures").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_a11_outputs.py"), "--summary_dir",
                        str(ART / "analysis_gen"), "--raw_dir", str(ART / "gen"), "--paper", str(tmp_path),
                        "--figs", str(tmp_path / "f"), "--n_boot", "500"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "[chat] figure audit: []" in r.stdout
    S = json.loads((ART / "analysis_gen" / "summary_gen__chat.json").read_text())
    G = json.loads((tmp_path / "f" / "gains_chat.json").read_text())
    for f, E in S["families"].items():
        # the paired steer gain over post equals the summary's steer_vs_post test (same task means)
        assert abs(G[f]["steer"]["gain"]["ci_task"]["est"] - E["tests"]["steer_vs_post"]["ci_task"]["est"]) < 1e-9
        dv = E["tests"]["validity_minp_vs_post"]["ci_task"]["est"] * 100
        assert abs(G[f]["minp"]["dvalid"]["ci_task"]["est"] - dv) < 1e-9
    assert (tmp_path / "figures" / "a11_chat.pdf").exists() and (tmp_path / "tables" / "a11__chat.tex").exists()
