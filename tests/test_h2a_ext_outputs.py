"""H2a extension outputs: figure without layout issues; table signs follow Delta G = G_L - G_en."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results" / "h2a_extension" / "analysis_cluster" / "summary_cluster.json"


@pytest.mark.skipif(not ART.exists(), reason="no H2a extension artifacts")
def test_h2a_ext_outputs(tmp_path):
    (tmp_path / "tables").mkdir(); (tmp_path / "figures").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_h2a_ext_outputs.py"), "--cluster", str(ART),
                        "--paper", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "figure audit: []" in r.stdout
    C = json.loads(ART.read_text())["h2a"]
    dg = -C["gemma2_9b|base|es|t2"]["ci_task"]["est"]          # gap smaller in Spanish: Delta G negative
    assert dg < 0 and f"{dg:+.2f}".replace("-", "$-$") in (tmp_path / "tables" / "h2a_ext.tex").read_text()
