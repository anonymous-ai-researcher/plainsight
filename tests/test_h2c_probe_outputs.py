"""H2c probe outputs (amendments H2c.1, H2c.2): the figure renders without layout issues and the table is written."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "results" / "h2c_rerun" / "results_phase1"


@pytest.mark.skipif(not (ART / "analysis_h2" / "summary_h2bc.json").exists(), reason="no H2c rerun artifacts")
def test_h2c_probe_outputs(tmp_path):
    (tmp_path / "tables").mkdir(); (tmp_path / "figures").mkdir()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_h2bc_outputs.py"), "--summary",
                        str(ART / "analysis_h2" / "summary_h2bc.json"), "--paper", str(tmp_path), "--raw_dir",
                        str(ART / "h2")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "figure audit: []" in r.stdout
    t = (tmp_path / "tables" / "h2c_probe.tex").read_text()
    assert t.count(r"\checkmark") == 1          # only Tülu 3 in the chat format meets the registered criterion
    m = (tmp_path / "tables" / "h2bc_macros.tex").read_text()
    names = [l.split("}")[0] for l in m.splitlines() if l.startswith("\\newcommand")]
    assert len(names) == len(set(names))        # no macro defined twice
