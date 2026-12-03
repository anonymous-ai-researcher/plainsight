"""The framework schematic must pass the layout audit with no issue and carry the four real cell values."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p0 import figures as F


def test_framework_audit_clean(tmp_path):
    cells = {"base|base": 14.1, "base|chat": 15.5, "post|base": 4.2, "post|chat": 2.6}
    ruler = {"base": {"valid": {"A": 0.0, "B": 0.6, "C": 1.4, "D": 2.6}, "invalid": 2.9},
             "post": {"valid": {"A": 0.0, "B": 1.4, "C": 3.0, "D": 6.9}, "invalid": 6.1}, "W": 6.44}
    issues = F.fig_framework(cells, ruler, tmp_path)
    assert issues == [], issues
    txt = subprocess.run(["pdftotext", str(tmp_path / "fig_framework.pdf"), "-"], capture_output=True, text=True).stdout
    for v in ("14.1", "15.5", "4.2", "2.6", "weight share", "format share", "min-p keeps"):
        assert v in txt, v
