"""make_n2_outputs.py on the archived N2 summary."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_n2_outputs(tmp_path):
    (tmp_path / "tables").mkdir()
    r = subprocess.run([sys.executable, "make_n2_outputs.py", "--summary",
                        str(ROOT / "results/n2_measure/summary_n2.json"), "--paper", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT / "scripts")
    assert r.returncode == 0, r.stderr[-2000:]
    mac = dict(re.findall(r"\\newcommand\{\\NTwo(\w+)\}\{(.*)\}", (tmp_path / "tables/n2_macros.tex").read_text()))
    assert mac["PosTOne"] == "8" and int(mac["SignSame"]) <= int(mac["DefinedBoth"])
    tab = (tmp_path / "tables/n2_main.tex").read_text()
    assert tab.count("sampling") == 8 and tab.count("knowledge") == 8 and "tab:n2" in tab
