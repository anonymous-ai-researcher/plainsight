"""make_tier1_outputs.py on the archived A10 and A12 summaries: tables and macros are written and consistent."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results"


def test_tier1_outputs(tmp_path):
    (tmp_path / "tables").mkdir()
    r = subprocess.run([sys.executable, "make_tier1_outputs.py",
                        "--rank", str(A / "a10_rank/results_rank/analysis_rank/summary_rank.json"),
                        "--margin", str(A / "a12_margin/analysis_margin/summary_margin.json"),
                        "--config", str(ROOT / "configs/margin.yaml"), "--paper", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT / "scripts")
    assert r.returncode == 0, r.stderr[-2000:]
    mac = dict(re.findall(r"\\newcommand\{\\TierOne(\w+)\}\{(.*)\}", (tmp_path / "tables/tier1_macros.tex").read_text()))
    assert mac["MarginGrows"] == "eight" and mac["Lines"] == "seven"
    assert float(mac["MarPOTwoSeven"]) > float(mac["MarBOTwoSeven"])
    rank = (tmp_path / "tables/tier1_rank.tex").read_text()
    assert rank.count("\\\\") >= 11 and "tab:a10-tier1" in rank
    marg = (tmp_path / "tables/tier1_margin.tex").read_text()
    assert marg.count("\\textbf{") == 14 and "tab:a12-tier1" in marg     # one largest share per pipeline and format
