"""Figure 4 must render without layout issues from the archived A7, A9, A10 and A12 results."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "results"


def test_what_fig(tmp_path):
    (tmp_path / "figures").mkdir()
    a7 = tmp_path / "a7"; a7.mkdir()          # make_what_fig.py reads summary_a7.json and raw/ side by side
    (a7 / "summary_a7.json").write_bytes((A / "a7_confirmation/results_a7/analysis_a7/summary_a7.json").read_bytes())
    (a7 / "raw").symlink_to(A / "a7_confirmation/results_a7/a7")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_what_fig.py"), "--a7", str(a7),
                        "--a9", str(A / "a9_scale/results_scale"),
                        "--rank", str(A / "a10_rank/results_rank/analysis_rank/summary_rank.json"),
                        "--margin", str(A / "a12_margin/analysis_margin/summary_margin.json"),
                        "--config", str(ROOT / "configs/margin.yaml"), "--paper", str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    assert "audit: []" in r.stdout and (tmp_path / "figures/what.pdf").exists()
