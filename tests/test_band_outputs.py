"""The band analysis must reproduce from the archived A10 rows and keep its definitions."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_band(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts/make_band_outputs.py"), "--rank",
                        str(ROOT / "results/a10_rank/results_rank"), "--ops",
                        "olmo2_7b:2.5:0.1,qwen25_7b:4:0.2", "--paper", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    B = json.loads((tmp_path / "tables/band.json").read_text())
    assert abs(B["qwen25_7b"]["W"] - 6.4378) < 1e-3 and abs(B["olmo2_7b"]["W"] - 5.7565) < 1e-3
    for f in B:
        assert 0 <= B[f]["kept"]["lo"] <= B[f]["kept"]["est"] <= B[f]["kept"]["hi"] <= 1
        assert B[f]["n_tasks"] == 28
    assert B["qwen25_7b"]["inv_in"]["est"] < B["olmo2_7b"]["inv_in"]["est"]
