"""analyze_n2.py on synthetic score files: N1 columns reproduce the plain means, N2 never exceeds N1."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import write_jsonl_gz  # noqa: E402


def test_n2_summary(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "phase1_pinned.yaml").read_text())
    fam = "olmo2_1b"
    cfg["families"] = {fam: cfg["families"][fam]}
    cfg["results_dir"] = str(tmp_path / "results")
    cfg["analysis"]["n_boot"] = 200
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    sd = tmp_path / "results" / "scores"
    sd.mkdir(parents=True)
    rng = np.random.default_rng(0)
    truth = {}
    for key, conc in (("base", 1.0), ("final", 4.0)):
        for ctx in ("base", "chat"):
            rows = []
            for tier, ntask in ((1, 6), (2, 5)):
                for t in range(ntask):
                    for i in range(8):
                        p = rng.dirichlet(np.ones(6) / conc)
                        p = np.clip(p, 1e-12, None); p /= p.sum()
                        n1 = float(np.exp(-(p * np.log(p)).sum())); n2 = float(1 / (p ** 2).sum())
                        assert n2 <= n1 + 1e-9
                        rows.append(dict(uid=f"t{tier}_{t}_{i}", task=f"t{tier}_{t}", tier=tier, N1=n1, N2=n2))
            write_jsonl_gz(sd / f"{fam}__{key}__{ctx}.jsonl.gz", rows)
            truth[(key, ctx)] = rows
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "analyze_n2.py"), "--config", str(cp)],
                       capture_output=True, text=True, cwd=ROOT / "scripts")
    assert r.returncode == 0, r.stderr[-2000:]
    out = json.loads((tmp_path / "results" / "analysis" / "summary_n2.json").read_text())
    assert len(out["rows"]) == 4
    for row in out["rows"]:
        f = "N1" if row["order"] == 1 else "N2"
        b = [math.log(x[f]) for x in truth[("base", "base")] if x["tier"] == row["tier"]]
        p = [math.log(x[f]) for x in truth[("final", "chat")] if x["tier"] == row["tier"]]
        assert abs(row["G"]["est"] - (np.mean(b) - np.mean(p))) < 1e-9
        assert row["G"]["lo"] <= row["G"]["est"] <= row["G"]["hi"]
