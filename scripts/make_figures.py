"""Render all paper figures from an analysis summary and run the layout audit.

  python scripts/make_figures.py                 # from results/analysis/summary.json -> results/analysis/
  python scripts/make_figures.py --mock          # synthetic layout preview -> results_mock/ (never for the paper)
"""
from __future__ import annotations

import argparse
import json

from common import ROOT, load_config, results_dir
from p0.figures import render_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    if a.mock:
        src = ROOT / "results_mock" / "mock_summary.json"
        out = ROOT / "results_mock" / "figures"
    else:
        rd = results_dir(load_config(a.config))
        src = a.summary or rd / "analysis" / "summary.json"
        out = a.out or rd / "analysis"
    summary = json.loads(open(src).read())
    rep = render_all(summary, out)
    if a.mock:
        for f in out.glob("fig_*"):
            f.rename(f.with_name("mock_" + f.name))
    raise SystemExit(1 if any(rep.values()) else 0)


if __name__ == "__main__":
    main()
