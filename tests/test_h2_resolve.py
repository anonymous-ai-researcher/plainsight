"""Resolved conjugate entity names (data/h2/conjugate_entities.json): coverage, uniqueness, and form filters."""
import json
import re
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from p0.tasks import HELDOUT_KNOWLEDGE_TASKS, KNOWLEDGE_TASKS  # noqa: E402
import resolve_wikidata as R  # noqa: E402

TASKS = {**{t: e for t, (_, e) in KNOWLEDGE_TASKS.items()}, **{t: e for t, (_, e) in HELDOUT_KNOWLEDGE_TASKS.items()}}
DATA = json.loads((ROOT / "data" / "h2" / "conjugate_entities.json").read_text())


def test_file_is_reproducible_from_the_fetch():
    pytest.importorskip("opencc")      # the resolver runs in the offline analysis machine; servers without OpenCC skip this test
    fetch = json.loads(R.SRC.read_text())
    assert R.resolve(fetch)["names"] == DATA["names"]


def test_every_entity_has_forms_and_english_forms_are_kept():
    for L in R.LANGS:
        for t, ents in TASKS.items():
            assert [n for n, _ in ents] == list(DATA["names"][L][t])
            for n, en in ents:
                fs = DATA["names"][L][t][n]
                assert fs and set(en) <= set(fs)


def test_forms_unique_within_task():
    for L in R.LANGS:
        for t, d in DATA["names"][L].items():
            seen = {}
            for n, fs in d.items():
                for f in fs:
                    assert seen.setdefault(f, n) == n, (L, t, f, n, seen[f])


def test_filters():
    for L in R.LANGS:
        for t, d in DATA["names"][L].items():
            en_all = {f for _, fs in TASKS[t] for f in fs}
            for n, fs in d.items():
                for f in fs:
                    if f in en_all:
                        continue
                    assert not re.search(r"[()（）\[\]【】]", f) and re.search(r"[^\W\d_]", f), (L, t, f)
                    if L == "zh":
                        assert not re.search(r"[A-Za-z]", f)


def test_choices_recorded():
    P = DATA["provenance"]
    assert all(P[t][n] == "manual" for t in R.MANUAL for n in P[t])
    assert P["us_states"]["Arizona"][0]["qid"] == "Q816"
    assert [p["qid"] for p in P["continents"]["Australia"]] == ["Q3960", "Q55643"]
    assert all(isinstance(p, list) and all(x["lastrevid"] for x in p) for t in P if t not in R.MANUAL for p in P[t].values())


def test_item_forms_rules():
    pytest.importorskip("opencc")
    e = {"labels": {"es": "septiembre"}, "aliases": {"es": ["Sept", "9", "mes 9", "Maius [mensis]", "noveno mes"]}}
    assert R.item_forms(e, "es", lambda x: x) == ["septiembre", "Septiembre", "noveno mes", "Noveno mes"]
    e = {"labels": {"zh-hant": "德國"}, "aliases": {"zh": ["*", "刚果（金）", "DE"]}}
    assert R.item_forms(e, "zh", R._t2s()) == ["德国"]
