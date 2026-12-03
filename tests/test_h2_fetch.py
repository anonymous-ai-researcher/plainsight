"""Offline tests of scripts/fetch_wikidata_labels.py with a fake HTTP layer (the offline analysis machine cannot reach Wikidata)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_wikidata_labels as F  # noqa: E402


def _fake():
    calls = []

    def get(url, params, accept="application/json"):
        calls.append(params.get("action") or "sparql")
        if url == F.SPARQL:
            # two members: Q1 ("Ohio", alias "Buckeye State") and Q2 ("Georgia")
            rows = [("Q1", "Ohio"), ("Q1", "Buckeye State"), ("Q2", "Georgia")]
            return {"results": {"bindings": [{"item": {"value": f"http://www.wikidata.org/entity/{q}"},
                                              "name": {"value": n}} for q, n in rows]}}
        if params["action"] == "wbsearchentities":
            return {"search": [{"id": "Q9"}, {"id": "Q10"}]}
        if params["action"] == "wbgetentities":
            ids = params["ids"].split("|")
            return {"entities": {q: ({"missing": ""} if q == "Q10" else
                                     {"lastrevid": 7, "labels": {"es": {"value": f"es-{q}"}, "zh-hans": {"value": f"zh-{q}"}},
                                      "aliases": {"fr": [{"value": f"fr-{q}"}]}, "descriptions": {}}) for q in ids}}
        raise AssertionError(params)
    return get, calls


def test_class_members_and_matching_are_case_insensitive():
    get, _ = _fake()
    m = F.class_members("?item wdt:P31 wd:Q35657 .", get)
    assert m == {"Q1": {"ohio", "buckeye state"}, "Q2": {"georgia"}}


def test_collect_matches_by_class_then_falls_back_to_search(monkeypatch):
    get, calls = _fake()
    monkeypatch.setattr(F, "all_tasks", lambda: {"us_states": [("Ohio", ["ohio"]), ("Texas", ["Texas"])],
                                                 "planets": [("Mars", ["Mars"])]})
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    d = F.collect(get, sleep=0)
    us = d["tasks"]["us_states"]["entities"]
    assert us["Ohio"] == {"matched": ["Q1"], "candidates": []}            # class match, no search
    assert us["Texas"] == {"matched": [], "candidates": ["Q9", "Q10"]}    # no class match: search
    assert d["tasks"]["planets"]["class_pattern"] is None and d["tasks"]["planets"]["n_class_members"] == 0
    assert d["entities"]["Q1"]["labels"]["es"] == "es-Q1" and d["entities"]["Q1"]["lastrevid"] == 7
    assert d["entities"]["Q1"]["aliases"]["fr"] == ["fr-Q1"]
    assert d["entities"]["Q10"] == {"missing": True}
    assert calls.count("sparql") == 1                                     # planets has no class query


def test_every_task_has_a_class_entry():
    assert set(F.all_tasks()) == set(F.CLASS)
    assert all(F.CLASS[t] is None for t in F.HINT)
