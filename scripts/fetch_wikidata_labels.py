"""Fetch the Spanish, French, and Chinese names of every tier-2 entity from Wikidata (H2a, conjugate prompts; design
doc 07, section 1). Runs on a server with internet access; the offline analysis machine cannot reach Wikidata.

For each knowledge task (the six phase-0 tasks and the eight held-out tasks):
  1. a SPARQL query over the task's class (e.g. instances of "U.S. state") returns candidate items with their English
     labels and aliases; an entity is matched to every item whose English label or alias equals one of its English
     surface forms (case-insensitive);
  2. entities without a match (or tasks without a class pattern) are searched by name (wbsearchentities), and up to
     seven candidates are kept, so that the choice can be made and checked in the offline analysis machine;
  3. all matched and candidate items are fetched with wbgetentities: labels, aliases, and descriptions in English,
     Spanish, French, and the Chinese variants, and each item's last revision id.
Nothing is resolved here; the output records what Wikidata returned. The offline analysis machine resolves the items, applies the
surface-form checks, and writes the translation table with every QID and revision id.

Usage: python scripts/fetch_wikidata_labels.py --out results_h2/wikidata_labels.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p0.tasks import HELDOUT_KNOWLEDGE_TASKS, KNOWLEDGE_TASKS  # noqa: E402

SPARQL = "https://query.wikidata.org/sparql"
API = "https://www.wikidata.org/w/api.php"
UA = "ACL2027-diversity-collapse-research/1.0 (academic research; contact via the project repository)"
LANGS = ["en", "es", "fr", "zh", "zh-hans", "zh-cn", "zh-sg", "zh-my", "zh-hant", "zh-tw", "zh-hk"]

# Class patterns (the variable is ?item). None: search by name only.
CLASS = {
    "us_states": "?item wdt:P31 wd:Q35657 .",
    "chemical_elements": "?item wdt:P31 wd:Q11344 .",
    "african_countries": "{ ?item wdt:P31 wd:Q6256 } UNION { ?item wdt:P31 wd:Q3624078 } ?item wdt:P30 wd:Q15 .",
    "us_presidents": "?item wdt:P39 wd:Q11696 .",
    "planets": None,
    "canadian_provinces": "?item wdt:P31 wd:Q11828004 .",
    "us_state_capitals": "?item wdt:P1376 ?s . ?s wdt:P31 wd:Q35657 .",
    "eu_member_states": "?item wdt:P463 wd:Q458 . ?item wdt:P31 wd:Q3624078 .",
    "greek_letters": None,
    "zodiac_signs": None,
    "months": "?item wdt:P31 wd:Q47018901 .",
    "south_american_countries": "{ ?item wdt:P31 wd:Q6256 } UNION { ?item wdt:P31 wd:Q3624078 } ?item wdt:P30 wd:Q18 .",
    "continents": "?item wdt:P31 wd:Q5107 .",
    "australian_states": "?item wdt:P31 wd:Q5852411 .",
}
# Search hints appended to the name for tasks searched by name (disambiguation only; all candidates are kept).
HINT = {"planets": "planet", "greek_letters": "Greek letter", "zodiac_signs": "astrological sign"}


def http_get(url: str, params: dict, accept: str = "application/json", tries: int = 6) -> dict:
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            req = urllib.request.Request(q, headers={"User-Agent": UA, "Accept": accept})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or i == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After") or 0) or 5 * 2 ** i
        except (urllib.error.URLError, TimeoutError):
            if i == tries - 1:
                raise
            wait = 5 * 2 ** i
        time.sleep(min(wait, 120))
    raise RuntimeError("unreachable")


def class_members(pattern: str, get=http_get) -> dict:
    """item QID -> set of lower-cased English labels and aliases."""
    q = ("SELECT ?item ?name WHERE { " + pattern +
         " { ?item rdfs:label ?name } UNION { ?item skos:altLabel ?name } FILTER(LANG(?name) = \"en\") }")
    res = get(SPARQL, {"query": q, "format": "json"}, accept="application/sparql-results+json")
    out: dict = {}
    for b in res["results"]["bindings"]:
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        out.setdefault(qid, set()).add(b["name"]["value"].lower())
    return out


def search(name: str, get=http_get, limit: int = 7) -> list:
    res = get(API, {"action": "wbsearchentities", "search": name, "language": "en", "uselang": "en",
                    "type": "item", "limit": limit, "format": "json"})
    return [h["id"] for h in res.get("search", [])]


def get_entities(qids, get=http_get) -> dict:
    out = {}
    qids = sorted(set(qids))
    for i in range(0, len(qids), 50):
        res = get(API, {"action": "wbgetentities", "ids": "|".join(qids[i:i + 50]), "format": "json",
                        "props": "labels|aliases|descriptions|info", "languages": "|".join(LANGS)})
        for q, e in res["entities"].items():
            if "missing" in e:
                out[q] = {"missing": True}
                continue
            out[q] = {"lastrevid": e.get("lastrevid"),
                      "labels": {k: v["value"] for k, v in e.get("labels", {}).items()},
                      "aliases": {k: [a["value"] for a in v] for k, v in e.get("aliases", {}).items()},
                      "descriptions": {k: v["value"] for k, v in e.get("descriptions", {}).items()}}
        time.sleep(0.5)
    return out


def all_tasks():
    T = {t: [(n, list(s)) for n, s in ents] for t, (_, ents) in KNOWLEDGE_TASKS.items()}
    T.update({t: [(n, list(s)) for n, s in ents] for t, (_, ents) in HELDOUT_KNOWLEDGE_TASKS.items()})
    return T


def collect(get=http_get, sleep: float = 1.0) -> dict:
    tasks, qids = {}, set()
    for task, ents in all_tasks().items():
        pat = CLASS[task]
        members = class_members(pat, get) if pat else {}
        rec = {}
        for name, forms in ents:
            keys = {f.lower() for f in forms}
            matched = sorted(q for q, names in members.items() if names & keys)
            cand = [] if matched else search(name + (" " + HINT[task] if task in HINT else ""), get)
            if not matched and not cand and task in HINT:
                cand = search(name, get)
            rec[name] = {"matched": matched, "candidates": cand}
            qids.update(matched); qids.update(cand)
        tasks[task] = {"class_pattern": pat, "n_class_members": len(members), "entities": rec}
        print(f"{task}: {len(ents)} entities, {sum(bool(r['matched']) for r in rec.values())} matched by class, "
              f"{sum(not r['matched'] for r in rec.values())} by search", flush=True)
        time.sleep(sleep)
    return {"tasks": tasks, "entities": get_entities(qids, get)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results_h2" / "wikidata_labels.json"))
    a = ap.parse_args()
    t0 = datetime.now(timezone.utc).isoformat()
    data = collect()
    data["meta"] = {"fetched_utc_start": t0, "fetched_utc_end": datetime.now(timezone.utc).isoformat(),
                    "sparql": SPARQL, "api": API, "languages": LANGS, "user_agent": UA}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    n_miss = sum(1 for t in data["tasks"].values() for r in t["entities"].values() if not r["matched"] and not r["candidates"])
    print(f"[done] {len(data['entities'])} items; entities with neither a class match nor a search hit: {n_miss}; -> {out}")


if __name__ == "__main__":
    main()
