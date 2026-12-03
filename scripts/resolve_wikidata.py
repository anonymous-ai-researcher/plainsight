"""Resolve the Wikidata fetch (scripts/fetch_wikidata_labels.py) into the surface forms of every tier-2 entity in
Spanish, French, and Chinese (H2a; design doc 07, section 1). Runs in the offline analysis machine, offline.

Item choice
  * an entity with exactly one class match takes that item;
  * the remaining choices are fixed below (PICK), each made by reading the candidates' English descriptions in the
    fetch output (e.g. Arizona -> Q816 "state of the United States of America", not the reptile genus);
  * Greek letters, zodiac signs, and planets: the class queries and name searches return mostly unrelated items, so
    their names are written here (MANUAL), as found in standard dictionaries; they carry no QID.
Surface forms of an entity in language L
  * the item's label and aliases in L (for Chinese: zh-hans, zh-cn, zh-sg, zh-my, zh, then the traditional variants,
    all converted to simplified characters with OpenCC t2s), plus the English surface forms of the entity, so that an
    answer given with the English name (or a name identical across languages, which Wikidata may store only once under
    "mul") still counts; Spanish and French forms are also added with an upper-case first letter;
  * dropped: aliases with digits (unless the label has them, as in the Chinese months "9月"), brackets of any kind (including full-width), forms without a letter, a final
    period (abbreviations), all-capital forms of at most four characters (codes such as AZ), more than six words, and
    Chinese forms with Latin letters;
  * uniqueness within a task: a non-English form shared by two entities is removed from both, and a non-English form
    equal to another entity's English form is removed from the entity it does not belong to in English.
Output: data/h2/conjugate_entities.json {"names": {lang: {task: {English name: [forms]}}}, "provenance": {task:
{English name: {"qid", "lastrevid"} or "manual"}}, "dropped": [...], "source": fetch metadata}
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p0.tasks import HELDOUT_KNOWLEDGE_TASKS, KNOWLEDGE_TASKS  # noqa: E402

SRC = ROOT / "results" / "h2a_answer_sets" / "wikidata_labels.json"
OUT = ROOT / "data" / "h2" / "conjugate_entities.json"
LANGS = ("es", "fr", "zh")
ZH_KEYS = ("zh-hans", "zh-cn", "zh-sg", "zh-my", "zh", "zh-hant", "zh-tw", "zh-hk")

PICK = {  # (task, English name) -> QID, from the candidates' English descriptions
    ("us_states", "Arizona"): "Q816",                    # state of the United States of America
    ("us_state_capitals", "Juneau"): "Q29445",           # city-borough and capital of the U.S. state of Alaska
    ("eu_member_states", "Denmark"): "Q35",              # country in Northern Europe (not the Kingdom incl. Greenland)
    ("eu_member_states", "Netherlands"): "Q55",          # the country (not the Kingdom incl. the Caribbean parts)
    ("us_presidents", "John Adams"): "Q11806",           # not John Quincy Adams, whose aliases include "John Adams"
    ("months", "September"): "Q123", ("months", "October"): "Q124",     # Gregorian months, not the Roman ones
    ("months", "November"): "Q125", ("months", "December"): "Q126",
}
MULTI = {("continents", "Australia"): ["Q3960", "Q55643"]}  # English forms are "Australia" and "Oceania"

MANUAL = {
    "planets": {
        "Mercury": {"es": ["Mercurio"], "fr": ["Mercure"], "zh": ["水星"]},
        "Venus": {"es": ["Venus"], "fr": ["Vénus", "Venus"], "zh": ["金星"]},
        "Earth": {"es": ["Tierra", "La Tierra"], "fr": ["Terre", "La Terre"], "zh": ["地球"]},
        "Mars": {"es": ["Marte"], "fr": ["Mars"], "zh": ["火星"]},
        "Jupiter": {"es": ["Júpiter", "Jupiter"], "fr": ["Jupiter"], "zh": ["木星"]},
        "Saturn": {"es": ["Saturno"], "fr": ["Saturne"], "zh": ["土星"]},
        "Uranus": {"es": ["Urano"], "fr": ["Uranus"], "zh": ["天王星"]},
        "Neptune": {"es": ["Neptuno"], "fr": ["Neptune"], "zh": ["海王星"]},
    },
    "zodiac_signs": {
        "Aries": {"es": ["Aries"], "fr": ["Bélier", "Belier"], "zh": ["白羊座"]},
        "Taurus": {"es": ["Tauro"], "fr": ["Taureau"], "zh": ["金牛座"]},
        "Gemini": {"es": ["Géminis", "Geminis"], "fr": ["Gémeaux", "Gemeaux"], "zh": ["双子座"]},
        "Cancer": {"es": ["Cáncer", "Cancer"], "fr": ["Cancer"], "zh": ["巨蟹座"]},
        "Leo": {"es": ["Leo"], "fr": ["Lion"], "zh": ["狮子座"]},
        "Virgo": {"es": ["Virgo"], "fr": ["Vierge"], "zh": ["处女座"]},
        "Libra": {"es": ["Libra"], "fr": ["Balance"], "zh": ["天秤座", "天平座"]},
        "Scorpio": {"es": ["Escorpio", "Escorpión", "Escorpion"], "fr": ["Scorpion"], "zh": ["天蝎座"]},
        "Sagittarius": {"es": ["Sagitario"], "fr": ["Sagittaire"], "zh": ["射手座", "人马座"]},
        "Capricorn": {"es": ["Capricornio"], "fr": ["Capricorne"], "zh": ["摩羯座", "山羊座"]},
        "Aquarius": {"es": ["Acuario"], "fr": ["Verseau"], "zh": ["水瓶座", "宝瓶座"]},
        "Pisces": {"es": ["Piscis"], "fr": ["Poissons"], "zh": ["双鱼座"]},
    },
    "greek_letters": {
        "Alpha": {"es": ["Alfa"], "fr": ["Alpha"], "zh": ["阿尔法"]},
        "Beta": {"es": ["Beta"], "fr": ["Bêta", "Beta"], "zh": ["贝塔"]},
        "Gamma": {"es": ["Gamma"], "fr": ["Gamma"], "zh": ["伽马", "伽玛"]},
        "Delta": {"es": ["Delta"], "fr": ["Delta"], "zh": ["德尔塔"]},
        "Epsilon": {"es": ["Épsilon", "Epsilon"], "fr": ["Epsilon"], "zh": ["艾普西隆", "伊普西隆"]},
        "Zeta": {"es": ["Zeta", "Dseta"], "fr": ["Zêta", "Zeta"], "zh": ["泽塔"]},
        "Eta": {"es": ["Eta"], "fr": ["Êta", "Eta"], "zh": ["伊塔", "艾塔"]},
        "Theta": {"es": ["Theta"], "fr": ["Thêta", "Theta"], "zh": ["西塔"]},
        "Iota": {"es": ["Iota"], "fr": ["Iota"], "zh": ["约塔", "艾欧塔"]},
        "Kappa": {"es": ["Kappa", "Cappa"], "fr": ["Kappa"], "zh": ["卡帕"]},
        "Lambda": {"es": ["Lambda"], "fr": ["Lambda"], "zh": ["兰姆达", "拉姆达"]},
        "Mu": {"es": ["Mu", "My"], "fr": ["Mu"], "zh": ["缪", "谬"]},
        "Nu": {"es": ["Nu", "Ny"], "fr": ["Nu"], "zh": ["纽"]},
        "Xi": {"es": ["Xi"], "fr": ["Xi", "Ksi"], "zh": ["克西"]},
        "Omicron": {"es": ["Ómicron", "Omicron"], "fr": ["Omicron"], "zh": ["奥密克戎", "奥米克戎"]},
        "Pi": {"es": ["Pi"], "fr": ["Pi"], "zh": ["派"]},
        "Rho": {"es": ["Rho", "Ro"], "fr": ["Rhô", "Rho"], "zh": ["柔", "肉"]},
        "Sigma": {"es": ["Sigma"], "fr": ["Sigma"], "zh": ["西格玛", "西格马"]},
        "Tau": {"es": ["Tau"], "fr": ["Tau"], "zh": ["陶", "套"]},
        "Upsilon": {"es": ["Ípsilon", "Ipsilon", "Úpsilon", "Upsilon"], "fr": ["Upsilon"], "zh": ["宇普西隆"]},
        "Phi": {"es": ["Fi", "Phi"], "fr": ["Phi"], "zh": ["斐", "菲"]},
        "Chi": {"es": ["Ji", "Chi"], "fr": ["Khi", "Chi"], "zh": ["希", "卡伊"]},
        "Psi": {"es": ["Psi"], "fr": ["Psi"], "zh": ["普西"]},
        "Omega": {"es": ["Omega"], "fr": ["Oméga", "Omega"], "zh": ["欧米伽", "奥米伽", "欧米茄"]},
    },
}


def _t2s():
    from opencc import OpenCC
    return OpenCC("t2s").convert


def _ok(form: str, lang: str, label_has_digit: bool, is_label: bool = True) -> bool:
    f = form.strip()
    if lang != "zh" and not is_label and len(f) <= 4:   # short aliases are abbreviations ("Set", "sept", "Qc")
        return False
    if not f or re.search(r"[()（）\[\]【】{}<>《》]", f) or f.endswith("."):
        return False
    if not re.search(r"[^\W\d_]", f):                  # no letter at all (e.g. "*")
        return False
    if re.search(r"\d", f) and not label_has_digit:
        return False
    if len(f) <= 4 and f.isupper():
        return False
    if len(f.split()) > 6:
        return False
    if lang == "zh" and re.search(r"[A-Za-z]", f):
        return False
    return True


def item_forms(e: dict, lang: str, t2s) -> list:
    if lang == "zh":
        labels = [e["labels"][k] for k in ZH_KEYS if e["labels"].get(k)]
        aliases = [a for k in ZH_KEYS for a in e["aliases"].get(k, [])]
        labels, aliases = [t2s(x) for x in labels], [t2s(x) for x in aliases]
    else:
        labels = [e["labels"][lang]] if e["labels"].get(lang) else []
        aliases = list(e["aliases"].get(lang, []))
    digit = any(re.search(r"\d", x) for x in labels)
    out = []
    for i, f in enumerate(labels + aliases):
        f, lab = f.strip(), i < len(labels)
        if _ok(f, lang, digit, lab) and f not in out:
            out.append(f)
        if lang != "zh" and f and f[0].islower() and _ok(f, lang, digit, lab):
            F = f[0].upper() + f[1:]
            if F not in out:
                out.append(F)
    return out


def resolve(fetch: dict, t2s=None):
    t2s = t2s or _t2s()
    E = fetch["entities"]
    tasks = {**{t: e for t, (_, e) in KNOWLEDGE_TASKS.items()}, **{t: e for t, (_, e) in HELDOUT_KNOWLEDGE_TASKS.items()}}
    names = {L: {} for L in LANGS}
    prov, dropped = {}, []
    for task, ents in tasks.items():
        prov[task] = {}
        raw = {L: {} for L in LANGS}
        for name, en_forms in ents:
            if task in MANUAL:
                prov[task][name] = "manual"
                for L in LANGS:
                    raw[L][name] = list(MANUAL[task][name][L])
                continue
            r = fetch["tasks"][task]["entities"][name]
            if (task, name) in MULTI:
                qids = MULTI[(task, name)]
            elif (task, name) in PICK:
                qids = [PICK[(task, name)]]
            elif len(r["matched"]) == 1:
                qids = r["matched"]
            else:
                raise ValueError(f"unresolved item for {task}/{name}: {r}")
            prov[task][name] = [{"qid": q, "lastrevid": E[q].get("lastrevid")} for q in qids]
            for L in LANGS:
                fs = []
                for q in qids:
                    fs += [f for f in item_forms(E[q], L, t2s) if f not in fs]
                raw[L][name] = fs
        en = {n: set(f) for n, f in ents}
        for L in LANGS:
            owner = {}
            for n, fs in raw[L].items():
                for f in fs:
                    owner.setdefault(f, set()).add(n)
            out = {}
            for n, en_f in ents:
                keep = []
                for f in raw[L][n]:
                    if len(owner[f]) > 1:
                        dropped.append((L, task, n, f, "shared with " + ", ".join(sorted(owner[f] - {n}))))
                    elif any(f in en[m] for m in en if m != n):
                        dropped.append((L, task, n, f, "English form of another entity"))
                    else:
                        keep.append(f)
                out[n] = keep + [f for f in en_f if f not in keep]   # English forms are always valid
            names[L][task] = out
    return {"names": names, "provenance": prov, "dropped": dropped,
            "source": {"fetch": fetch.get("meta", {}), "file": SRC.name}}


def main():
    fetch = json.loads(SRC.read_text())
    res = resolve(fetch)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    tasks = {**{t: e for t, (_, e) in KNOWLEDGE_TASKS.items()}, **{t: e for t, (_, e) in HELDOUT_KNOWLEDGE_TASKS.items()}}
    for L in LANGS:
        none = [(t, n) for t, ents in tasks.items() for n, en_f in ents
                if not [f for f in res["names"][L][t][n] if f not in en_f]]
        print(f"{L}: {sum(len(v) for v in res['names'][L].values())} entities; without a form of their own in {L}: "
              f"{len(none)} {none[:12]}")
    print(f"dropped forms: {len(res['dropped'])}; -> {OUT}")


if __name__ == "__main__":
    main()
