"""Conjugate prompts (H2a): alignment with the English instances, agreement, and rendering per language."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from common import load_config  # noqa: E402
from p0 import conjugate as C  # noqa: E402
from p0.tasks import HELDOUT_KNOWLEDGE_TASKS, KNOWLEDGE_TASKS, build_instances  # noqa: E402


def _names(lang):
    return {t: {n: [f"{lang}_{n}"] for n, _ in ents} for t, (_, ents) in {**KNOWLEDGE_TASKS, **HELDOUT_KNOWLEDGE_TASKS}.items()}


def test_aligned_with_english_one_to_one():
    cfg = load_config(str(ROOT / "configs" / "phase1_pinned.yaml"))
    en = {i.uid: i for i in build_instances(cfg) if i.tier in (1, 2)}
    for L in C.LANGS:
        ins = C.build_conjugate_instances(cfg, L, _names(L))
        got = {i.uid.split(":", 1)[1]: i for i in ins}
        assert set(got) == set(en)
        for u, i in got.items():
            e = en[u]
            assert (i.tier, i.task, i.template_id, i.reply_hint, i.split) == (e.tier, e.task, e.template_id, e.reply_hint, e.split)
            assert len(i.entities) == len(e.entities) and i.target == e.target
            assert bool(i.prefill) == bool(e.prefill)


def test_dropped_entities_and_missing_tasks():
    cfg = load_config(str(ROOT / "configs" / "phase1_pinned.yaml"))
    names = {"planets": {"Mars": ["Marte"], "Venus": ["Venus"], "Earth": []}}
    ins = C.build_conjugate_instances(cfg, "es", names, tiers=(2,))
    assert {i.task for i in ins} == {"planets"}
    assert [n for n, _ in ins[0].entities] == ["Venus", "Mars"]          # English order kept, empty dropped


def test_gender_agreement_and_measure_words():
    assert C.knowledge_question("es", "canadian_provinces", 1) == "Nombra una sola provincia de Canadá."
    assert C.knowledge_question("fr", "planets", 15) == "Quelle planète du Système solaire te vient d'abord à l'esprit ?"
    assert C.knowledge_question("fr", "us_state_capitals", 8).startswith("Quelle serait une capitale")
    assert C.knowledge_question("fr", "us_states", 3) == "Donne-moi le nom d'un État des États-Unis."
    assert C.knowledge_question("zh", "us_presidents", 0) == "说出一位美国总统。"
    assert C.knowledge_question("zh", "planets", 5) == "想一颗太阳系行星。是哪一颗？"
    for L in C.LANGS:
        for t in C.CATEGORY:
            for k in range(20):
                q = C.knowledge_question(L, t, k)
                assert "{" not in q and "  " not in q


class _Tok:
    """Character-level stand-in with a chat template, enough to check the rendered text."""
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}</s>" for m in msgs) + "<assistant>"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}


def test_render_formats_and_answer_lead():
    cfg = load_config(str(ROOT / "configs" / "phase1_pinned.yaml"))
    tok = _Tok()
    for L in C.LANGS:
        ins = {i.uid: i for i in C.build_conjugate_instances(cfg, L, _names(L))}
        k = ins[f"{L}:knowledge/planets/t0"]
        r = C.render_conj(k, L, "base", tok)
        assert r.text.startswith(C.FEWSHOT[L]) and r.text.endswith(C.QA[L][1]) and r.answer_lead == C.LEAD[L]
        r = C.render_conj(k, L, "chat", tok)
        assert r.text.endswith("<assistant>") and r.answer_lead == "" and C.REPLY[L]["name"] in r.text
        r = C.render_conj(k, L, "chat_cue", tok)
        assert r.text.endswith(C.CUE[L]) and r.answer_lead == C.LEAD[L]
        s = ins[f"{L}:samanta/digit/p3"]
        r = C.render_conj(s, L, "base", tok)
        assert r.text.endswith(C.QA[L][1] + C.LEAD[L] + s.prefill)
        r = C.render_conj(s, L, "chat_cue", tok)                  # the task's own prefill replaces the cue
        assert r.text.endswith("<assistant>" + s.prefill) and C.CUE[L] not in r.text.split("<assistant>")[-1]
