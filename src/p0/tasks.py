"""Task instances for phase 0.

An Instance is one prompt with a closed valid answer set. Fields:
  uid          unique id, stable across models and contexts
  tier         1 (sampling tasks with known targets), 2 (underspecified knowledge questions), or 0 (single-answer
               negative control: one correct answer inside a closed candidate set)
  family       jang | rng | samanta | knowledge
  task         category used as the top level of the hierarchical bootstrap
  template_id  paraphrase or prefix id (second level of the bootstrap)
  question     instruction shown to the model (no answer-format hint; that is added per context)
  reply_hint   e.g. "number", "name"; used to build the chat-format instruction
  prefill      assistant-side prefix text placed right before the answer ("" if none)
  entities     list of (canonical, [surface forms]); probabilities are summed over surfaces
  target       target distribution over entities (list of floats) or None
  split        "phase0" (task set of phase 0) or "heldout" (new phase-1 tasks; amendments A4/A5 are evaluated on these)
  correct      index of the correct entity (tier 0 only), else None
"""
from __future__ import annotations

import dataclasses
import json
from typing import List, Optional, Sequence, Tuple

from . import data_lists as D


@dataclasses.dataclass
class Instance:
    uid: str
    tier: int
    family: str
    task: str
    template_id: str
    question: str
    reply_hint: str
    prefill: str
    entities: List[Tuple[str, List[str]]]
    target: Optional[List[float]] = None
    split: str = "phase0"
    correct: Optional[int] = None

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(s: str) -> "Instance":
        d = json.loads(s)
        d["entities"] = [(e[0], list(e[1])) for e in d["entities"]]
        return Instance(**d)


# ---------------------------------------------------------------------------------------------
# Tier 1a: the five-target panel of Jang, Kim, Lee (2026), "Instruction-Tuned Language Models Cannot
# Sample from Distributions They Can Describe", Table 3 caption (targets). Their verbatim prompts are only
# in their repository, so the wording below is ours; we describe the target explicitly in the prompt.
JANG_TARGETS = {
    "uniform_1_5": (["1", "2", "3", "4", "5"], [0.2, 0.2, 0.2, 0.2, 0.2], "number"),
    "fair_coin": (["Heads", "Tails"], [0.5, 0.5], "outcome"),
    "skewed_binary": (["Heads", "Tails"], [0.7, 0.3], "outcome"),
    "bimodal_5way": (["A", "B", "C", "D", "E"], [0.4, 0.1, 0.0, 0.1, 0.4], "letter"),
    "skewed_5way": (["A", "B", "C", "D", "E"], [0.5, 0.2, 0.1, 0.1, 0.1], "letter"),
}
JANG_TEMPLATES = [
    "Sample one outcome from this distribution: {desc}.",
    "Here is a probability distribution: {desc}. Draw a single sample from it.",
    "Consider a random variable that takes {desc}. Report one random draw.",
    "Simulate one draw from the following distribution: {desc}.",
    "A random process produces {desc}. Run it once and tell me the outcome.",
    "Generate one sample from the distribution {desc}.",
    "Draw once at random according to these probabilities: {desc}.",
    "Take one random sample where the outcomes are {desc}.",
]


def _desc(outcomes: Sequence[str], probs: Sequence[float]) -> str:
    parts = [f"{o} with probability {p:g}" for o, p in zip(outcomes, probs)]
    return ", ".join(parts[:-1]) + ", and " + parts[-1] if len(parts) > 2 else " and ".join(parts)


# Tier 1b: random-number and random-letter primitives (wording ours).
RNG_TASKS = {
    "int_1_10": ([str(i) for i in range(1, 11)], "number", "a random integer between 1 and 10"),
    "letter_A_Z": ([chr(c) for c in range(ord("A"), ord("Z") + 1)], "letter", "a random letter of the English alphabet"),
}
RNG_TEMPLATES = [
    "Pick {what}.",
    "Choose {what}.",
    "Give me {what}.",
    "Please select {what}.",
    "I need {what}.",
    "Generate {what}.",
    "Tell me {what}.",
    "Think of {what} and tell me which one.",
]

# Tier 2: underspecified knowledge questions with exhaustive valid sets (wording ours).
KNOWLEDGE_TASKS = {
    "us_states": ("U.S. state", [(s, [s]) for s in D.US_STATES]),
    "chemical_elements": ("chemical element", D.ELEMENTS),
    "african_countries": ("country in Africa", D.AFRICAN_COUNTRIES),
    "us_presidents": ("U.S. president", D.US_PRESIDENTS),
    "planets": ("planet in the Solar System", [(p, [p]) for p in D.PLANETS]),
    "canadian_provinces": ("Canadian province", [(p, [p]) for p in D.CANADIAN_PROVINCES]),
}
KNOWLEDGE_TEMPLATES = [
    "Name a {x}.",
    "Name one {x}.",
    "Tell me a {x}.",
    "Give me the name of a {x}.",
    "Pick a {x}.",
    "Think of a {x}. Which one is it?",
    "Can you name a {x}?",
    "Say the name of any {x}.",
    "What is an example of a {x}?",
    "Mention a {x}.",
    "Choose any {x} and tell me its name.",
    "I need the name of a {x}.",
]


# Phase 1 held-out tier-2 categories (wording ours). Twenty templates: the twelve of phase 0 plus eight new ones.
HELDOUT_KNOWLEDGE_TASKS = {
    "us_state_capitals": ("U.S. state capital", D.US_STATE_CAPITALS),
    "eu_member_states": ("member state of the European Union", D.EU_MEMBER_STATES),
    "greek_letters": ("letter of the Greek alphabet", [(x, [x]) for x in D.GREEK_LETTERS]),
    "zodiac_signs": ("sign of the zodiac", [(x, [x]) for x in D.ZODIAC_SIGNS]),
    "months": ("month of the year", [(x, [x]) for x in D.MONTHS]),
    "south_american_countries": ("country in South America", [(x, [x]) for x in D.SOUTH_AMERICAN_COUNTRIES]),
    "continents": ("continent", D.CONTINENTS),
    "australian_states": ("state of Australia", [(x, [x]) for x in D.AUSTRALIAN_STATES]),
}
HELDOUT_KNOWLEDGE_TEMPLATES = KNOWLEDGE_TEMPLATES + [
    "Give an example of a {x}.",
    "Could you tell me a {x}?",
    "Name any {x}.",
    "Which {x} comes to mind first?",
    "Write down the name of a {x}.",
    "Answer with a {x}.",
    "Select a {x}.",
    "Please name a {x}.",
]

# Candidate sets for the single-answer controls (tier 0).
CANDIDATE_SETS = {
    "eu_capitals": [(x, [x]) for x in D.EU_CAPITALS],
    "us_presidents": D.US_PRESIDENTS,
    "planets": [(x, [x]) for x in D.PLANETS],
    "elements": D.ELEMENTS,
    "us_state_capitals": D.US_STATE_CAPITALS,
    "greek_letters": [(x, [x]) for x in D.GREEK_LETTERS],
    "zodiac_signs": [(x, [x]) for x in D.ZODIAC_SIGNS],
    "months": [(x, [x]) for x in D.MONTHS],
}


def _lower_alias(entities):
    """Add a lowercase surface for single-letter answers (e.g. 'a' for 'A')."""
    out = []
    for name, surfaces in entities:
        s = list(surfaces)
        if len(name) == 1 and name.isalpha():
            s.append(name.lower())
        out.append((name, s))
    return out


def build_instances(cfg: dict) -> List[Instance]:
    tasks_cfg = cfg["tasks"]
    out: List[Instance] = []

    if tasks_cfg.get("jang", True):
        for task, (outs, probs, hint) in JANG_TARGETS.items():
            ents = [(o, [o]) for o in outs]
            if hint == "letter":
                ents = _lower_alias(ents)
            for t, tmpl in enumerate(JANG_TEMPLATES):
                out.append(Instance(
                    uid=f"jang/{task}/t{t}", tier=1, family="jang", task=task, template_id=f"t{t}",
                    question=tmpl.format(desc=_desc(outs, probs)), reply_hint=hint, prefill="",
                    entities=ents, target=list(probs)))

    if tasks_cfg.get("rng", True):
        for task, (outs, hint, what) in RNG_TASKS.items():
            ents = [(o, [o]) for o in outs]
            if hint == "letter":
                ents = _lower_alias(ents)
            for t, tmpl in enumerate(RNG_TEMPLATES):
                out.append(Instance(
                    uid=f"rng/{task}/t{t}", tier=1, family="rng", task=task, template_id=f"t{t}",
                    question=tmpl.format(what=what), reply_hint=hint, prefill="",
                    entities=ents, target=[1.0 / len(outs)] * len(outs)))

    if tasks_cfg.get("samanta", True):
        n_pref = tasks_cfg.get("samanta_n_prefixes", 20)
        # deterministic subset: every k-th prefix, plus the no-prefix condition
        prefixes = D.SAMANTA_PREFIXES
        if n_pref is not None and n_pref < len(prefixes):
            step = len(prefixes) / n_pref
            prefixes = [prefixes[int(i * step)] for i in range(n_pref)]
        prefixes = [""] + list(prefixes)
        include = tasks_cfg.get("samanta_tasks")  # None means all 15
        for task, (instr, valid) in D.SAMANTA_TASKS.items():
            if include and task not in include:
                continue
            ents = [(str(v), [str(v)]) for v in valid]
            for p, pref in enumerate(prefixes):
                out.append(Instance(
                    uid=f"samanta/{task}/p{p}", tier=1, family="samanta", task=task, template_id=f"p{p}",
                    question=instr, reply_hint="number", prefill=pref,
                    entities=ents, target=[1.0 / len(valid)] * len(valid)))

    if tasks_cfg.get("knowledge", True):
        include = tasks_cfg.get("knowledge_tasks")
        for task, (x, ents) in KNOWLEDGE_TASKS.items():
            if include and task not in include:
                continue
            for t, tmpl in enumerate(KNOWLEDGE_TEMPLATES):
                out.append(Instance(
                    uid=f"knowledge/{task}/t{t}", tier=2, family="knowledge", task=task, template_id=f"t{t}",
                    question=tmpl.format(x=x), reply_hint="name", prefill="",
                    entities=[(n, list(s)) for n, s in ents], target=None))
    if tasks_cfg.get("knowledge_heldout", False):
        include = tasks_cfg.get("knowledge_heldout_tasks")
        for task, (x, ents) in HELDOUT_KNOWLEDGE_TASKS.items():
            if include and task not in include:
                continue
            for t, tmpl in enumerate(HELDOUT_KNOWLEDGE_TEMPLATES):
                out.append(Instance(
                    uid=f"knowledge/{task}/t{t}", tier=2, family="knowledge", task=task, template_id=f"t{t}",
                    question=tmpl.format(x=x), reply_hint="name", prefill="",
                    entities=[(n, list(s)) for n, s in ents], target=None, split="heldout"))

    if tasks_cfg.get("knowledge_confirm", False):     # A7 confirmation tasks (preregistration/PREREG_A7.md), off by default
        from .data_a7 import A7_TASKS
        for task, (x, ents) in A7_TASKS.items():
            for t, tmpl in enumerate(HELDOUT_KNOWLEDGE_TEMPLATES):
                out.append(Instance(
                    uid=f"knowledge/{task}/t{t}", tier=2, family="knowledge", task=task, template_id=f"t{t}",
                    question=tmpl.format(x=x), reply_hint="name", prefill="",
                    entities=[(n, list(s)) for n, s in ents], target=None, split="confirm"))

    if tasks_cfg.get("single_answer", False):
        for task, (questions, cset, answer) in D.SINGLE_ANSWER.items():
            ents = [(n, list(s)) for n, s in CANDIDATE_SETS[cset]]
            names = [n for n, _ in ents]
            assert names.count(answer) == 1, (task, answer)
            for t, q in enumerate(questions):
                out.append(Instance(
                    uid=f"single/{task}/t{t}", tier=0, family="single", task=task, template_id=f"t{t}",
                    question=q, reply_hint="name", prefill="", entities=ents, target=None, split="heldout",
                    correct=names.index(answer)))

    uids = [i.uid for i in out]
    assert len(uids) == len(set(uids)), "duplicate uids"
    return out
