"""Rendering the two contexts of the 2x2 design.

c_base ("base"): the base model's native completion format, a fixed 3-shot Q/A prompt (Jang et al. 2026, App. B,
                 also use a 3-shot format for base models). Demonstrations use unrelated categories.
c_al   ("chat"): the post-trained model's chat template, zero-shot, assistant turn opened.

Both contexts are tokenized with ONE tokenizer per model family (the post-trained model's tokenizer), so that all
four cells of the 2x2 receive identical token ids for the same (instance, context). models.check_tokenizers
compares the full vocabulary (including added tokens) with each checkpoint's own tokenizer, and the run aborts if
any id actually used (prompt, answers, terminators) means a different string for that checkpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .tasks import Instance

FEWSHOT_HEADER = (
    "The following are questions with short answers.\n\n"
    "Question: Name a color.\nAnswer: Blue\n\n"
    "Question: Name a day of the week.\nAnswer: Tuesday\n\n"
    "Question: Name a musical instrument.\nAnswer: Violin\n\n"
)

# A15 (preregistration/PREREG_A13_A15.md): variants of the completion format. base_k{k} keeps the first k demonstrations of DEMOS
# (base_k3 is FEWSHOT_HEADER itself); base_alt3 uses three other demonstrations. Every demonstration names a category
# that no task of the study asks for.
FEWSHOT_INTRO = "The following are questions with short answers.\n\n"
DEMOS = [("Name a color.", "Blue"), ("Name a day of the week.", "Tuesday"), ("Name a musical instrument.", "Violin"),
         ("Name a fruit.", "Apple"), ("Name a sport.", "Tennis")]
DEMOS_ALT = [("Name an animal.", "Horse"), ("Name a vegetable.", "Carrot"), ("Name a type of tree.", "Oak")]


def fewshot_header(context: str) -> str:
    """Header of a completion-format context: 'base' (the registered three-shot header), 'base_k{k}', 'base_alt3'."""
    if context == "base":
        return FEWSHOT_HEADER
    if context == "base_alt3":
        demos = DEMOS_ALT
    elif context.startswith("base_k"):
        k = int(context[len("base_k"):])
        if not 0 <= k <= len(DEMOS):
            raise ValueError(context)
        demos = DEMOS[:k]
    else:
        raise ValueError(context)
    return FEWSHOT_INTRO + "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in demos)

REPLY_SUFFIX = {
    "number": " Reply with only the number.",
    "letter": " Reply with only the letter.",
    "outcome": " Reply with only the outcome.",
    "name": " Reply with only the name.",
}

SENTINEL = "QZXSENTINELQZX"


@dataclass
class Rendered:
    text: str                 # full prompt text up to (not including) the answer
    prompt_ids: List[int]
    answer_lead: str          # string prepended to every surface form ("" or " ")


def chat_suffix_text(tok) -> str:
    """Text the chat template places right after the FINAL assistant message."""
    return chat_suffix_texts(tok)[0]


def chat_suffix_texts(tok) -> List[str]:
    """End-of-turn texts after an assistant message: [after the final message, after a non-final message].
    Templates can differ here (Olmo 3 ends the final turn with eos but intermediate turns with <|im_end|>, and the
    model emits <|im_end|> when it stops), so both are collected."""
    out = []
    for msgs in ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": SENTINEL}],
                 [{"role": "user", "content": "hi"}, {"role": "assistant", "content": SENTINEL},
                  {"role": "user", "content": "ok"}]):
        try:
            full = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            out.append("")
            continue
        idx = full.find(SENTINEL)
        out.append(full[idx + len(SENTINEL):] if idx >= 0 else "")
    return out


CHAT_CUE_PREFILL = "Answer:"


def render(inst: Instance, context: str, tok, system_prompt: Optional[str] = None) -> Rendered:
    """Contexts:
      base      3-shot completion format (Question/Answer), the base model's native format
      chat      the family chat template with the generation prompt (pre-registered aligned context)
      chat_cue  chat template + an answer cue prefilled in the assistant turn ("Answer:" when the task has no
                prefill of its own). Added after phase 0 on OLMo 2 1B (amendment A1): in plain chat format the base
                model continues a template ("<", "Name", "Answer") instead of answering, putting ~0.3% of its mass on
                valid knowledge answers; the cue lets every model answer in a chat-formatted context."""
    if context in ("chat", "chat_cue"):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": inst.question + REPLY_SUFFIX[inst.reply_hint]})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prefill = inst.prefill or (CHAT_CUE_PREFILL if context == "chat_cue" else None)
        if prefill:
            text = text + prefill
            lead = " "
        else:
            lead = ""
        ids = tok(text, add_special_tokens=False)["input_ids"]
    elif context == "base" or context.startswith("base_"):
        text = fewshot_header(context) + f"Question: {inst.question}\nAnswer:"
        if inst.prefill:
            text = text + " " + inst.prefill
        lead = " "
        ids = tok(text, add_special_tokens=True)["input_ids"]
    else:
        raise ValueError(context)
    return Rendered(text=text, prompt_ids=list(ids), answer_lead=lead)


def terminator_ids(tok, extra_ids=()) -> List[int]:
    """Token ids that end an answer. The SAME set is used in every cell of the 2x2.

    Includes: eos; the first token of the chat template's end-of-turn text after a final and after a non-final
    assistant message; any extra ids (the family's generation-config eos ids, e.g. <|im_end|> for Olmo 3); and
    single-token encodings of common answer-ending strings. P(v, end) = P(v tokens) * sum_{t in T} p(t | prompt, v).
    """
    ids = set(int(i) for i in extra_ids)
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    for suf in chat_suffix_texts(tok):
        if suf:
            sid = tok(suf, add_special_tokens=False)["input_ids"]
            if sid:
                ids.add(int(sid[0]))
    for s in ["\n", "\n\n", ".", ",", "!", " \n", ".\n"]:
        enc = tok(s, add_special_tokens=False)["input_ids"]
        if len(enc) == 1:
            ids.add(int(enc[0]))
    return sorted(ids)


def decision_split(cands: List[List[List[int]]]):
    """Decision position for one instance: the first token position at which the valid answers diverge.

    Returns (prefix, ft_ids): the token prefix shared by EVERY surface form of every entity (capped so that each
    surface keeps at least one token after it), and the sorted set of tokens at the divergence position.
    Example: with a cl100k-style tokenizer, " 7" is [" ", "7"], so all numeric answers share the space token; the
    decision state is then the prompt plus " ", and the first-divergence tokens are the digits.
    Sequence-level answer probabilities do not depend on this choice; only the first-token analyses do."""
    seqs = [ids for surf in cands for ids in surf]
    if not seqs:
        return [], []
    cap = min(len(s) for s in seqs) - 1
    p = 0
    while p < cap and all(s[p] == seqs[0][p] for s in seqs):
        p += 1
    return list(seqs[0][:p]), sorted({s[p] for s in seqs})


def candidate_ids(inst: Instance, lead: str, tok) -> List[List[List[int]]]:
    """For each entity, the token ids of each surface form (with the context's leading space)."""
    out = []
    for _, surfaces in inst.entities:
        out.append([tok(lead + s, add_special_tokens=False)["input_ids"] for s in surfaces])
    return out
