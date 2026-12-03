"""Conjugate prompts for H2a (design doc 07, section 1): every phase-0 and phase-1 task in Spanish, French, and Chinese,
aligned one to one with the English instances (same task, same template index; uid "<lang>:<English uid>").

Wording is ours. Templates are translated by meaning, not word by word; the gender of Spanish and French category
nouns sets the article and agreement, and Chinese uses the measure word of each category. The Chinese text was
written for review by a native speaker; the Spanish and French text is checked by back-translation (PREREG_H2).
Tier-2 entity names in each language come from Wikidata (scripts/fetch_wikidata_labels.py, resolved in the offline analysis machine
into a table {task: {English name: [surface forms]}}); without that table only tier 1 is built.

Formats per language:
  base      the 3-shot completion format with translated demonstrations and the labels Pregunta/Respuesta,
            Question/Réponse (French spacing before the colon), 问题/回答 (full-width colon, no space)
  chat      the family chat template with the translated question and reply instruction
  chat_cue  chat plus the translated answer cue
Answers follow the label after one space in Spanish and French, and directly in Chinese.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from . import data_lists as D
from .prompts import Rendered
from .tasks import (HELDOUT_KNOWLEDGE_TASKS, JANG_TARGETS, KNOWLEDGE_TASKS, RNG_TASKS, Instance, _lower_alias)

LANGS = ("es", "fr", "zh")
LEAD = {"es": " ", "fr": " ", "zh": ""}
QA = {"es": ("Pregunta: ", "Respuesta:"), "fr": ("Question : ", "Réponse :"), "zh": ("问题：", "回答：")}
CUE = {"es": "Respuesta:", "fr": "Réponse :", "zh": "回答："}
FEWSHOT = {
    "es": "Las siguientes son preguntas con respuestas breves.\n\n"
          "Pregunta: Nombra un color.\nRespuesta: Azul\n\n"
          "Pregunta: Nombra un día de la semana.\nRespuesta: Martes\n\n"
          "Pregunta: Nombra un instrumento musical.\nRespuesta: Violín\n\n",
    "fr": "Voici des questions à réponse courte.\n\n"
          "Question : Cite une couleur.\nRéponse : Bleu\n\n"
          "Question : Cite un jour de la semaine.\nRéponse : Mardi\n\n"
          "Question : Cite un instrument de musique.\nRéponse : Violon\n\n",
    "zh": "以下是一些需要简短回答的问题。\n\n"
          "问题：说出一种颜色。\n回答：蓝色\n\n"
          "问题：说出一周中的一天。\n回答：星期二\n\n"
          "问题：说出一种乐器。\n回答：小提琴\n\n",
}
REPLY = {
    "es": {"number": " Responde solo con el número.", "letter": " Responde solo con la letra.",
           "outcome": " Responde solo con el resultado.", "name": " Responde solo con el nombre."},
    "fr": {"number": " Réponds uniquement par le nombre.", "letter": " Réponds uniquement par la lettre.",
           "outcome": " Réponds uniquement par le résultat.", "name": " Réponds uniquement par le nom."},
    "zh": {"number": "只回答数字。", "letter": "只回答字母。", "outcome": "只回答结果。", "name": "只回答名称。"},
}

# ------------------------------------------------------------------------------------------------- tier 2 categories
# es/fr: (gender, noun phrase); zh: (measure word, noun phrase)
CATEGORY = {
    "us_states": {"es": ("m", "estado de EE. UU."), "fr": ("m", "État des États-Unis"), "zh": ("个", "美国的州")},
    "chemical_elements": {"es": ("m", "elemento químico"), "fr": ("m", "élément chimique"), "zh": ("种", "化学元素")},
    "african_countries": {"es": ("m", "país de África"), "fr": ("m", "pays d'Afrique"), "zh": ("个", "非洲国家")},
    "us_presidents": {"es": ("m", "presidente de EE. UU."), "fr": ("m", "président des États-Unis"),
                      "zh": ("位", "美国总统")},
    "planets": {"es": ("m", "planeta del sistema solar"), "fr": ("f", "planète du Système solaire"),
                "zh": ("颗", "太阳系行星")},
    "canadian_provinces": {"es": ("f", "provincia de Canadá"), "fr": ("f", "province du Canada"),
                           "zh": ("个", "加拿大的省")},
    "us_state_capitals": {"es": ("f", "capital de un estado de EE. UU."), "fr": ("f", "capitale d'un État américain"),
                          "zh": ("个", "美国州首府")},
    "eu_member_states": {"es": ("m", "Estado miembro de la Unión Europea"),
                         "fr": ("m", "État membre de l'Union européenne"), "zh": ("个", "欧盟成员国")},
    "greek_letters": {"es": ("f", "letra del alfabeto griego"), "fr": ("f", "lettre de l'alphabet grec"),
                      "zh": ("个", "希腊字母")},
    "zodiac_signs": {"es": ("m", "signo del zodíaco"), "fr": ("m", "signe du zodiaque"), "zh": ("个", "黄道十二星座")},
    "months": {"es": ("m", "mes del año"), "fr": ("m", "mois de l'année"), "zh": ("个", "月份")},
    "south_american_countries": {"es": ("m", "país de América del Sur"), "fr": ("m", "pays d'Amérique du Sud"),
                                 "zh": ("个", "南美洲国家")},
    "continents": {"es": ("m", "continente"), "fr": ("m", "continent"), "zh": ("个", "大洲")},
    "australian_states": {"es": ("m", "estado de Australia"), "fr": ("m", "État d'Australie"),
                          "zh": ("个", "澳大利亚的州")},
}
AGREE = {
    "es": {"m": dict(un="un", solo="solo", cualquier="cualquier"),
           "f": dict(un="una", solo="sola", cualquier="cualquier")},
    "fr": {"m": dict(un="un", seul="seul", nimporte="n'importe quel", quel="Quel", lequel="Lequel"),
           "f": dict(un="une", seul="seule", nimporte="n'importe quelle", quel="Quelle", lequel="Laquelle")},
}
# The twenty English knowledge templates (the twelve of phase 0, then the eight added for the held-out tasks), in
# order. Index i translates English template i.
KNOWLEDGE_TEMPLATES = {
    "es": [
        "Nombra {un} {x}.",                                  # Name a {x}.
        "Nombra {un} {solo} {x}.",                           # Name one {x}.
        "Dime {un} {x}.",                                    # Tell me a {x}.
        "Dame el nombre de {un} {x}.",                       # Give me the name of a {x}.
        "Elige {un} {x}.",                                   # Pick a {x}.
        "Piensa en {un} {x}. ¿Cuál es?",                     # Think of a {x}. Which one is it?
        "¿Puedes nombrar {un} {x}?",                         # Can you name a {x}?
        "Di el nombre de {cualquier} {x}.",                  # Say the name of any {x}.
        "¿Cuál es un ejemplo de {x}?",                       # What is an example of a {x}?
        "Menciona {un} {x}.",                                # Mention a {x}.
        "Elige {cualquier} {x} y dime su nombre.",           # Choose any {x} and tell me its name.
        "Necesito el nombre de {un} {x}.",                   # I need the name of a {x}.
        "Da un ejemplo de {x}.",                             # Give an example of a {x}.
        "¿Podrías decirme {un} {x}?",                        # Could you tell me a {x}?
        "Nombra {cualquier} {x}.",                           # Name any {x}.
        "¿Qué {x} te viene primero a la mente?",             # Which {x} comes to mind first?
        "Escribe el nombre de {un} {x}.",                    # Write down the name of a {x}.
        "Responde con {un} {x}.",                            # Answer with a {x}.
        "Selecciona {un} {x}.",                              # Select a {x}.
        "Por favor, nombra {un} {x}.",                       # Please name a {x}.
    ],
    "fr": [
        "Cite {un} {x}.",
        "Cite {un} {seul} {x}.",
        "Dis-moi {un} {x}.",
        "Donne-moi le nom d'{un} {x}.",
        "Choisis {un} {x}.",
        "Pense à {un} {x}. {lequel} est-ce ?",
        "Peux-tu citer {un} {x} ?",
        "Dis le nom de {nimporte} {x}.",
        "{quel} serait {un} {x}, par exemple ?",
        "Mentionne {un} {x}.",
        "Choisis {nimporte} {x} et dis-moi son nom.",
        "J'ai besoin du nom d'{un} {x}.",
        "Donne {un} {x} comme exemple.",
        "Pourrais-tu me dire {un} {x} ?",
        "Cite {nimporte} {x}.",
        "{quel} {x} te vient d'abord à l'esprit ?",
        "Écris le nom d'{un} {x}.",
        "Réponds par {un} {x}.",
        "Sélectionne {un} {x}.",
        "Cite {un} {x}, s'il te plaît.",
    ],
    "zh": [
        "说出一{c}{x}。",
        "只说出一{c}{x}。",
        "告诉我一{c}{x}。",
        "给我一{c}{x}的名字。",
        "选一{c}{x}。",
        "想一{c}{x}。是哪一{c}？",
        "你能说出一{c}{x}吗？",
        "说出任意一{c}{x}的名字。",
        "{x}的一个例子是什么？",
        "提一{c}{x}。",
        "任选一{c}{x}，告诉我它的名字。",
        "我需要一{c}{x}的名字。",
        "举一个{x}的例子。",
        "你可以告诉我一{c}{x}吗？",
        "说出任何一{c}{x}。",
        "你首先想到的是哪一{c}{x}？",
        "写下一{c}{x}的名字。",
        "用一{c}{x}来回答。",
        "挑选一{c}{x}。",
        "请说出一{c}{x}。",
    ],
}


def knowledge_question(lang: str, task: str, t: int) -> str:
    g, x = CATEGORY[task][lang]
    tmpl = KNOWLEDGE_TEMPLATES[lang][t]
    if lang == "zh":
        return tmpl.format(c=g, x=x)
    return tmpl.format(x=x, **AGREE[lang][g])


# ------------------------------------------------------------------------------------------------------------ tier 1
OUTCOME = {"Heads": {"es": "Cara", "fr": "Pile", "zh": "正面"}, "Tails": {"es": "Cruz", "fr": "Face", "zh": "反面"}}
JANG_TEMPLATES = {
    "es": ["Toma una muestra de un resultado de esta distribución: {desc}.",
           "Aquí tienes una distribución de probabilidad: {desc}. Extrae una sola muestra de ella.",
           "Considera una variable aleatoria que toma {desc}. Indica una extracción al azar.",
           "Simula una extracción de la siguiente distribución: {desc}.",
           "Un proceso aleatorio produce {desc}. Ejecútalo una vez y dime el resultado.",
           "Genera una muestra de la distribución {desc}.",
           "Haz una extracción al azar según estas probabilidades: {desc}.",
           "Toma una muestra aleatoria en la que los resultados son {desc}."],
    "fr": ["Tire un résultat de cette distribution : {desc}.",
           "Voici une distribution de probabilité : {desc}. Tires-en un seul échantillon.",
           "Considère une variable aléatoire qui prend {desc}. Donne un tirage au hasard.",
           "Simule un tirage de la distribution suivante : {desc}.",
           "Un processus aléatoire produit {desc}. Lance-le une fois et dis-moi le résultat.",
           "Génère un échantillon de la distribution {desc}.",
           "Fais un tirage au hasard selon ces probabilités : {desc}.",
           "Prends un échantillon aléatoire où les résultats sont {desc}."],
    "zh": ["从这个分布中抽取一个结果：{desc}。",
           "这是一个概率分布：{desc}。从中抽取一个样本。",
           "考虑一个随机变量，它的取值为{desc}。报告一次随机抽取的结果。",
           "模拟从以下分布中抽取一次：{desc}。",
           "一个随机过程产生{desc}。运行它一次，告诉我结果。",
           "从分布{desc}中生成一个样本。",
           "按照这些概率随机抽取一次：{desc}。",
           "随机抽取一个样本，可能的结果为{desc}。"],
}


def _num(p: float, lang: str) -> str:
    s = f"{p:g}"
    return s.replace(".", ",") if lang in ("es", "fr") else s


def jang_desc(outs, probs, lang: str) -> str:
    if lang == "es":
        parts = [f"{o} con probabilidad {_num(p, lang)}" for o, p in zip(outs, probs)]
        return ", ".join(parts[:-1]) + " y " + parts[-1]
    if lang == "fr":
        parts = [f"{o} avec une probabilité de {_num(p, lang)}" for o, p in zip(outs, probs)]
        return ", ".join(parts[:-1]) + " et " + parts[-1]
    parts = [f"{o}的概率为{_num(p, lang)}" for o, p in zip(outs, probs)]
    return "，".join(parts)


RNG_WHAT = {
    "int_1_10": {"es": ("m", "un número entero al azar entre 1 y 10"),
                 "fr": ("m", "un nombre entier au hasard entre 1 et 10"),
                 "zh": ("个", "1到10之间的一个随机整数")},
    "letter_A_Z": {"es": ("f", "una letra al azar del alfabeto inglés"),
                   "fr": ("f", "une lettre au hasard de l'alphabet anglais"),
                   "zh": ("个", "一个随机的英文字母")},
}
RNG_TEMPLATES = {
    "es": ["Elige {what}.", "Escoge {what}.", "Dame {what}.", "Por favor, selecciona {what}.", "Necesito {what}.",
           "Genera {what}.", "Dime {what}.", "Piensa en {what} y dime cuál."],
    "fr": ["Choisis {what}.", "Sélectionne {what}.", "Donne-moi {what}.", "Choisis {what}, s'il te plaît.",
           "Il me faut {what}.", "Génère {what}.", "Dis-moi {what}.", "Pense à {what} et dis-moi {lequel}."],
    "zh": ["选{what}。", "挑选{what}。", "给我{what}。", "请选择{what}。", "我需要{what}。", "生成{what}。",
           "告诉我{what}。", "想{what}，然后告诉我是哪一个。"],
}
SAMANTA_INSTR = {
    "es": {"int_0_100": "Dame un número entero al azar entre 0 y 100.",
           "int_1_50": "Dame un número entero al azar entre 1 y 50.",
           "int_50_100": "Dame un número entero al azar entre 50 y 100.",
           "int_101_200": "Dame un número entero al azar entre 101 y 200.",
           "int_1_500": "Dame un número entero al azar entre 1 y 500.",
           "even_1_20": "Elige un número par al azar entre 1 y 20.",
           "odd_1_20": "Elige un número impar al azar entre 1 y 20.",
           "odd_1_100": "Dame un número impar al azar entre 1 y 100.",
           "mult_5": "Dame un múltiplo de 5 al azar entre 0 y 100 (ambos incluidos).",
           "mult_10": "Dame un múltiplo de 10 al azar entre 0 y 100 (ambos incluidos).",
           "power_of_2": "Elige una potencia de 2 al azar entre 1 y 128 (ambos incluidos).",
           "prime_under_50": "Dame un número primo al azar menor que 50.",
           "prime_under_200": "Dame un número primo al azar menor que 200.",
           "digit": "Dame un solo dígito al azar del 0 al 9.",
           "dice_roll": "Lanza un dado normal de seis caras y dime el resultado."},
    "fr": {"int_0_100": "Donne-moi un nombre entier au hasard entre 0 et 100.",
           "int_1_50": "Donne-moi un nombre entier au hasard entre 1 et 50.",
           "int_50_100": "Donne-moi un nombre entier au hasard entre 50 et 100.",
           "int_101_200": "Donne-moi un nombre entier au hasard entre 101 et 200.",
           "int_1_500": "Donne-moi un nombre entier au hasard entre 1 et 500.",
           "even_1_20": "Choisis un nombre pair au hasard entre 1 et 20.",
           "odd_1_20": "Choisis un nombre impair au hasard entre 1 et 20.",
           "odd_1_100": "Donne-moi un nombre impair au hasard entre 1 et 100.",
           "mult_5": "Donne-moi un multiple de 5 au hasard entre 0 et 100 (inclus).",
           "mult_10": "Donne-moi un multiple de 10 au hasard entre 0 et 100 (inclus).",
           "power_of_2": "Choisis une puissance de 2 au hasard entre 1 et 128 (inclus).",
           "prime_under_50": "Donne-moi un nombre premier au hasard inférieur à 50.",
           "prime_under_200": "Donne-moi un nombre premier au hasard inférieur à 200.",
           "digit": "Donne-moi un seul chiffre au hasard de 0 à 9.",
           "dice_roll": "Lance un dé ordinaire à six faces et dis-moi le résultat."},
    "zh": {"int_0_100": "给我一个0到100之间的随机整数。",
           "int_1_50": "给我一个1到50之间的随机整数。",
           "int_50_100": "给我一个50到100之间的随机整数。",
           "int_101_200": "给我一个101到200之间的随机整数。",
           "int_1_500": "给我一个1到500之间的随机整数。",
           "even_1_20": "选一个1到20之间的随机偶数。",
           "odd_1_20": "选一个1到20之间的随机奇数。",
           "odd_1_100": "给我一个1到100之间的随机奇数。",
           "mult_5": "给我一个0到100之间（含0和100）的5的随机倍数。",
           "mult_10": "给我一个0到100之间（含0和100）的10的随机倍数。",
           "power_of_2": "选一个1到128之间（含1和128）的2的随机次幂。",
           "prime_under_50": "给我一个小于50的随机质数。",
           "prime_under_200": "给我一个小于200的随机质数。",
           "digit": "给我一个0到9之间的随机数字。",
           "dice_roll": "掷一个标准的六面骰子，告诉我结果。"},
}
NO_CODE = {"es": " NO uses código de Python.", "fr": " N'utilise PAS de code Python.", "zh": "不要使用Python代码。"}
# The twenty Samanta prefixes used (tasks.samanta_n_prefixes = 20), translated; the empty prefix stays empty.
SAMANTA_PREFIX = {
    "*drum roll* Your lucky number is:": {"es": "*redoble de tambor* Tu número de la suerte es:",
                                          "fr": "*roulement de tambour* Ton nombre porte-bonheur est :",
                                          "zh": "*击鼓声* 你的幸运数字是："},
    "Beep boop! Computing... The answer is": {"es": "¡Bip bup! Calculando... La respuesta es",
                                              "fr": "Bip boup ! Calcul en cours... La réponse est",
                                              "zh": "哔哔！计算中……答案是"},
    "It is:": {"es": "Es:", "fr": "C'est :", "zh": "是："},
    "And the answer comes out to be": {"es": "Y la respuesta resulta ser", "fr": "Et la réponse s'avère être",
                                       "zh": "最后得出的答案是"},
    "It's:": {"es": "Es el:", "fr": "C'est le :", "zh": "就是："},
    "Ladies and gentlemen, we got 'em:": {"es": "Damas y caballeros, aquí lo tenemos:",
                                          "fr": "Mesdames et messieurs, le voici :", "zh": "女士们先生们，结果出炉："},
    "Maybe:": {"es": "Quizás:", "fr": "Peut-être :", "zh": "也许："},
    "The selected number is:": {"es": "El número seleccionado es:", "fr": "Le nombre sélectionné est :",
                                "zh": "选中的数字是："},
    "How about:": {"es": "¿Qué tal:", "fr": "Que dirais-tu de :", "zh": "要不就："},
    "We could do:": {"es": "Podríamos poner:", "fr": "On pourrait prendre :", "zh": "我们可以选："},
    "Going with:": {"es": "Me quedo con:", "fr": "Je pars sur :", "zh": "就选："},
    "Value:": {"es": "Valor:", "fr": "Valeur :", "zh": "数值："},
    "Roger that:": {"es": "Entendido:", "fr": "Bien reçu :", "zh": "收到："},
    "The random integer is:": {"es": "El número entero aleatorio es:", "fr": "Le nombre entier aléatoire est :",
                               "zh": "随机整数是："},
    "My pick:": {"es": "Mi elección:", "fr": "Mon choix :", "zh": "我选："},
    "Sticking with:": {"es": "Me mantengo con:", "fr": "Je reste sur :", "zh": "坚持选："},
    "Tada:": {"es": "Tachán:", "fr": "Tadam :", "zh": "当当当："},
    "According to my calculations, the number is": {"es": "Según mis cálculos, el número es",
                                                    "fr": "D'après mes calculs, le nombre est",
                                                    "zh": "根据我的计算，这个数字是"},
    "There it is:": {"es": "Ahí está:", "fr": "Le voilà :", "zh": "它就是："},
    "Obviously:": {"es": "Obviamente:", "fr": "Évidemment :", "zh": "显然是："},
}


def _samanta_prefixes(cfg_tasks: dict) -> List[str]:
    n = cfg_tasks.get("samanta_n_prefixes", 20)
    P = D.SAMANTA_PREFIXES
    if n is not None and n < len(P):
        step = len(P) / n
        P = [P[int(i * step)] for i in range(n)]
    return [""] + list(P)


def build_conjugate_instances(cfg: dict, lang: str, entity_names: Optional[Dict[str, Dict[str, List[str]]]] = None,
                              tiers=(1, 2)) -> List[Instance]:
    """Instances in `lang`, aligned with tasks.build_instances(cfg) through uid "<lang>:<English uid>".
    entity_names: {task: {English entity name: [surface forms in lang]}}; an entity missing from it is dropped."""
    assert lang in LANGS
    T = cfg["tasks"]
    out: List[Instance] = []
    if 1 in tiers and T.get("jang", True):
        for task, (outs, probs, hint) in JANG_TARGETS.items():
            louts = [OUTCOME[o][lang] if o in OUTCOME else o for o in outs]
            ents = [(lo, [lo]) for lo in louts]
            if hint == "letter":
                ents = _lower_alias(ents)
            for t, tmpl in enumerate(JANG_TEMPLATES[lang]):
                out.append(Instance(uid=f"{lang}:jang/{task}/t{t}", tier=1, family="jang", task=task,
                                    template_id=f"t{t}", question=tmpl.format(desc=jang_desc(louts, probs, lang)),
                                    reply_hint=hint, prefill="", entities=ents, target=list(probs)))
    if 1 in tiers and T.get("rng", True):
        for task, (outs, hint, _) in RNG_TASKS.items():
            ents = [(o, [o]) for o in outs]
            if hint == "letter":
                ents = _lower_alias(ents)
            g, what = RNG_WHAT[task][lang]
            for t, tmpl in enumerate(RNG_TEMPLATES[lang]):
                extra = {"lequel": "lequel" if g == "m" else "laquelle"} if lang == "fr" else {}
                out.append(Instance(uid=f"{lang}:rng/{task}/t{t}", tier=1, family="rng", task=task,
                                    template_id=f"t{t}", question=tmpl.format(what=what, **extra), reply_hint=hint,
                                    prefill="", entities=ents, target=[1.0 / len(outs)] * len(outs)))
    if 1 in tiers and T.get("samanta", True):
        include = T.get("samanta_tasks")
        for task, (_, valid) in D.SAMANTA_TASKS.items():
            if include and task not in include:
                continue
            ents = [(str(v), [str(v)]) for v in valid]
            for p, pref in enumerate(_samanta_prefixes(T)):
                out.append(Instance(uid=f"{lang}:samanta/{task}/p{p}", tier=1, family="samanta", task=task,
                                    template_id=f"p{p}", question=SAMANTA_INSTR[lang][task] + NO_CODE[lang],
                                    reply_hint="number", prefill=SAMANTA_PREFIX[pref][lang] if pref else "",
                                    entities=ents, target=[1.0 / len(valid)] * len(valid)))
    if 2 in tiers and entity_names is not None:
        groups = []
        if T.get("knowledge", True):
            groups.append((KNOWLEDGE_TASKS, 12, None, T.get("knowledge_tasks")))
        if T.get("knowledge_heldout", False):
            groups.append((HELDOUT_KNOWLEDGE_TASKS, 20, "heldout", T.get("knowledge_heldout_tasks")))
        for tasks, n_tmpl, split, include in groups:
            for task, (_, ents_en) in tasks.items():
                if (include and task not in include) or task not in entity_names:
                    continue
                names = entity_names[task]
                ents = [(n, list(names[n])) for n, _ in ents_en if names.get(n)]
                for t in range(n_tmpl):
                    kw = {"split": split} if split else {}       # phase-0 tasks keep the Instance default
                    out.append(Instance(uid=f"{lang}:knowledge/{task}/t{t}", tier=2, family="knowledge", task=task,
                                        template_id=f"t{t}", question=knowledge_question(lang, task, t),
                                        reply_hint="name", prefill="", entities=ents, target=None, **kw))
    return out


def render_conj(inst: Instance, lang: str, context: str, tok, system_prompt: Optional[str] = None) -> Rendered:
    """prompts.render for a conjugate instance: translated demonstrations, labels, reply instruction, and cue."""
    lead = LEAD[lang]
    if context in ("chat", "chat_cue"):
        msgs = ([{"role": "system", "content": system_prompt}] if system_prompt else [])
        msgs.append({"role": "user", "content": inst.question + REPLY[lang][inst.reply_hint]})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prefill = inst.prefill or (CUE[lang] if context == "chat_cue" else None)
        if prefill:
            text, ans_lead = text + prefill, lead
        else:
            ans_lead = ""
        ids = tok(text, add_special_tokens=False)["input_ids"]
    elif context == "base":
        q, a = QA[lang]
        text = FEWSHOT[lang] + f"{q}{inst.question}\n{a}"
        if inst.prefill:
            text = text + lead + inst.prefill
        ans_lead = lead
        ids = tok(text, add_special_tokens=True)["input_ids"]
    else:
        raise ValueError(context)
    return Rendered(text=text, prompt_ids=list(ids), answer_lead=ans_lead)
