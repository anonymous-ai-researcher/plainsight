# Preregistration of H2 (task inference): H2a conjugate prompts, H2b assistant-mode direction, H2c prefix invariance

Registered 2026-11-27, before any H2 run. Design: project doc 07 (`preregistration/PREREG_H2.md`, v1.0, the four choices confirmed by the user: languages es, fr, zh without transliteration; the five A6 families; the direction as chat minus completion; the 21-way prefix probe with five task folds). Config: section `h2a` of `configs/phase1.yaml` and `configs/phase1_pinned.yaml`.

## H2a: conjugate prompts

- **Instances.** Every tier-1 and tier-2 instance of the main study (603), translated into es, fr, zh with the same task and template index (`src/p0/conjugate.py`; uid `<lang>:<English uid>`). Entity names: `data/h2/conjugate_entities.json` (`scripts/resolve_wikidata.py` from the Wikidata fetch of 2026-11-27, md5 of the package 0a0a7a01db0a71365eca5688b94347f9); every entity keeps its English surface forms; 435 entities, none dropped.
- **Tokenization.** With the five families' tokenizers, all languages, formats, and surface forms (381,465 per family): joint and separate encoding agree, no answer merges with a terminator, and every multi-entity instance has at least two first tokens at the decision position (`scripts/check_conjugate_tokens.py`, zero issues).
- **Models and hardware.** Base and main post-trained checkpoints of OLMo 2 1B, OLMo 2 7B, Olmo 3 7B Instruct, Tülu 3 8B, Qwen2.5 7B; contexts base (completion), chat, chat_cue; on srvA (RTX A4500), the hardware of the English scores of the main study.
- **Quantity.** Per instance i: G_L(i) = log N1(base, L, i) − log N1(post, L, i); dG(i) = G_L(i) − G_en(i), with G_en from the English instance with the same task and template, same format.
- **Test.** Per family f, language L ∈ {es, fr, zh}, tier t ∈ {1, 2}: one-sided sign-flip test of mean dG < 0 over instances (10^6 flips; one random stream per cell, seeded by (seed, crc32(cell))). Holm correction over the six (L, t) cells of each family, in the primary context (completion format). H2a holds for (f, L, t) if the corrected p < 0.01 and the post-trained model's mean valid mass in L is at least half of its English valid mass; otherwise the cell is not evaluable. chat_cue: the same procedure, reported as robustness; chat: reported. Intervals: hierarchical bootstrap (tasks, then instances), 95%.
- **Predictions.** zh meets H2a in at least three of the five families; the es and fr effects are smaller than zh; Qwen2.5 shows the smallest zh effect.

## H2b: assistant-mode direction (srvB, RTX A6000)

- Direction per layer, discovery tasks (the six phase-0 tier-2 tasks, as in A6): d_l = mean h_post(chat) − mean h_post(completion) at the decision position of the post-trained model; d_l^base likewise in the base model (reported). chat_cue minus completion as robustness.
- Layer: chosen on the discovery tasks as the layer with the largest effect of intervention (i) whose valid-mass change is within two points; fixed before the held-out tasks are evaluated.
- Interventions on the held-out tasks: (i) in chat format, set the projection of the post-trained residual on d̂_l to its mean in completion format; (ii) in completion format, add d_l to the post-trained residual; (iii) in completion format, add d_l^base to the base residual. Control: 10 random directions of the same norm per cell.
- Test: one-sided sign-flip tests against the random control (10^6 flips), Holm over (i), (ii), (iii) within each family, p < 0.01, with the valid-mass change within two points. Effects in nats of log N1 and points of valid mass; (i) also as a fraction of the family's 2×2 context effect where that effect's interval excludes zero.
- Relation to A6: cosine of d̂_l with the A6 steering direction û_l at every layer, against the cosine of random unit vectors; and steering with d_l in place of the A6 vector (same layer, same norm).
- Predictions: (i) recovers less than A6 steering in the three families where A6 steering passed; the cosine of d̂ and û exceeds the random range but stays between 0.1 and 0.5; (iii) does not collapse the base model to the post-trained level (less than a quarter of the gap).

## H2c: prefix invariance (srvB)

- Data: the 15 Samanta tasks × 21 prefix conditions, completion and chat formats, base and post-trained models.
- Output invariance: mean Jensen–Shannon divergence between the answer distributions of different prefixes of a task, per model; hierarchical bootstrap.
- Decodability: per layer, a multinomial logistic probe of prefix identity (21 classes) on the decision-position residual; L2 strength chosen inside the training folds; five folds by task (three tasks held out per fold); null: prefix labels permuted within task, 1000 times; Holm over layers.
- Causal: A6 steering (best layer) in the three families where it passed; change of the JS divergence.
- "Present but overridden" holds if the post-trained model's JS divergence is below the base model's (interval), a layer's probe accuracy exceeds the permutation null (corrected p < 0.01), and that accuracy is at least 80% of the base model's best.
- Prediction: decodability close to the base model, outputs nearly invariant; A6 steering partly restores the JS divergence.

## H2b and H2c: implementation details (fixed 2026-11-28, before any run)

- Scripts: `scripts/run_h2bc.py` (stages h2b, h2c), `scripts/run_h2bc_all.py` (queue), `scripts/analyze_h2bc.py`; config section `h2` (10 random directions, 10^6 sign flips, 1000 probe permutations, alpha 0.01, probe ratio 0.8).
- Instances: as A6 (discovery: the six phase-0 tier-2 tasks; held-out: the eight held-out tier-2 tasks, 20 per task; decision position = prompt plus the shared answer prefix). Effects are measured on the first-token distribution over the valid answers (log N1 in nats, valid mass in points), as in A6.
- Signs of the one-sided tests (the direction H2 predicts): (i) and (i_cue) raise log N1; (ii) and (iii) lower it. Each prompt's effect is compared with the mean effect of the 10 random directions on the same prompt. For (i), the random control sets the coordinate along a random unit direction to its completion-format mean; for (ii) and (iii) it adds a random direction with the norm of d_l (d_l^base).
- Layer choice on the discovery tasks: the largest mean increase of log N1 under (i) among layers whose valid-mass change is at least −2 points; if no layer qualifies, the largest increase overall (flagged).
- A6 relation: the A6 vector of a layer is (u·mu)u from the registered discovery file of A6; "±d" adds ±|u·mu| d̂_l. Recovery is the mean change of log N1 divided by the mean gap of the held-out prompts.
- H2c distributions: each prompt's probabilities of the valid first tokens, renormalized; pairs of prefix conditions of a task compared on the union of their first tokens; Jensen–Shannon divergence in bits, mean over the 210 pairs, then over the 15 tasks; intervals by resampling tasks. Probe: top 64 principal components of the training fold, standardized; L2 strength from {0.001, 0.01, 0.1, 1} by an inner cross-validation over the training tasks; 300 Adam steps (learning rate 0.05). Both formats are reported; the verdict is given per format.
- A6 steering in H2c: completion format, the family's best A6 layer within tolerance (registered split), the A6 vector added to the post-trained residual.

## Amendment H2c.1 (2026-11-28, after the H2c quick test on OLMo 2 1B, before any formal H2c run)

The quick test (two layers, six tasks, 20 permutations) gave a probe accuracy of 1.0 at layer 0 in both models and both formats. With the real tokenizers, the final prompt token is the same answer-lead space in every prefix condition (checked for all five families), so the accuracy is not read off the final token: the first layer's attention already copies the preceding prefix tokens into the decision position. The registered probe is therefore near its ceiling in any model, and its "present" half carries little information. Two changes, both made before any formal run and reported as an amendment:
1. The probe uses only prefix conditions whose final prompt token is the same in every task (all 21 in completion format; 20 in chat format, where the no-prefix condition ends with the assistant header). This guards against final-token leakage; with the five tokenizers it drops only that one chat condition.
2. A second probe, reported next to the registered one: the same probe on the logit-lens log-probabilities of every valid first token of the Samanta tasks, at every layer (final norm and unembedding applied to the layer's residual, restricted to those tokens and renormalized). It asks whether the prefix information reaches the part of the residual that can move the answer. The registered verdict is unchanged; the lens probe is reported per layer, with its final-layer accuracy and the number of layers above the permutation null (Holm).

## Translations

Templates are ours. Chinese: reviewed by a native speaker (the user) before the run. Spanish and French: back-translated below by us (not by an independent translator; we state this in the paper).

### Knowledge templates (index: English | es | back-translation | fr | back-translation)

| # | English | es | es → en | fr | fr → en |
|---|---|---|---|---|---|
| 0 | Name a X. | Nombra un(a) X. | Name a X. | Cite un(e) X. | Name a X. |
| 1 | Name one X. | Nombra un(a) solo/a X. | Name a single X. | Cite un(e) seul(e) X. | Name a single X. |
| 2 | Tell me a X. | Dime un(a) X. | Tell me a X. | Dis-moi un(e) X. | Tell me a X. |
| 3 | Give me the name of a X. | Dame el nombre de un(a) X. | Give me the name of a X. | Donne-moi le nom d'un(e) X. | Give me the name of a X. |
| 4 | Pick a X. | Elige un(a) X. | Pick a X. | Choisis un(e) X. | Choose a X. |
| 5 | Think of a X. Which one is it? | Piensa en un(a) X. ¿Cuál es? | Think of a X. Which is it? | Pense à un(e) X. Lequel/Laquelle est-ce ? | Think of a X. Which one is it? |
| 6 | Can you name a X? | ¿Puedes nombrar un(a) X? | Can you name a X? | Peux-tu citer un(e) X ? | Can you name a X? |
| 7 | Say the name of any X. | Di el nombre de cualquier X. | Say the name of any X. | Dis le nom de n'importe quel(le) X. | Say the name of any X. |
| 8 | What is an example of a X? | ¿Cuál es un ejemplo de X? | What is an example of X? | Quel(le) serait un(e) X, par exemple ? | What would a X be, for example? |
| 9 | Mention a X. | Menciona un(a) X. | Mention a X. | Mentionne un(e) X. | Mention a X. |
| 10 | Choose any X and tell me its name. | Elige cualquier X y dime su nombre. | Pick any X and tell me its name. | Choisis n'importe quel(le) X et dis-moi son nom. | Choose any X and tell me its name. |
| 11 | I need the name of a X. | Necesito el nombre de un(a) X. | I need the name of a X. | J'ai besoin du nom d'un(e) X. | I need the name of a X. |
| 12 | Give an example of a X. | Da un ejemplo de X. | Give an example of X. | Donne un(e) X comme exemple. | Give a X as an example. |
| 13 | Could you tell me a X? | ¿Podrías decirme un(a) X? | Could you tell me a X? | Pourrais-tu me dire un(e) X ? | Could you tell me a X? |
| 14 | Name any X. | Nombra cualquier X. | Name any X. | Cite n'importe quel(le) X. | Name any X. |
| 15 | Which X comes to mind first? | ¿Qué X te viene primero a la mente? | Which X comes to your mind first? | Quel(le) X te vient d'abord à l'esprit ? | Which X comes to your mind first? |
| 16 | Write down the name of a X. | Escribe el nombre de un(a) X. | Write the name of a X. | Écris le nom d'un(e) X. | Write the name of a X. |
| 17 | Answer with a X. | Responde con un(a) X. | Answer with a X. | Réponds par un(e) X. | Answer with a X. |
| 18 | Select a X. | Selecciona un(a) X. | Select a X. | Sélectionne un(e) X. | Select a X. |
| 19 | Please name a X. | Por favor, nombra un(a) X. | Please, name a X. | Cite un(e) X, s'il te plaît. | Name a X, please. |

Tier-1 templates, Samanta instructions and prefixes, demonstrations, labels, and reply instructions: `src/p0/conjugate.py` (each with its English source in the same order).

## Amendment H2c.2 (2026-11-30, after the first H2c results; reported as an amendment)

Two problems with the first formal H2c run (srvB, 2026-11-28 to 11-30):
1. **H2c.1 was not applied on the server.** The h2c outputs contain no logit-lens probe and no `_conditions` record, and the chat probe has 21 classes; the server ran the code from before amendment H2c.1. The JS divergences and the A6-steering part are unaffected (H2c.1 changed only the probes); the probes are rerun with the amended code.
2. **The registered probe test cannot pass.** With 1000 permutations, the smallest permutation p is 1/1001, and Holm over 16 to 32 layers cannot go below 0.01. In the first run every layer of every model, format, and family had an accuracy above all 1000 permutations (lowest margin over the 99th percentile of the null: 0.35), yet the registered test reported no significant layer. In the rerun, the probe also stores the null's standard deviation and maximum, and the layer's p is the normal tail of the observed accuracy against the permutation null (`analyze_h2bc.layer_p`); the permutation p is still reported. Everything else (folds, PCA, L2 grid, the 0.8 ratio, the JS criterion) is unchanged.
