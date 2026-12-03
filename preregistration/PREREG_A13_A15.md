# Pre-registration: A13 (top-p and top-k), A14 (a direction learned on generic text), A15 (completion-format sensitivity)

Registered 2026-12-02, before any run of A13, A14, or A15. Configuration: `configs/robust.yaml` (identical to
`configs/pareto.yaml` except `results_dir` and the sections `a13`, `a14`, `a15`). Code: `scripts/run_trunc.py`,
`scripts/run_generic.py`, `scripts/run_shots.py`, the analyses `scripts/analyze_trunc.py`, `scripts/analyze_generic.py`,
`scripts/analyze_shots.py`, and the queue `scripts/run_robust_all.py`; tests `tests/test_robust.py`.
The three studies answer objections that a reader of the paper can raise against its three contributions. None of them
changes a registered result of A1 to A12; each is reported in full whatever its outcome.

## A13. Top-p and top-k

**Question.** Contribution (iii) says that a tuned truncation sampler is the baseline for methods that restore
diversity, and the paper explains why min-p works: it keeps a band of fixed width below the top token, and that band
spans the margin that post-training opened. Only min-p and temperature were compared. Do the two most common truncation
samplers, which cut by cumulative mass (top-p) or by count (top-k) rather than by distance below the top, do as well?

**Design.** The A8 design on the same prompt sets (select: A6 held-out tasks; test: A7 confirmation tasks; single:
single-answer questions), the five A8 families, completion format (primary) and plain chat format (reported). On the
post-trained model's next-token distribution at the decision position: temperature T in {1, 1.1, 1.25, 1.5, 1.75, 2,
2.5, 3, 4, 6}; after temperature, min-p (m in {0.02, 0.05, 0.1, 0.2}), top-p (p in {0.5, 0.7, 0.8, 0.9, 0.95, 0.98,
0.99}), and top-k (k in {2, 3, 5, 10, 20, 50}); and steering by the registered vector at the A8 strengths, so that every
method is computed in one run on one kind of GPU. Top-p keeps the smallest set of most likely tokens whose mass reaches
p (the most likely token is always kept); top-k keeps the k most likely tokens (ties at the k-th value are kept). The
implementations are tested against the warpers of the transformers library.

**Analysis.** As A8: operating point of each method = the grid point with the largest mean log N1 on the select set
among those whose mean valid mass is at least the post-trained model's minus 2 points; judged on the test set. A
prompt where a truncation sampler keeps no valid first token counts as log N1 = 0 (A8.1, registered here in advance).
Per-prompt paired differences of log N1, task means, one-sided t test over the 28 tasks.

**Predictions** (completion format, primary families OLMo 2 7B, Tülu 3 8B, Qwen2.5 7B, Holm over the three, p < 0.01):
- (i) top-p beats temperature, and top-k beats temperature (two tests per family);
- (ii) min-p beats top-k. Reason: the number of alternatives varies across prompts (4 to 31 entities), so a fixed count
  either cuts alternatives or keeps invalid tokens, while a band below the top adapts to the prompt.
- No directional prediction for min-p against top-p (two-sided test reported). If top-p does as well as min-p, the
  paper's conclusion is stated for truncation samplers in general and the band explanation is presented as one account
  of why truncation works, not as the only one.
Reported: steering against top-p and top-k (two-sided), the A8 comparisons repeated in this run, the plain chat format,
the families outside the primary three, the single-answer questions, and, at each truncation operating point, the mean
share of the alternatives kept (valid first tokens with at least 2% of the base model's valid first-token mass; prompts
with at least two) and the share of prompts whose most likely invalid token is kept.

## A14. A direction learned on generic text

**Question.** Contribution (ii) rests on one direction, the top singular direction of base-minus-post residual
differences learned on six knowledge tasks. A reader can argue that any base-minus-post direction moves the
post-trained model toward its base model and so restores diversity, whatever it was learned on. Is the direction
specific to the setting of choosing among valid answers, or is it a generic post-training offset?

**Design.** Five A8 families, completion format, at the A7 steering layer. 204 short passages of everyday prose written
for this study (`data/generic/passages.txt`) that name no member of any answer set and ask no question; ordinary words
that coincide with an answer of some task (for example "family", "order", "down") are kept in their everyday sense.
Each passage is cut after half of its words and at its end, giving 408 prompts tokenized as in the completion format.
The base and the post-trained model give the residual at the last token of each prompt; v_g = (u_g . mu_g) u_g from the
base-minus-post differences by the A6 construction, rescaled to the norm of the registered vector v. On the A8 prompt
sets, steering by a v, a v_g, and a w for five random directions w of the norm of v, a in {0, 0.25, ..., 3} (A8 grid).

**Analysis.** Operating points of v and v_g chosen on the select set with the A8 rule; judged on the test set.

**Prediction** (primary families, Holm over the three, p < 0.01): (i) v beats v_g in log N1 at their operating points.
Reported: recovery of the gap and change of valid mass for both directions, v_g against random directions, cos(v, v_g)
with the 99th percentile of |cos| for 1000 random unit vectors, the norm ratio |v_g| / |v|, and the projection of the
generic mean difference on v.

**Interpretation fixed in advance.** If (i) holds and v_g recovers little, the direction is specific to the setting of
the tasks and the paper says so. If v_g recovers as much as v, the restoring direction is a general post-training
offset, and §4 is revised to say that the alternatives are held down by such an offset rather than by a mechanism
specific to choosing an answer; the hidden-versus-erased conclusion is unaffected, because it rests on the restoration
itself.

## A15. Sensitivity of the decomposition to the completion format

**Question.** The format share is the effect of changing from the completion format to the chat template, and the
completion format is one fixed three-shot prompt. Would other completion prompts change the conclusion that the weights
account for most of the gap?

**Design.** The main-study instances (tiers 1 and 2, 603 prompts; the confirmation tasks are excluded), all eight
families, base and final checkpoint, exact sequence scoring as in the main study (no decision-state analyses), in six
contexts: completion with 0, 1, 3 (the registered header, scored again), and 5 demonstrations, completion with three
other demonstrations (an animal, a vegetable, a type of tree), and the plain chat format. Demonstrations name
categories that no task asks for; the 1- and 5-demonstration headers are prefixes and extensions of the registered one.

**Analysis.** For every completion variant c, the 2x2 decomposition with c in place of the three-shot format: gap G and
format share with 95% hierarchical bootstrap intervals (10,000 resamples, tasks then prompts), a share defined only
where the interval of G excludes zero (A5). Mean valid mass of each cell.

**Predictions** (variants with at least one demonstration; the zero-shot variant is reported, because a base model
without demonstrations may not answer):
- (i) |format share| is at most one half wherever it is defined;
- (ii) the format share keeps the sign it has under the registered format wherever both are defined and the registered
  interval excludes zero.
Reported: all cells, the zero-shot variant, and the agreement of the rescored registered format with the main study
(largest difference of G; differences come from the kind of GPU only).

## Common rules

- Quick tests (`--limit`, `*_test` files) precede the queues; they are not analysed.
- The GPUs differ from the main study's (RTX 6000 Ada on srvC, RTX A6000 on srvB); every comparison within a study
  uses one run on one kind of GPU.
- Any change after the first results is an amendment, dated and reported with its reason, as A8.1 and the cluster
  amendment were.
