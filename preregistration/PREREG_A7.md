# Preregistration of A7: confirmation of the bounded steering effect on new tasks

Registered 2026-11-29, before any A7 run. Config: section `a7` of `configs/a7.yaml` (identical to `configs/phase1_pinned.yaml` apart from `results_dir: results_a7`, the confirmation tasks, and this section).

## Why

A6 found that adding one registered direction (the A6 steering vector, k = 1) recovers about half of the gap in OLMo 2 7B, Tülu 3 8B, and Qwen2.5 7B while random directions of the same norm recover nothing. The registered tests treated prompts as independent. With the task as the unit (amendment "cluster", development log 8.39) the effect is positive in all eight held-out tasks for these three families, with task intervals far from zero, but with eight tasks and Holm over 32 layers only Qwen2.5 meets the criterion. A7 tests one fixed cell per family on many new tasks, so that neither the number of tasks nor the number of layers limits the test.

## Design

- **Tasks.** 28 tier-2 knowledge tasks never used before (`src/p0/data_a7.py`, 277 entities, 4 to 31 per task), each with the 20 held-out templates: 560 prompts, completion format. Six surface forms coincide as strings with entities of earlier tasks (Michigan and Ontario name lakes here; Denmark, Finland, Sweden, and France also occur in the held-out EU task). Tokenization with the five families' tokenizers: joint and separate encoding agree, no answer merges with a terminator, every instance has at least two first tokens (zero issues; `scripts/check_a7_tokens.py`).
- **Fixed cells** (from the registered runs, before any A7 data):
  - steer: the registered A6 steering vector (u·μ)u of the A6 discovery file, at the A6 layer with the largest recovery within tolerance at k = 1: OLMo 2 7B layer 22, Tülu 3 layer 17, Qwen2.5 layer 22 (Olmo 3 layer 19 and OLMo 2 1B layer 7, reported);
  - a4: the base residual replaces the post-trained residual at the decision position, at the A4 layer with the largest recovery within tolerance in the main study: OLMo 2 7B layer 28, Qwen2.5 layer 24 (Tülu 3 layer 16, Olmo 3 layer 26, OLMo 2 1B layer 10, reported).
- **Controls.** steer: 10 random directions with the norm of the steering vector. a4: 10 random directions per prompt with the norm of (base − post) at that prompt, added to the post residual; and the base residual of the same template of the next task (another task's donor).
- **Prompts.** Those with a gap of at least 0.1 nats (as A6).
- **Quantities.** Recovery = mean change of log N1 over the mean gap (first-token distribution over the valid answers), with a 95% interval from resampling tasks; valid-mass change.
- **Test.** Per prompt, the change of log N1 under the intervention minus that under the control (mean of the random draws); task means; one-sided one-sample t-test (degrees of freedom = tasks − 1). For a4, the larger p of the two controls. Holm over the primary families of each cell: steer over OLMo 2 7B, Tülu 3, Qwen2.5; a4 over OLMo 2 7B, Qwen2.5.
- **Criterion** (the A6 criterion with the task as unit): recovery ≥ 0.5, valid-mass change ≥ −2 points, Holm-corrected p < 0.01. Also reported: the exact task sign-flip p, the number of tasks with a positive paired difference, each task's recovery.
- **Hardware.** All five families on one GPU type (the server with four free 48 GB GPUs), one GPU per family.

## Predictions

- steer: the paired test is passed in all three primary families. Recovery is 0.45 to 0.65; Qwen2.5 meets the full criterion. OLMo 2 7B and Tülu 3 are near the threshold of one half (the swapped split gave 0.49 and 0.46), so either outcome of the recovery threshold is plausible for them.
- a4: OLMo 2 7B and Qwen2.5 meet the criterion (main-study recoveries 0.77 and 0.65).
- Olmo 3 and OLMo 2 1B: no cell meets it.
