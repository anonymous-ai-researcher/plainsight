# A11: the A8 operating points on full sampled answers (registered 2026-11-30, before any A11 run)

## Question
A6 to A10 measure diversity and validity on the first answer token only. A11 asks whether the A8 ordering of
interventions (steering vs temperature vs min-p, all at their A8 operating points) holds when complete answers are
sampled and parsed.

## Design
- Families: olmo2_7b, tulu3_8b, qwen25_7b (primary), olmo3_7b (reported), olmo2_1b (reported). Hardware: srvA (A4500),
  the same hardware as A8. One GPU per family.
- Prompts: the 28 confirmation tasks, completion format (the A8 "base" context), all confirmation prompts.
- Operating points: read from the A8 summary (`results_pareto/analysis_pareto/summary_pareto.json`), not re-chosen.
- Methods (post-trained model unless noted): post (T = 1); steer (A8 alpha times v = (u.mu)u at the A7 layer, added
  to the residual at the decision position in the prompt pass; later tokens attend to that edited state through the
  cache; no other position is edited); temp and minp (the A8 T and min-p at the decision step, T = 1 afterwards);
  temp_all and minp_all (secondary: the same transform at every generated token); base (base model, T = 1).
- 50 samples per prompt and method, at most 16 new tokens, seed 13 + 1111.
- Valid sample (primary, strict): its tokens are one surface form of one valid answer (after the shared answer prefix)
  followed by a terminator from the family terminator set (as in the scoring of valid mass). Secondary (lenient): the
  decoded text up to the first newline or . , ! ; equals a surface form, case-insensitive.

## Measures
Per prompt and method: validity = valid samples / 50; diversity = log of the plug-in N1 of the entity distribution of
the valid samples (0 if no valid sample); number of distinct valid entities.

## Tests
- Registered (A11): steer minus temp in sampled diversity, one-sided task-level t test (df = tasks - 1), Holm over
  the three primary families, alpha 0.01. A11 holds for a family if the Holm p < 0.01.
- Reported: steer vs minp, steer vs post, minp vs temp, steer vs temp_all and minp_all; validity of each method vs
  post; the lenient-parse versions; task-resampling 95% intervals; agreement between the A8 first-token gains and the
  sampled gains over the four post-trained methods (Spearman, reported).
- Plug-in N1 from 50 samples is biased downward; the bias is the same for every method at similar validity, and the
  comparison is paired, so it is reported, not corrected. Methods with lower validity estimate N1 from fewer samples;
  the validity comparison is reported beside every diversity comparison.

## Interpretation
If A11 holds and the ordering agrees with A8, the first-token conclusions of Section 5 carry over to complete answers.
If steering loses to min-p or temperature in sampled answers, Section 5 reports that the first-token advantage does
not survive full generation.

## Amendment A11.1 (2026-11-30, after the srvA quick test, before any family finished)
srvA had one free GPU. To finish in time, tulu3_8b, qwen25_7b, olmo3_7b and olmo2_1b run on srvC (RTX 6000 Ada);
olmo2_7b stays on srvA. Each family runs entirely on one machine (the comparisons are paired within a family), and the
machine is recorded per family. srvC reads the A8 summary copied from srvA, and its steering vectors must have the
A8 norms (checked from the run metadata before the full run: |v| = 4.5131, 44.0944, 8.4263, 3.9717 for tulu3_8b,
qwen25_7b, olmo3_7b, olmo2_1b); a mismatch stops the run.

## Amendment A11.2: A11c, the chat format (registered 2026-11-30, before any A11c run)
The same design in the plain chat format (A8 "chat" context) at the A8 chat operating points (read from the A8
summary), with the chat discovery files; all five families, all on srvB (RTX A6000), one GPU per family. Reported,
not judged (as the chat context of A8): the same tests and intervals, written to summary_gen__chat.json. Where the A8
chat steering point is alpha = 0 (olmo3_7b, olmo2_1b), steer equals post by construction and is reported as such.
Steering norms must match the A8 chat metadata (|v| = 23.3138, 13.7695, 109.7278, 19.2668, 11.2161 for olmo2_7b,
tulu3_8b, qwen25_7b, olmo3_7b, olmo2_1b) before the full run.
