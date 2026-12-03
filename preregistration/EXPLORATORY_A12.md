# A12 (exploratory): the margin under steering and across training stages

Written 2026-12-01, after the results of A8, A10 and A11 and before any A12 run. A12 is NOT a registered test: it was
designed after seeing that (a) post-training widens the margin between the preferred answer and the alternatives while
largely preserving their order (A10), and (b) a tuned min-p sampler at temperature T and threshold m keeps exactly the
tokens within T ln(1/m) nats of the most likely token of the unmodified distribution. It is reported as exploratory.
The expectations below are written down before the runs so that the paper can say which of them held.

## Questions
- A12a (steering). A6 to A9 show that one direction restores part of the diversity gap. Does it do so by narrowing
  the margin, and does it leave the order of the alternatives intact?
- A12b (stages). A10 measured the base and the final checkpoints only. At which training stage does the margin widen,
  and does that stage agree with the stage at which the diversity gap opens (main study)?

## Design
- Hardware: srvA (RTX A4500), as A8 and A10; base and post rows are taken from A10 (same GPUs), not rerun.
- Prompts: the 28 confirmation tasks (primary) and the tier-1 sampling tasks (reported), completion format for A12a;
  both formats for A12b (as A10).
- A12a: families olmo2_7b, tulu3_8b, qwen25_7b (primary), olmo3_7b, olmo2_1b (reported). The registered A6 vector at
  the A7 layer, scaled by alpha in {0.5, 1, 1.25, 2} (every A8 operating point is in the set), and three random
  directions of the same norm at each alpha. Full-vocabulary rank statistics at the decision position (run_rank.py).
- A12b: every intermediate checkpoint of olmo2_1b, olmo2_7b, olmo2_13b, olmo2_32b, tulu3_8b (sft, dpo) and olmo3_7b
  (instruct_sft, instruct_dpo, think_sft, think_dpo, think_final, five RL-Zero runs). No intervention.
- Definitions: those of A10 (alternatives = valid first tokens with at least 2% of the base model's valid first-token
  mass; margin; coverage; separability; Kendall tau), plus the margin of the most likely invalid token.
- Statistics: task means, 95% task-resampling intervals, one-sided task-level t tests of paired differences; no
  multiplicity correction and no pass/fail criterion (exploratory).

## Expectations (fixed before the runs)
E1. At its A8 operating point, steering reduces the margin of the post-trained model in the three primary families
    (task interval of the reduction above zero); random directions of the same norm do not.
E2. Steering keeps the order: mean Kendall tau between the steered and the unedited post-trained model at least 0.8.
E3. Steering does not restore the base margin: the steered margin stays above the base model's.
E4. In Olmo 3 and OLMo 2 1B, where steering restores little diversity, the reduction of the margin is small (less than
    a quarter of the base-to-post increase).
E5. The margin widens most at the stage where the main study places the largest tier-2 gap (completion-aligned
    analysis, summary of 2026-11-27): supervised fine-tuning for OLMo 2 1B, 13B and 32B and for both Olmo 3 lines,
    DPO for OLMo 2 7B (0.38 against 0.24 nats at SFT). Tülu 3 has no clear stage there (0.12 at SFT, 0.11 at DPO),
    so no expectation. The final RL stage changes the margin little (less than a fifth of the base-to-final increase).
E6. Among the Olmo 3 RL-Zero runs, General and IF widen the margin more than Code and Math.
Unknown in advance (no expectation): whether steering pulls the most likely invalid token closer as well (the source
of its validity cost), and how the Olmo 3 Instruct SFT checkpoint, which starts from Think SFT, compares with it.

## Notes
- The Olmo 3 Instruct SFT checkpoint was trained from the Think SFT checkpoint (Olmo 3 report, p.57), so the
  Instruct line is base → Think SFT → Instruct SFT → Instruct DPO → Instruct.
- Sanity check built into the analysis: the unedited cell of A12a must reproduce the A10 post-trained rows.
