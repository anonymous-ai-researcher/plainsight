# A8: The trade-off between diversity and validity (Pareto)

Registered 2026-11-30 (UTC), before any A8 run. Configuration: `configs/pareto.yaml` (identical to `configs/a7.yaml`
except for `results_dir` and the `pareto` section). Code: `scripts/run_pareto.py`, `scripts/run_pareto_all.py`,
`scripts/analyze_pareto.py`.

## Question

The one-dimensional direction found in A6 and A7 recovers about half of the gap, but it also costs some valid mass.
Treated as a decoding-time intervention, does it give more diverse answers than the two most common decoding methods
at the same loss of valid mass?

- Temperature: the logits over the full vocabulary are divided by T.
- Temperature with min-p: temperature T first, then only the tokens with at least m times the largest probability
  are kept.

## Design

- **Models**: the final checkpoints of five families; only the post-trained model is loaded (the base model is loaded
  afterwards, alone, for the reference point). All runs on one kind of GPU.
- **Position and measures**: the next-token distribution at the decision position, as in A4, A6, and A7.
  - Diversity: log N1 over the first tokens of valid answers.
  - Validity: the total probability of valid first tokens (valid mass, VM).
- **Formats**: completion (primary, judged); plain chat (reported, with the direction at the same layer from the
  family's own chat discovery file of A6).
- **Methods and grid**:
  - Steering: the registered A6 vector v = (u·μ)u at the A7 layer (OLMo 2 7B 22, Tülu 3 17, Qwen2.5 22, Olmo 3 19,
    OLMo 2 1B 7), scaled by α ∈ {0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3};
  - Temperature: T ∈ {1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6};
  - Min-p: m ∈ {0.02, 0.05, 0.1, 0.2}, combined with every T above;
  - Steering with temperature: α ∈ {0.5, 1} × T ∈ {1.1, 1.25, 1.5, 2} (reported only);
  - Control: 5 random directions with the norm of v, scaled by the same α.
- **Prompt sets**:
  - Selection set: the 8 held-out knowledge tasks of A6 (split held-out, tier 2, 160 prompts);
  - Test set: the 28 confirmation tasks of A7 (560 prompts);
  - Single-answer set: tier 0, 32 prompts; here added diversity is a cost; reported only.
- **Choice of the operating point**: on the selection set, for each method, the grid point with the largest mean
  log N1 among those whose mean VM is at least the post-trained model's mean VM minus 2 points. The unmodified point
  (α = 0 or T = 1) is always feasible. The choice uses the selection set only and never the test set.

## Test and criterion

On the test set, per prompt, the difference in log N1 between the steering operating point and the temperature
operating point; means per task; a one-sided t-test (degrees of freedom: number of tasks minus one, as in amendment
"cluster"). Holm's correction over the three primary families: OLMo 2 7B, Tülu 3, Qwen2.5.

**Criterion (completion format, judged per primary family)**: both of the following hold.
- Holm-corrected p < 0.01 against temperature;
- the mean VM of the steering operating point on the test set is at least the post-trained model's mean VM minus
  2 points.

**Also reported**:
- the same test against the min-p operating point;
- the paired test against random directions at the same α;
- for every operating point, the gain in log N1 over the post-trained model (task-resampling interval), the recovered
  share of the gap (prompts with a gap of at least 0.1 nats), and the change in VM;
- the change of log N1 and VM on the single-answer set;
- the frontier of every method over the full grid (both prompt sets, both formats);
- Olmo 3, OLMo 2 1B, and the chat format are reported, not judged.

## Predictions (registered)

1. In all three primary families the steering operating point beats the temperature operating point on the test
   set, and the criterion holds. Basis: within the tolerance, temperature recovers only 6% to 28% of the tier-2 gap
   (main study), whereas steering within the tolerance recovers 54% to 59% on the held-out tasks of A6.
2. Steering also beats the min-p operating point; at high temperature min-p cuts the tail, which mainly raises the
   valid mass and helps little with diversity among valid answers.
3. Random directions do not raise log N1 at any α.
4. On the single-answer set the steering operating point raises log N1 less than the temperature operating point.
   Reported, not judged.
5. In the chat format the steering operating point has a small α (in the chat screens of A6, steering lowered the
   valid mass strongly), and its advantage is unclear.

## Consistency checks

- At α = 1 the steering cell is the same computation as the steer cell of A7. On a small model the two agree prompt
  by prompt, with a largest difference of 2×10⁻⁶.
- A8 runs on RTX A4500 GPUs and A7 on RTX 6000 Ada GPUs; the difference between them is reported as a cross-hardware
  check.

## Results (2026-11-30, added afterwards; the registered content above is unchanged)

Run on 8× RTX A4500; all five families ok.

1. Failed. In all three primary families steering beats temperature significantly (Holm p = 2.5×10⁻⁷, 0.003, 0.003),
   but on the confirmation tasks the valid mass of the steering operating point falls outside the tolerance in every
   family (by 5.2, 2.2, and 2.7 points).
2. Failed. Min-p with temperature ties with steering (OLMo 2 7B) or beats it (Tülu 3 and Qwen2.5; paired differences
   of −0.15 and −0.32 nats).
3. Held. Random directions do not raise log N1.
4. Failed, but every method costs less than 0.07 nats on the single-answer questions.
5. Largely held. In the chat format steering has an advantage only in Qwen2.5.

Amendment A8.1 (after the results were seen): a prompt on which min-p removes every valid first token counts as
log N1 = 0; dropping such prompts instead does not change the conclusions.
