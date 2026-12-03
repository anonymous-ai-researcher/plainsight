# A9: The one-dimensional steering direction in three further families

Registered 2026-11-30 (UTC), before any A9 run. Configuration: `configs/scale.yaml` (identical to `configs/a7.yaml`
except for `results_dir` and the `scale` section). Code: `scripts/run_scale.py`, `scripts/run_scale_all.py`,
`scripts/analyze_scale.py`.

## Question

A6 and A7 cover five families (OLMo 2 1B and 7B, Olmo 3 7B, Tülu 3 8B, Qwen2.5 7B). The main study has three more:
OLMo 2 13B, OLMo 2 32B, and Gemma 2 9B. In these three families, is about half of the gap also carried by one
direction shared across tasks, and is that confirmed on the 28 new tasks?

## Design

Every step is that of A6 and A7, restricted to steering with k = 1; no subspace copy and no components.

1. **Discovery**: on the 6 pilot knowledge tasks (20 prompts per task, only prompts with a gap above 0.1 nats), the
   base-minus-post residual difference at every layer. `difference_basis` gives the first right singular vector u of
   the uncentred matrix and the mean μ, and v = (u·μ)u. On a small model this equals the vector of the A6 discovery
   file element by element (largest difference 2×10⁻⁸).
2. **Held-out screen**: on the 8 held-out tasks of A6, at every layer, two interventions: steering with v, and
   steering with 10 random directions of the norm of v.
   - Recovery and valid-mass change per layer are reported.
   - A task-level t-test against the random directions, with Holm's correction over the 32 to 64 layers, is reported.
   - The A6 criterion (task as the unit) is judged.
3. **Layer choice**: on the held-out tasks, the layer with the largest recovery whose valid-mass change is within the
   tolerance of 2 points; this is the rule by which A7 chose the steering layer.
4. **Confirmation**: on the 28 confirmation tasks of A7, steering with v at the chosen layer, against 10 random
   directions of the same norm.
   - Measures: recovery with a task-resampling interval; valid-mass change.
   - Test: a task-level t-test against the random directions, Holm over the three families.
   - Criterion: the A7 criterion (recovery ≥ 0.5, valid-mass change ≥ −2 points, Holm p < 0.01).
5. **Hardware**: all runs on 8× RTX 6000 Ada (48 GB).
   - 13B and Gemma 2: the post-trained and the base model on one GPU each.
   - 32B: each model split over two GPUs.

## Predictions (registered)

1. In all three families the paired test against random directions passes on the confirmation tasks.
2. The recovery lies between 0.3 and 0.6.
3. No prediction on whether the full A7 criterion is met; in A7 the same criterion was close to its threshold only in
   the valid mass of OLMo 2 7B and the recovery of Qwen2.5.
4. The gap of OLMo 2 32B is small (0.44 nats on tier 1 in the main study). If fewer than 100 confirmation prompts have
   a gap above 0.1 nats, the result is reported and not judged.
