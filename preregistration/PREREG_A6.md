# Amendment A6: bounded-budget patching (registered 2026-11-27, before any budget run)

Design: internal design document (bounded patching). Code: src/p0/budget.py, scripts/run_budget.py,
scripts/analyze_budget.py, configs (budget section). Results of the unbounded screens (A4) were known when this was
written; no budget intervention had been run on any real model.

1. Models and format. Final checkpoints of OLMo 2 1B, OLMo 2 7B, Olmo 3 7B Instruct, Tülu 3 8B, Qwen2.5 7B; completion
   format. The chat format may be run and reported, but is not judged.
2. Split. Discovery: the six phase-0 tier-2 knowledge tasks. Held-out: the eight held-out tier-2 tasks, 20 instances
   per task, prompts with a first-token gap above 0.1 nats. All choices are made on the discovery tasks only.
3. Budgets, at the decision position.
   - Subspace, k in {1, 2, 4, 8, 16}, every layer: top-k right singular vectors of the uncentred base-minus-post
     residual differences (discovery). (b) copy: h + P(h_base - h); (a) base-free steering: h + P mu.
   - Components, m in {1, 2, 4, 8, 16, 32}: attention-head contributions and MLP outputs, ranked by single-component
     recovery on the discovery tasks (components whose valid-mass change stays within the tolerance first);
     the top m are copied from the base model.
4. Controls. Copy: mean over 10 random subspaces (Haar) of the same dimension, or 10 random component sets with the
   same layer and type distribution; and the other-task donor (A4). Steering: 10 random directions of the same norm.
5. Criterion. Recovery >= 0.5 and valid-mass change >= -2 points on the held-out prompts, and one-sided sign-flip
   tests (10^6 flips) against both controls, Holm-corrected over all cells of one screen, p < 0.01.
   Hidden at budget b: some cell with budget <= b meets it; minimal k and m are reported. Erased (at the limits
   k = 16, m = 32): no cell meets it. Sensitivity: recovery 0.3 and 0.7, tolerance 1 and 5 points.
6. Weight-share split (completion format). I1: final-norm scale and the 10 entropy-neuron candidates of the last
   layer (lowest 10% LogitVar, largest output norm) set to the base model's values. I2: the minimal component set
   chosen on the discovery tasks (m = 32 if none meets the criterion there). Shapley values of I1 and I2 in units of
   the gap; residual = 1 - both, an upper bound on what bounded interventions cannot recover. Hierarchical bootstrap
   (10,000) intervals.
7. Diagnostic, not judged: the readout swap (post residual through the base readout and the reverse).
8. Predictions, written before the runs: OLMo 2 7B and Qwen2.5 recoverable with k <= 8 and m <= 16; Tülu 3 possibly
   recoverable with a larger budget; Olmo 3 not recoverable by subspaces, partly by components; the readout swap
   recovers much of the Olmo 3 gap; the I1 share is small.
