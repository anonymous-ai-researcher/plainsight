# A10: Where the valid answers stand in the ranking of the full vocabulary

Registered 2026-11-30 (UTC), before any A10 run. Configuration: `configs/rank.yaml` (identical to `configs/a7.yaml`
except for `results_dir` and the `rank` section). Code: `scripts/run_rank.py`, `scripts/run_rank_all.py`,
`scripts/analyze_rank.py`.

## Question

A8 found that truncating with min-p and then raising the temperature recovers most of the gap. We inferred that after
post-training the valid alternatives that the base model considers likely still rank above every invalid
continuation, and that post-training only widens the distance between the preferred answer and the alternatives
("hidden in plain sight"). This inference rests on the effect of a decoding method and is indirect. A10 measures the
ranking itself.

## Design

- **Models**: eight families, base and main post-trained checkpoint. Forward passes only; the models are not changed.
  All runs on 8× RTX A4500; 13B, Gemma 2 9B, and 32B are split across GPUs as in each family's configuration.
- **Prompt sets**: the 28 confirmation tasks of A7 (560 prompts, primary); tier-1 sampling tasks (371 prompts,
  reported).
- **Formats**: completion (primary), plain chat (reported).
- **Recorded per prompt** (log-probabilities over the full vocabulary at the decision position):
  - the log-probability and rank of every valid first token;
  - the most likely token;
  - the most likely invalid token and its rank;
  - the number of invalid tokens ranked above the k-th valid token.
- **Alternatives A**: the valid first tokens with at least 2% of the total valid first-token probability under the base
  model. Prompts with fewer than 2 are excluded.
- **Measures per prompt and checkpoint**:
  - **coverage**: the share of A ranked above every invalid token;
  - **invalid count**: the number of invalid tokens ranked above each alternative, median;
  - **margin**: the mean log-probability difference between the most likely valid token and the alternatives in A
    (nats);
  - **separability**: the smallest log-probability in A minus that of the most likely invalid token; when it is
    positive, some min-p threshold keeps every alternative and removes every invalid token;
  - **Kendall τ**: the rank correlation of base and post-trained log-probabilities over A.
- **Statistics**: task means with task-resampling intervals; paired post-minus-base differences with a task-level
  one-sided t-test.

## Predictions (registered; primary families OLMo 2 7B, Tülu 3, Qwen2.5, Olmo 3; completion format; confirmation tasks)

1. The mean coverage of the post-trained model is at least 0.9.
2. The margin grows from base to post-trained (task-level t-test, Holm over the four primary families, p < 0.01).
3. The share of separable prompts is not more than 5 points lower after post-training than in the base model.
4. The mean Kendall τ is at least 0.5 (post-training keeps the base model's order of the alternatives).

The other three families (OLMo 2 13B, 32B, Gemma 2), OLMo 2 1B, the chat format, and tier 1 are reported, not judged.

## How these predictions bear on earlier results

- If predictions 1 to 3 hold, the success of min-p comes from the preserved ranking, and the reading of Section 5 is
  directly supported.
- If prediction 1 or 3 fails (post-training pushes alternatives below invalid tokens), the effect of min-p has another
  source and the reading of Section 5 must change.
- Prediction 4 separates two cases: post-training sharpens while keeping the order, or it reorders the alternatives.
  The affine fit of the main study (slope γ > 1, R² 0.32 to 0.73) points to the former but explains only part of the
  change.

## Results (2026-11-30, added afterwards; the registered content above is unchanged)

Run on 8× RTX A4500; all 16 jobs ok; analysis ok.

Primary families, completion format, confirmation tasks:

| Family | Coverage (base → post) | Margin (nats) | Separable (%) | τ |
|---|---|---|---|---|
| OLMo 2 7B | 0.81 → 0.67 | 1.28 → 3.38 | 67 → 30 | 0.65 |
| Tülu 3 | 0.80 → 0.77 | 1.20 → 2.63 | 60 → 53 | 0.74 |
| Qwen2.5 | 0.89 → 0.85 | 1.33 → 3.07 | 82 → 68 | 0.79 |
| Olmo 3 | 0.83 → 0.63 | 1.41 → 3.36 | 70 → 34 | 0.63 |

Against the predictions:
1. Failed. The coverage of the post-trained models is 0.63 to 0.85; even the base models reach only 0.78 to 0.89,
   because the openings of longer replies (" The", " A") compete with the answers.
2. Held. The margin grows in all four primary families, Holm p ≤ 6×10⁻⁹.
3. Failed. The share of separable prompts falls by 7 to 36 points.
4. Held. τ lies between 0.63 and 0.79.

Among the other families Gemma 2 is the most extreme (separable prompts fall from 61% to 4%); OLMo 2 13B and 32B show
the smallest growth of the margin, and their share of separable prompts barely changes.

Reading: post-training keeps most alternatives in their original order but moves them further below the preferred
answer, and it moves a small part of them below invalid continuations, mostly openings of longer replies and near
misses (for example, a city where a region was asked). The validity cost of min-p follows the fall in separable
prompts: large in OLMo 2 7B and Olmo 3, small in Qwen2.5.
