<div align="center">

# Hidden in Plain Sight

### Post-Training Hides Alternative Answers Behind a Wider Margin

*Code, pre-registrations, per-prompt results, and the paper source for an anonymous submission.*

<https://anonymous.4open.science/r/plainsight>

<br>

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗%20Transformers-5.x-FFD21E)
![Models](https://img.shields.io/badge/models-8%20families%20·%2036%20checkpoints-0D366B)
![Pre-registered](https://img.shields.io/badge/pre--registered-41%20predictions-1C5CAB)
![Figures](https://img.shields.io/badge/figures%20reproduced-44%2F44%20pixel--identical-2E7D32)
![Tests](https://img.shields.io/badge/tests-154%20passed-2E7D32)
![License](https://img.shields.io/badge/code-MIT-lightgrey)
![Data](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey)

<br>

<img src="assets/readme/teaser.png" width="94%" alt="Post-training widens the margin between answers more than it removes them">

</div>

<br>

> **TL;DR.** Ask a post-trained language model for one member of a set and it repeats a few answers. On closed
> answer sets we compute the probability of *every* valid answer exactly, in eight model families and 36 checkpoints
> of their training pipelines. The narrowing is written into the weights, not the chat format. Yet the alternatives
> survive: post-training keeps their order and pushes them further below the preferred answer. One residual
> direction, learned on *other* tasks, restores a quarter to two thirds of the lost diversity; and a plain min-p
> sampler, whose band spans that margin, returns as much. **The alternatives are hidden, not erased, and they are
> hidden in plain sight.**

---

## Contents

- [Findings at a glance](#-findings-at-a-glance)
- [What is in this repository](#-what-is-in-this-repository)
- [Quick start: reproduce every figure and table (CPU, ~4 min)](#-quick-start-reproduce-every-figure-and-table)
- [Full reproduction from the model weights (GPU)](#-full-reproduction-from-the-model-weights)
- [The study, stage by stage](#-the-study-stage-by-stage)
- [Results directory guide](#-results-directory-guide)
- [Pre-registration and amendments](#-pre-registration-and-amendments)
- [Hardware, software, and determinism](#-hardware-software-and-determinism)
- [Models and licenses](#-models-and-licenses)

---

## ✦ Findings at a glance

<table>
<tr><td width="33%" valign="top">

**① The gap is written into the weights.**
Crossing base and post-trained weights with completion and chat formats splits the diversity gap exactly into a
format share and a weight share. The chat format explains **at most about a third** in any family (largest:
34 %); the rest arises during supervised fine-tuning or preference optimization, depending on the recipe.

</td><td width="33%" valign="top">

**② The alternatives are hidden, not erased.**
Post-training keeps their order (Kendall τ **0.63 – 0.79**) and moves them **2–3× further** below the preferred
answer. One direction of the residual stream, learned on six other tasks, restores **27 – 64 %** of the gap on 28
new tasks in six families, where random directions of the same norm restore none.

</td><td width="33%" valign="top">

**③ They are hidden in plain sight.**
Min-p keeps a band of *T* log(1/*m*) nats below the top token. Tuned on held-out tasks, its band (4.8 – 6.4 nats)
spans the margin (2.6 – 3.4 nats) and takes **72 – 81 %** of the alternatives back in: it returns as much diversity
as the internal edit, also in complete sampled answers.

</td></tr>
</table>

<div align="center">
<img src="assets/readme/framework.png" width="92%" alt="One exact measurement serves three questions">
</div>

| | OLMo 2 7B | Tülu 3 8B | Qwen2.5 7B |
|---|:---:|:---:|:---:|
| Margin *D* of the alternatives, base → post (nats) | 1.28 → 3.38 | 1.20 → 2.63 | 1.33 → 3.07 |
| Gap recovered by the one steering direction (α = 1, 28 new tasks) | 55 % | 46 % | 44 % |
| Gain in log *N*₁ at the operating points: steering / temperature / **min-p** | +0.52 / +0.20 / **+0.53** | +0.28 / +0.20 / **+0.43** | +0.32 / +0.17 / **+0.65** |
| Same, at a common loss of two points of valid mass | +0.33 / +0.14 / +0.31 | +0.27 / +0.19 / **+0.35** | +0.27 / +0.31 / **+0.65** |
| Share of the sampled-diversity gap returned in 50 complete answers: steering / temperature / **min-p** | 69 / 24 / **71 %** | 48 / 30 / **79 %** | 50 / 23 / **105 %** |

What does **not** hold is reported with equal weight in the paper: no family meets the full registered criterion
for steering (each loses 2.0 – 3.3 points of valid mass, falls short of half of the gap, or both); min-p also exceeds
the two-point tolerance in two families; in Olmo 3 and OLMo 2 1B no bounded edit recovers half of the gap, so there
we cannot tell hidden from erased. Of **41 registered predictions, 13 held, 10 held in part, and 18 failed**, each
listed with its outcome in Appendix O.

---

## ✦ What is in this repository

```
plainsight/
├── paper.pdf                    the paper (8 pages + appendices A–R)
├── paper/                       its LaTeX source; every number is a macro generated from results/
│   ├── tables/                  generated tables and macros (do not edit; see reproduce/)
│   ├── figures/                 the 44 figures (vector PDF)
│   └── ledger/                  the provenance of every figure
├── src/p0/                      the library
│   ├── tasks.py, data_lists.py, data_a7.py   tasks and closed answer sets
│   ├── prompts.py               completion, chat, and answer-cue formats
│   ├── scoring.py               exact answer probabilities by teacher forcing, decision position, logit lens
│   ├── metrics.py               Hill numbers, valid mass, 2×2 Shapley split, affine fit
│   ├── patching.py, budget.py   residual copying, steering, bounded budgets, controls
│   ├── cluster.py               task-level tests (the registered unit of inference)
│   ├── models.py                pinned checkpoints, lineage and vocabulary checks
│   └── viz.py, figures.py       the figures, with an automatic layout audit
├── scripts/                     run_*.py (GPU jobs and queues), analyze_*.py (CPU), make_*.py (tables, figures)
├── configs/                     one YAML per stage; every checkpoint pinned to a commit hash
├── data/                        generic text for A14
├── tests/                       154 tests: units, tiny-model end-to-end runs, figure layout, archived outputs
├── preregistration/             the registered designs and predictions (A6–A15, H2), with results appended
├── results/                     every archived result the paper is generated from (≈ 210 MB)
├── reproduce/                   regenerate and verify all figures and tables
└── assets/                      Fira Sans (SIL OFL) for the figures; README images
```

---

## ✦ Quick start: reproduce every figure and table

No GPU, no model weights. This regenerates all 44 figures, all generated tables, and all number macros of the
paper from `results/`, then checks them against `paper/`: figures pixel by pixel at 100 dpi, tables byte by byte.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

bash reproduce/regenerate_paper_outputs.sh
```

Expected output (about 4 minutes on one CPU core):

```
44 figures compared, 44 identical
{}
75 tables compared, 0 differ
```

The script writes only to `/tmp/regen` and never touches `paper/`. Figures 1 and 2 need the Qwen2.5 7B tokenizer, and
the table of invalid tokens (Appendix L) the tokenizers of four final checkpoints; they are fetched once from the
Hugging Face Hub. To stay offline, point `TOK` at a local copy of the first and `META` at a directory with local copies
of the others (`<META>/<repository name>`):
`TOK=/path/to/Qwen2.5-7B META=/path/to/tokenizers bash reproduce/regenerate_paper_outputs.sh`.

Then build the paper and run the tests:

```bash
cd paper && latexmk -pdf main.tex && cd ..                   # → paper/main.pdf, identical in content to paper.pdf
python -m pytest -q tests                                     # 154 passed, 2 skipped (≈ 3 min, CPU)
python reproduce/appendix_toc_check.py paper                  # the clickable appendix contents match the sections
```

The two skipped tests compare against real tokenizer files; set `P0_HF_META=/path/to/tokenizers` to run them.

---

## ✦ Full reproduction from the model weights

All runs read checkpoints pinned to a commit (`configs/*.yaml`, `family@sha`) and verify every weight file against
the SHA-256 recorded by the Hub. Every queue skips jobs whose outputs exist, so it can be restarted after an
interruption, and writes to its own `results_<stage>/` directory next to `results/` (which it never modifies).

```bash
# 0. environment checks (no GPU): CUDA, tokenizers, rendered prompts, terminators, vocabulary gates
python scripts/check_setup.py --config configs/phase1_pinned.yaml

# 1. download every pinned checkpoint once, under a watchdog, and verify sha256
python scripts/prefetch.py --config configs/phase1_pinned.yaml
export HF_HUB_OFFLINE=1
```

Then run the stages in order (each command is a queue over GPUs and ends with its analysis on the CPU):

| # | Stage | Command | Writes |
|:-:|---|---|---|
| 1 | Pilot: OLMo 2 1B, Olmo 3 7B | `python scripts/run_phase0.py --config configs/phase0.yaml --gpus 0,1,2,3` | `results_pilot/` |
| 2 | Main study: 8 families, 36 checkpoints, 3 formats, weight interpolation | `python scripts/run_phase0.py --config configs/phase1_pinned.yaml --gpus 0,1,2,3` | `results_phase1/` |
| 3 | A6 bounded budgets (+ discovery directions) | `python scripts/run_budget_all.py --config configs/phase1_pinned.yaml --gpus 0,1,2,3` | `results_phase1/budget` |
| 3b | A6 with the task sets swapped | `python scripts/run_budget_all.py --config configs/phase2_swap.yaml --gpus 0,1,2,3` | `results_phase2_swap/` |
| 4 | Task as the unit (amendment) | `python scripts/cluster_reanalysis.py --config configs/phase1_pinned.yaml` | `results_phase1/analysis_cluster` |
| 5 | A7 confirmation on 28 new tasks | `python scripts/run_a7_all.py --config configs/a7.yaml --gpus 0,1,2,3` | `results_a7/` |
| 6 | A8 decoding: steering vs temperature vs min-p | `python scripts/run_pareto_all.py --config configs/pareto.yaml --gpus 0,1,2` | `results_pareto/` |
| 7 | A9 three more families | `python scripts/run_scale_all.py --config configs/scale.yaml --gpus 0,1,2,3` | `results_scale/` |
| 8 | A10 ranks over the full vocabulary | `python scripts/run_rank_all.py --config configs/rank.yaml --gpus 0,1,2` | `results_rank/` |
| 9 | A11 50 complete answers per prompt | `python scripts/run_gen_all.py --config configs/gen.yaml --gpus 0,1,2,3` (add `--context chat` for the chat format) | `results_gen/` |
| 10 | A12 margin under steering and along pipelines | `python scripts/run_margin_all.py --config configs/margin.yaml --gpus 0,1,2,3` | `results_margin/` |
| 11 | A13–A14 top-p / top-k, generic direction | `python scripts/run_robust_all.py --config configs/robust.yaml --stages a13,a14 --gpus 0,1,2,3` | `results_robust/` |
| 12 | A15 other completion formats | `python scripts/run_robust_all.py --config configs/robust.yaml --stages a15 --gpus 0,1,2,3` | `results_robust/` |
| 13 | H2a other languages (Spanish, French, Chinese) | `python scripts/run_h2a_all.py --config configs/phase1_pinned.yaml --gpus 0,1,2,3` | `results_phase1/scores_h2` |
| 14 | H2b assistant-mode direction, H2c prefix invariance | `python scripts/run_h2bc_all.py --config configs/phase1_pinned.yaml --gpus 0,1` | `results_phase1/h2` |

<details>
<summary><b>Notes for running the queues</b></summary>

- **GPU memory.** `--min_free_mib` starts a job only on a GPU with that much free memory; `--max_gpus` caps how many
  run at once. 7B–9B models fit on 20 GB per model; patching and steering place the base and the post-trained model
  on two GPUs (or one 48 GB GPU). OLMo 2 13B uses two GPUs per model and OLMo 2 32B four (`families.<f>.gpus`).
- **GPU indices or UUIDs.** `--gpus` accepts either; use UUIDs on machines where a faulty GPU shifts CUDA's numbering.
- **Cross-GPU copies** go through host memory. On one of our machines direct peer-to-peer copies corrupted data
  silently; every two-GPU job records a check of both paths (`*_p2p_selftest.json`).
- **Answer sets in other languages (H2a)** were resolved from Wikidata labels: `scripts/fetch_wikidata_labels.py`
  (needs internet) writes the raw labels, and `scripts/resolve_wikidata.py` (offline) chooses the surface forms. The
  archived labels are in `results/h2a_answer_sets/`.
- **Analysis only.** Every queue accepts `--skip_analysis`; each analysis can be rerun alone, e.g.
  `python scripts/analyze_pareto.py --config configs/pareto.yaml`. With the archived per-prompt rows in place, the
  analyses reproduce every interval and *p*-value exactly (seeded resampling).
- **Rebuilding the paper from fresh runs.** Point `reproduce/regenerate_paper_outputs.sh` at your `results_*`
  directories, or copy them over the matching folders of `results/` (see the guide below).

</details>

**Compute.** The main study took 41.5 GPU hours (21.2 h of job time); one 7B–9B checkpoint in one format takes
6–14 min on an RTX A4500. A8 takes 16–20 min per 7B family on one RTX A4500, and A9 85 min for OLMo 2 32B on RTX
6000 Ada GPUs; Appendix P lists further runtimes.

---

## ✦ The study, stage by stage

The study grew in registered stages. Each stage was written down, with its predictions and the revision of the text
each outcome would call for, **before** it was run; amendments made after data were seen are listed with their
reasons in Appendix O and kept next to the registered analysis.

| Stage | Question | Registered | Result in the paper | Archived results |
|---|---|---|---|---|
| Pilot | Does the gap exist, can the 2×2 split be estimated, can patching localize it? | config + criteria C1–C3 | App. F, G | `pilot*` |
| Main study | Where does the gap arise, in eight families and every released stage? | before any scoring | §3, Fig. 3, App. C, F | `main*`, `n2_measure` |
| A1–A5 | Answer-cue format, layer screens, held-out tasks, Shapley criterion | amendments | App. O | `main`, `pilot` |
| A6 | Do bounded edits (one direction, few dimensions or components) suffice? | `PREREG_A6.md` | §4, App. G | `a6_budget*` |
| Cluster | Tests with the task, not the prompt, as the unit | amendment | §2, App. O | `cluster_amendment` |
| A7 | Confirmation on 28 new tasks, one layer fixed per family | `PREREG_A7.md` | §4, Fig. 4 | `a7_confirmation` |
| A8 | Steering vs temperature vs min-p at matched validity | `PREREG_A8.md` | §5, Fig. 5, App. L | `a8_decoding` |
| A9 | The steering direction in OLMo 2 13B, 32B, Gemma 2 | `PREREG_A9.md` | §4, Fig. 4 | `a9_scale` |
| A10 | Order, margin, and separability over the full vocabulary | `PREREG_A10.md` | §4, §5, Fig. 1 | `a10_rank` |
| A11 | Does the ordering hold for 50 complete sampled answers? | `PREREG_A11.md` | §5, App. L | `a11_generation*` |
| A12 | The margin under steering and along the pipelines | exploratory, `EXPLORATORY_A12.md` | §3, §4, Fig. 4c | `a12_margin` |
| A13 | Top-p and top-k | `PREREG_A13_A15.md` | §5, App. M | `robustness/trunc` |
| A14 | A direction learned on generic text | `PREREG_A13_A15.md` | §4, App. M | `robustness/generic` |
| A15 | Other completion formats (0, 1, 5, other demonstrations) | `PREREG_A13_A15.md` | §3, App. M | `robustness/shots` |
| H2a | Is the gap tied to the surface form? (other languages) | `PREREG_H2.md` | §4, App. J | `h2a_*` |
| H2b | An assistant-mode direction? | `PREREG_H2.md` | §4, App. J | `h2bc` |
| H2c | A misreading of the request? (preceding samples) | `PREREG_H2.md` | §4, App. J | `h2bc`, `h2c_rerun` |

---

## ✦ Results directory guide

Everything the paper reports is generated from these files; `paper/ledger/figures.md` maps each figure to its
generator and data. Raw per-prompt rows are gzipped JSON lines; summaries are JSON.

| Folder | Contents |
|---|---|
| `pilot/` | pilot analysis summaries (chat and answer-cue formats), cross-GPU copy self-tests |
| `pilot_lineage/`, `pilot_patching_diag/` | weight-lineage and patching diagnostics of the pilot checkpoints |
| `main/` | **main-study analysis** (`analysis/summary.json`: every statistic with its interval), answer-cue analysis, row-level weight diagnostics |
| `main_meta/` | checkpoint manifest, prompt formats, tokenization batteries (88,887 answer sequences per family, zero failures) |
| `main_diagnostics/`, `main_interim_olmo2/` | lineage of all 36 checkpoints; interim OLMo 2 analysis |
| `n2_measure/` | the decomposition under the order-2 Hill number |
| `a6_budget/`, `a6_budget_swap/` | bounded-budget screens, corrected component control (A6.1), swapped task sets |
| `cluster_amendment/` | task-level re-analysis of A4, A6, and H2a |
| `a7_confirmation/` | per-prompt rows (`a7/*.jsonl.gz`) and summary on the 28 confirmation tasks |
| `a8_decoding/` | every grid point of every method, per prompt; operating points and tests (`analysis_pareto/summary_pareto.json`) |
| `a9_scale/` | discovery bases (`*__basis.pt`), held-out screens, confirmation rows of the three further families |
| `a10_rank/` | full-vocabulary ranks of every valid first token, the top token, and the top invalid token, per prompt |
| `a11_generation/`, `a11_generation_chat/` | 50 sampled answers per prompt and method, and their analysis |
| `a12_margin/` | the margin under steering and at every intermediate checkpoint |
| `robustness/` | A13 (`trunc/`), A14 (`generic/`, with the registered directions `v` and the generic ones `v_g` in `*__generic_dirs.pt`), A15 (`shots/`), and their analyses |
| `h2a_answer_sets/` | Wikidata labels and the resolved answer sets in Spanish, French, and Chinese |
| `h2a_languages/`, `h2a_languages_raw/`, `h2a_extension/` | H2a scores and analyses (registered and task-level), and the exploratory extension |
| `h2bc/`, `h2c_rerun/` | H2b and H2c rows, probes, and analyses (the H2c rerun is the one reported) |

`results/SHA256SUMS` lists a checksum for every file (`cd results && sha256sum -c SHA256SUMS`).

Every job also writes a `*_tokcheck*.json`: the vocabulary gate that compares each checkpoint's tokenizer with the
family's and stops the job if any token id used means something else. The `srvA`, `srvB`, and `srvC` in some file
names are the three machines (see below).

<details>
<summary><b>Row formats</b></summary>

- **Scores (A7, A8, A9, A12, A13–A15):** `uid`, `task`, `tier`, `template_id`, `set`, `context`, then the unedited
  base and post-trained distributions (`base`, `post_clean`: log *N*₁ and valid mass over valid first tokens) and one
  entry per intervention cell (`cells`: steering strength or sampler setting → log *N*₁, valid mass, and controls).
- **Ranks (A10):** `ft_ids`, `valid_lp`, `valid_rank` (log-probability and rank of every valid first token over the
  full vocabulary), `top`, `inv` (top token and top invalid token with its rank), `n_inv_above_k`.
- **Samples (A11):** per prompt and method, the sampled continuations with their validity and the entity they name.

</details>

---

## ✦ Pre-registration and amendments

`preregistration/` holds the registered documents of A6–A15 and H2, each with its date, design, test, criterion, and
predictions; results were appended afterwards under a separate heading, leaving the registered text unchanged. Details
that identify people or machines were removed for this release.
`H2A_ZH_BACKTRANSLATION.md` was added after the H2a runs (it replaces a registered review that was not made). The pilot criteria (C1–C3) and every amendment (A1–A15,
"cluster", A6.1, A8.1, A11.1, …) with its reason and status are in Appendix O of the paper, together with two ledger
tables of all 41 registered predictions and their outcomes, computed by `scripts/make_ledger.py` from the same
summaries as the tables.

**Statistics.** Intervals are 95 % hierarchical bootstrap intervals (tasks, then prompts within tasks; 10,000
resamples). From the "cluster" amendment on, tests take the task as the unit: one-sided *t*-tests of task means
against the control (degrees of freedom: tasks − 1), with Holm's correction over the families or layers named in
the registration. The registered per-prompt tests are still reported.

---

## ✦ Hardware, software, and determinism

| Machine | GPUs | Used for |
|---|---|---|
| `srvA` | 8 × NVIDIA RTX A4500 (20 GB) | pilot, main study, A6, A8, A10, A12, H2a, A11 (OLMo 2 7B) |
| `srvB` | NVIDIA RTX A6000 (48 GB) | H2b, H2c, A11 chat format, A15 |
| `srvC` | 8 × NVIDIA RTX 6000 Ada (48 GB) | A7, A9, A11, A13, A14, H2a extension |

- **Experiments:** Python 3.11, PyTorch 2.7.1 (CUDA 11.8), Transformers 5.24; models in bfloat16 (Appendix P).
- **Analysis and figures** (this README's checks): Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, tokenizers 0.23.
- **Determinism.** Every configuration fixes the seed to 13; the bootstrap, permutation tests, random control
  directions, and the A11 sampler draw from generators derived from it. Exact scoring uses no sampling. Within one
  experiment every family stays on one kind of GPU. Across GPU types the English scores agree to < 0.01 in every mean
  (lowest per-prompt correlation of log *N*₁: 0.99908, 30 checkpoint-format combinations).
- **Pinned models.** `configs/phase1_pinned.yaml` lists every repository with its commit; lineage was verified on the
  raw weights (`scripts/check_lineage.py`; Appendix C).

---

## ✦ Models and licenses

- **Code:** MIT (`LICENSE`). **Results and generated figures/tables:** CC BY 4.0 (`LICENSE-DATA`).
  **Fonts:** Fira Sans, SIL Open Font License (`assets/fonts/OFL.txt`).
- **Models** are not redistributed. They are public releases used within their terms: OLMo 2 and Olmo 3 (Apache 2.0),
  Qwen2.5 (Apache 2.0), Tülu 3 and Llama 3.1 (Llama 3.1 Community License), Gemma 2 (Gemma Terms of Use).
- **Tasks.** The tier-1 sampling tasks follow published task designs (the instructions and prefixes of one set are
  quoted from its paper; see Appendix B). All other tasks, templates, and answer lists were written from public
  reference lists and contain no personal data.

<div align="center">
<br>
<img src="assets/readme/sowhat.png" width="90%" alt="Min-p restores at least as much diversity as steering, and its band spans the margin">
<br><br>
<sub>This repository is anonymized for double-blind review.</sub>
</div>
