#!/bin/bash
# Regenerate every figure, table, and number macro of the paper from the archived results in results/ and compare
# them with paper/figures (pixel by pixel at 100 dpi) and paper/tables (byte by byte).
# Usage (from the repository root):  bash reproduce/regenerate_paper_outputs.sh
# Writes only to /tmp/regen (override with REGEN=...); the paper directory is never changed. CPU only, about 10 minutes.
# Tokenizers are fetched from the Hugging Face Hub once: Qwen2.5 7B for two figures (set TOK to a local copy to work
# offline) and those of four final checkpoints for the table of invalid tokens (set META to a directory that holds
# local copies under <META>/<repository name>).
set -e
PY=${PY:-python}; cd "$(dirname "$0")/.."; ROOT=$(pwd)
export MPLBACKEND=Agg
A="$ROOT/results"; R="$A"; SP=/tmp/regen/paper; TOK=${TOK:-Qwen/Qwen2.5-7B}
rm -rf /tmp/regen; mkdir -p $SP/figures /tmp/regen/a11s /tmp/regen/a11r /tmp/regen/a7 /tmp/regen/f; cp -r paper/tables $SP/tables
cp $A/a11_generation/results_gen/analysis_gen/*.json $A/a11_generation_chat/analysis_gen/*.json /tmp/regen/a11s/
cp $A/a11_generation/results_gen/gen/*.jsonl.gz $A/a11_generation_chat/gen/*.jsonl.gz /tmp/regen/a11r/
cp $R/a7_confirmation/results_a7/analysis_a7/summary_a7.json /tmp/regen/a7/; ln -sfn $R/a7_confirmation/results_a7/a7 /tmp/regen/a7/raw
RANK=$R/a10_rank/results_rank; FINAL=$A/main/analysis/summary.json
$PY scripts/make_tables_main.py --paper $SP >/dev/null
$PY scripts/make_tables_budget.py --paper $SP >/dev/null
$PY scripts/make_a8_outputs.py --summary_dir $A/a8_decoding/results_pareto/analysis_pareto --paper $SP >/dev/null
$PY scripts/make_a7_outputs.py --results $R/a7_confirmation/results_a7 --paper $SP --scale $R/a9_scale/results_scale >/dev/null
$PY scripts/make_a12_outputs.py --summary $A/a12_margin/analysis_margin/summary_margin.json --config configs/margin.yaml --paper $SP >/dev/null
$PY scripts/make_a11_outputs.py --summary_dir /tmp/regen/a11s --raw_dir /tmp/regen/a11r --paper $SP >/dev/null
$PY scripts/make_h2a_outputs.py --cluster $A/h2a_languages/results_phase1/analysis_cluster/summary_cluster_h2a.json --registered $A/h2a_languages/results_phase1/analysis_h2/summary_h2a.json --paper $SP >/dev/null
$PY scripts/make_h2a_ext_outputs.py --cluster $A/h2a_extension/analysis_cluster/summary_cluster.json --paper $SP >/dev/null
$PY scripts/make_h2bc_outputs.py --summary $A/h2c_rerun/results_phase1/analysis_h2/summary_h2bc.json --paper $SP --raw_dir $A/h2c_rerun/results_phase1/h2 >/dev/null
$PY scripts/make_robust_outputs.py --trunc $A/robustness/analysis_trunc/summary_trunc.json --generic $A/robustness/analysis_generic/summary_generic.json --shots $A/robustness/analysis_shots/summary_shots.server.json --a8 $A/a8_decoding/results_pareto/analysis_pareto/summary_pareto.json --paper $SP >/dev/null 2>&1
$PY scripts/make_ledger.py --paper $SP >/dev/null
$PY scripts/make_invalid_outputs.py --rank $RANK ${META:+--meta $META} --paper $SP >/dev/null 2>&1
$PY scripts/make_framework_fig.py --rank $RANK --paper $SP --tokenizer $TOK --summary $FINAL --minp 4,0.2 >/dev/null
$PY scripts/make_teaser.py --rank $RANK --paper $SP --figs /tmp/regen/f --tokenizer $TOK >/dev/null
$PY scripts/make_what_fig.py --a7 /tmp/regen/a7 --a9 $R/a9_scale/results_scale --rank $RANK/analysis_rank/summary_rank.json --margin $A/a12_margin/analysis_margin/summary_margin.json --config configs/margin.yaml --paper $SP --figs /tmp/regen/f >/dev/null
$PY - <<'PYEOF' 2>&1 | grep -v -i warn
import json, sys, io, contextlib
sys.path.insert(0, 'src'); sys.path.insert(0, 'reproduce')
from pathlib import Path
from p0 import figures as F
from figcmp import compare
A = Path('results'); P = Path('paper/figures'); SP = Path('/tmp/regen/paper/figures'); T = Path('/tmp/regen')
S = json.load(open(A / 'main/analysis/summary.json'))
with contextlib.redirect_stdout(io.StringIO()):
    F.render_all(S, T / 'final'); F.fig_families(S, T / 'final'); F.fig_dose(S, T / 'final'); F.fig_patch_families(S, T / 'final')
    for tag, sm in (('chat', 'summary_chat_deterministic.json'), ('cue', 'summary_chat_cue_deterministic.json')):
        F.render_all(json.load(open(A / 'pilot' / sm)), T / f'pilot_{tag}')
    sb = json.load(open(A / 'a6_budget/summary_budget_chat5.json')); sw = json.load(open(A / 'a6_budget_swap/summary_budget_swap.json'))
    F.fig_budget(sb, T / 'misc'); F.fig_budget_swap(sb, sw, T / 'misc')
    D = A / 'main/diagnostics'
    F.fig_rows({f: json.load(open(D / f'rows_{f}.json')) for f in ['olmo2_1b', 'olmo2_7b', 'olmo2_13b', 'olmo3_7b']}, T / 'misc')
    F.fig_pareto(json.load(open(A / 'a8_decoding/results_pareto/analysis_pareto/summary_pareto.json')), T / 'misc',
                 ("olmo2_7b", "tulu3_8b", "qwen25_7b"), "base", name="fig_sowhat", band=json.load(open('paper/tables/band.json')), height=1.93)
fin, pc, pq, mi = T / 'final', T / 'pilot_chat', T / 'pilot_cue', T / 'misc'
M = {'main_families': fin / 'fig_families.pdf', 'main_dose': fin / 'fig_dose.pdf', 'main_patch': fin / 'fig_patch_families_base.pdf',
     'mtemp_olmo3': fin / 'fig_temperature_olmo3_7b.pdf', 'maffine_olmo3': fin / 'fig_affine_olmo3_7b.pdf',
     'mlens_olmo3': fin / 'fig_lens_olmo3_7b.pdf', 'mlens_olmo2_7b': fin / 'fig_lens_olmo2_7b.pdf',
     'decomp_olmo3_chat': pc / 'fig_decomposition_olmo3_7b.pdf', 'decomp_olmo2_chat': pc / 'fig_decomposition_olmo2_1b.pdf',
     'decomp_olmo3_cue': pq / 'fig_decomposition_olmo3_7b.pdf', 'patch_olmo3_final_fs': pc / 'fig_patching_olmo3_7b_instruct_final_base.pdf',
     'patch_olmo3_final_chat': pc / 'fig_patching_olmo3_7b_instruct_final_chat.pdf', 'patch_olmo2_final_fs': pc / 'fig_patching_olmo2_1b_final_base.pdf',
     'budget': mi / 'fig_budget.pdf', 'budget_swap': mi / 'fig_budget_swap.pdf', 'rows_layer0': mi / 'fig_rows_layer0.pdf', 'sowhat': mi / 'fig_sowhat.pdf'}
for f in ['olmo2_1b', 'olmo2_7b', 'olmo2_13b', 'olmo2_32b', 'olmo3_7b', 'tulu3_8b', 'qwen25_7b', 'gemma2_9b']:
    M[f'mdecomp_{f}'] = fin / f'fig_decomposition_{f}.pdf'
for f, post in [('olmo2_7b', 'final'), ('qwen25_7b', 'final'), ('tulu3_8b', 'final'), ('olmo2_1b', 'final'), ('olmo3_7b', 'instruct_final')]:
    M[f'mpatch_{f}'] = fin / f'fig_patching_{f}_{post}_base.pdf'
for k in ['a7', 'a12', 'pareto_all_base', 'pareto_all_chat', 'a11', 'a11_chat', 'h2a', 'h2a_ext', 'h2c_probe', 'framework', 'teaser', 'what', 'trunc', 'trunc_chat']:
    M[k] = SP / f'{k}.pdf'
res = {k: compare(P / f'{k}.pdf', v) for k, v in sorted(M.items())}
bad = {k: v for k, v in res.items() if v != 'identical'}
print(f"{len(res)} figures compared, {len(res) - len(bad)} identical"); print(bad)
json.dump(res, open('/tmp/regen/figure_compare.json', 'w'), indent=1)
PYEOF
cd $SP/tables; nd=0; for f in *; do cmp -s "$f" "$ROOT/paper/tables/$f" || { echo "TABLE DIFF $f"; nd=$((nd+1)); }; done
echo "$(ls | wc -l) tables compared, $nd differ"
