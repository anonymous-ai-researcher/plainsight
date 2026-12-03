# Figure provenance

Every figure of the paper is regenerated from archived experiment outputs by `reproduce/regenerate_paper_outputs.sh` and compared
pixel by pixel (100 dpi) with the file in `paper/figures`: 44 of 44 identical. The same run regenerates the tables and
macros of these experiments, which are byte-identical to `paper/tables`.

| Figure file(s) | Generator | Data (results unless noted) |
|---|---|---|
| teaser (Fig. 1) | scripts/make_teaser.py, figures.fig_teaser | A10 rows of Qwen2.5 7B (prompt knowledge/central_american_countries/t0) and summary_rank.json, a10_rank |
| framework (Fig. 2) | scripts/make_framework_fig.py, figures.fig_framework | main/analysis/summary.json (four cells); A10 rows of Qwen2.5 7B (prompt .../t9); A8 operating point T=4, m=0.2 |
| main_families (Fig. 3), main_dose, main_patch, mdecomp_* (8), mpatch_* (5), mtemp_olmo3, maffine_olmo3, mlens_olmo3, mlens_olmo2_7b | figures.render_all, fig_families, fig_dose, fig_patch_families | main/analysis/summary.json |
| what (Fig. 4) | scripts/make_what_fig.py, figures.fig_what | a7_confirmation (rows and summary_a7.json), a9_scale, summary_rank.json, a12_margin/analysis_margin/summary_margin.json |
| sowhat (Fig. 5) | figures.fig_pareto(band=..., height=1.93) | a8_decoding/.../summary_pareto.json; paper/tables/band.json (scripts/make_band_outputs.py from the A10 rows) |
| pareto_all_base, pareto_all_chat | scripts/make_a8_outputs.py | a8_decoding/.../summary_pareto.json |
| decomp_olmo3_chat, decomp_olmo2_chat, decomp_olmo3_cue, patch_olmo3_final_fs, patch_olmo3_final_chat, patch_olmo2_final_fs | figures.render_all | pilot/summary_chat_deterministic.json, summary_chat_cue_deterministic.json (pilot) |
| rows_layer0 | figures.fig_rows | main/diagnostics/rows_{olmo2_1b, olmo2_7b, olmo2_13b, olmo3_7b}.json |
| budget, budget_swap | figures.fig_budget, fig_budget_swap | a6_budget/summary_budget_chat5.json, a6_budget_swap/summary_budget_swap.json |
| a7 | scripts/make_a7_outputs.py | a7_confirmation, a9_scale |
| h2c_probe | scripts/make_h2bc_outputs.py | h2c_rerun/results_phase1 |
| h2a, h2a_ext | scripts/make_h2a_outputs.py, make_h2a_ext_outputs.py | h2a_languages/results_phase1, h2a_extension/analysis_cluster |
| a11, a11_chat | scripts/make_a11_outputs.py | a11_generation/results_gen, a11_generation_chat |
| trunc, trunc_chat | scripts/make_robust_outputs.py, figures.fig_trunc | robustness/analysis_trunc/summary_trunc.json |
| a12 | scripts/make_a12_outputs.py | a12_margin/analysis_margin/summary_margin.json |

