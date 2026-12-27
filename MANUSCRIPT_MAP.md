# Manuscript map

All output paths are relative to the folder passed to `reproduce.py --out`. The paper uses percentage points for changes and percentages for levels. S4 includes fractional rates. Check the units in the [data dictionary](DATA_DICTIONARY.md) before comparing rounded numbers. The two arms within one memory share test scores. Greedy and count-matched memories generally have different test scores.

| Item | Output paths and interpretation |
| --- | --- |
| Table 1 and Appendix A | `s5/identities.csv`, `history/query_lookup.csv`, `history/ranking_intervals.csv`, `history/S4_macro.csv`, and `history/S4_ratios.csv`. Use unique image identities. Group D belongs only to the earlier analysis. |
| Table 2 | `s5/curve.csv` using max, R at 0, R at 28 and E at 28. For AUROC average `s5/self_matching.csv` by method. |
| Table 3 | `s5/uncertainty.csv` and `diagnostics/alternate_interaction.csv`. Form paired contrasts before rounding. Equal weight goes to each of the ten groups. |
| Table 4 | `diagnostics/partition.csv`, `diagnostics/partition_detail.csv`, `diagnostics/partition_leave_one_group.csv`. Do not divide the contributions by their cell mass. Sum contributions for the total. |
| Table 5 | `diagnostics/direction_and_margin.csv` with subset All and tolerance 2. Columns same, hidden_loss, hidden_gain, hidden_both, large_either_given_same. The last divides pooled event probabilities. `diagnostics/conditional_group_diagnostics.csv` reports group resampling. |
| Table 6 | `s5/fixed_budget.csv` and budget contrasts in `s5/uncertainty.csv`. Compare small100 I with greedy10 E and equal7840 E. The E settings use the same 28 calibrators as the reserve control. |
| Table 7 and Appendix B | Design constants and seeds in src/layout.py, src/main_study.py, src/stats.py, src/directions.py and optional/engine.py. The intermediate permutation of 28 former calibrators preserves the S3 sequence. Its output is discarded. The stored patch indices determine the numerical replay. `diagnostics/q95_interactions.csv` checks the second-largest threshold. |
| Figures 1–6 | See [figure derivations](figures/README.md). All eight numerical tables can be reconstructed without original images. Figure 1(a) uses per-source patch-count matches. For Figure 2 use all 32 rows of `s5/max_source.csv` and the overall max interactions in `s5/interaction.csv`. The public archive is needed to show real seams and masks. |
| Sections 4.4 and 4.5 | `diagnostics/floor_settings.csv`, `diagnostics/rank_diagnostic.csv`, `diagnostics/role_summary.csv`, `diagnostics/era.csv`, `diagnostics/normal_leverage.csv`, `diagnostics/I_00_150.csv`. Holding out a candidate from calibration leaves the bank intact. |
| Appendix C | `diagnostics/visibility_summary.csv`, `diagnostics/coupling_bounds.csv`, `s5/conditional_stability.csv`. The coupling bounds preserve panel marginals and describe dependence sensitivity. |
| Section 4.8 and Appendix D | `similarity/scenarios.csv`, `similarity/bounds.csv`, `similarity/panels.csv`, `diagnostics/conflicts.csv`, `diagnostics/critical.csv`. Query omission never certifies physical independence. |

## Independent arithmetic checks

At the repository root, run `python -B optional/audit_anchors.py data/scores.zip` after installing the CPU dependencies. For each ordered pair of distinct banks, the target belongs to the first bank only and the anchors are all sources outside both banks. The script compares the strict fraction above the target for direct, excluded and outside scores. It averages within each target, across targets in each group and equally over encoders and groups. The 14,292 target comparisons involve 1,425 distinct targets. The 3 to 37 anchors per bank pair are never subsampled. On the 28 by 28 grid the second ring has 100 positions, each exactly one step from its closest edge.

## Additional sensitivity checks

The optional score-level script writes to a separate folder specified with `--out`. The primary contrast after each single-source eligibility omission appears in `eligibility_primary.csv`. The corresponding encoder-specific mean recall comparison and jacquard draw counts appear in `one_eligibility_change.csv` and `jacquard_warnings.csv`. The exact empirical group distribution and single-query replacement bounds appear in `exact_groups.csv` and `one_normal_replacement.csv`. See [the sensitivity guide](optional/README.md#additional-score-level-sensitivity).

## Interpretation

The historical controls identified overlap and motivated calibration tests. S4 first scored the 163 remaining normal images. S5 reused these and the same defective images. It did not acquire a new external test set. S5 used pre-computation project criteria, not an externally registered trial. Rank the evidence accordingly. The primary result concerns the full-reuse interaction under the maximum rule. The partition, conditional recall changes, coupling bounds, omission analysis and draw-history split are retrospective.
