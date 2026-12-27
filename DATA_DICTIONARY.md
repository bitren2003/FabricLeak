# Input dictionary and analysis guide

## Data files

All identifiers refer to decoded images. A unique RGB hash cannot identify a physical specimen, capture session or roll.

* `data/expected.csv` gives a named target, output CSV path, zero-based data row (excluding header), column and reference value. It is read only at the final regression check.
* `data/scores.zip` holds 112 entries. The three subdirectories below exist inside this ZIP.

### Data

`S2_scores.csv` (26,640 rows) and `S3_scores.csv` (214,380 rows) record one image score per group, encoder, bank draw, arm and method. The zero-based `q` is local to the group. The replay emits `history/query_lookup.csv`. `defect` is the image label, `in_bank` indicates source membership and `count` counts retained patches of the query. `score` is the largest squared nearest-patch distance. `excluded` is obtained after suppressing all patches from the query source at search time. Strictly larger scores than the threshold trigger alarms. Tied rankings receive half credit. `S4_holdout.csv` uses `sha` instead of `q` for the 163 previously unscored normal images.

WFDD arms 0, 50 and 100 denote clean, partial and complete normal-query reuse. In the main ten sewing groups, S3 arms 0 and 2 add distinct clean sets of 28 to a shared 100-source core. Arm 1 adds 28 normal queries. S3 compares 1 with 2. S4 uses these 28 to calibrate arm 0 (outside), arm 1 (direct and excluded) and arm 2 (rebuilt). Group D uses a separate design.

### ref

* `wf_index.csv`, `wf_banks.csv` and `crop.csv` store the two selected WFDD groups, identity decisions, ordered source lists and original/remaining defect-pixel counts.
* `stitch_groups.csv` contains 10,836 file records, decoded RGB and mask hashes, splits, mask positivity and identity conflicts. There are 10,702 RGB identities, of which 47 have conflicting masks. `queries.csv`, `banks.csv` and `holdout.csv` define the earlier roles and order. `near.csv` gives pre-registration nearest-source errors. `candidates.csv` records five candidates per normal query, offsets and translated correlation. A strict correlation cutoff above 0.90 selects 25 pairs linking 17 queries and 23 potential sources.
* Sewing groups are A cotton, B linen, C denim, D velveteen, E polyester, F satin, G chiffon, H nylon, I jacquard, J Oxford and K coated polyester. Codes 00, 01, 02, 03, 04, 05, 07 and 10 denote normal, skipped stitch, broken stitch, pinched fabric, crooked seam, thread sagging, stain and damage, and overlapped stitch.

### jobs

Each `<group>_<encoder>_<draw>.npz` stores numeric arrays for one setting. S5 crosses ten groups (D excluded), two encoders (`res` ResNet-18 and `wide` Wide ResNet-50-2) and draws 0–4. Draws 0–2 reuse earlier clean source lists. Draws 3–4 use additional lists from the same population. The 1,789 eligible sources, 163 normal tests and 1,512 defect tests are distinct by hash. The earlier 280 calibration identities are excluded from these roles.

| Prefix | Sources | Patches | Construction |
|---|---:|---:|---|
| greedy10 | 128 | 10,035 | Approximate greedy coverage |
| matched10 | 128 | 10,035 | Uniform within each source, matching greedy counts |
| equal7840 | 128 | 7,840 | Greedy prefix |
| small100 | 100 | 7,840 | Reserve 28 of the 128 for calibration |

Suffix `idx` gives the selected patches. Divide by 784 with integer division for the zero-based source position. The remainder indexes its 28 × 28 grid in row-major order. The replay reconstructs ordered lists in `folds.json`. Suffixes `normal` and `defect` follow the corresponding test lists. `inside` and `excluded` follow the same 128 sources in bank order. `outside` follows eligible nonbank sources. The smaller bank supplies `cal` for the reserved list.

## Interpreting the outputs

* I uses 28 outside calibrators. R and E use k bank sources, scored directly or with their own patches excluded, plus 28 − k outside sources. All test scores use the full corresponding bank. For a maximum threshold, the alarm probability equals the product over the two pools of the fractions of possible draws with every calibration score strictly below the test score. The q95 rule uses rank 27 of 28. The MAD rule uses the median plus 3 × 1.4826 times the median absolute deviation. Sampled sensitivity runs use 100 paired panels per draw (seed 51031). Exact calculations are identified separately from `mc_` columns.
* `_pct` denotes percent and `_pp` percentage points. The historical setting and macro tables store rates as proportions unless explicitly labeled. S5 uses equal group weights by default. The primary FPR interaction subtracts the matched R−E gap from the greedy R−E gap at k = 28. Paired bootstrap intervals condition on fixed scores and observed groups (10,000 draws, seeds 52107 for FPR and 52108 for recall).
* In `diagnostics/partition.csv` the binary floor flag tests whether a normal score exceeds every direct bank-source score. G and M are unconditional contributions by selector. In `direction_and_margin.csv`, EI, EE and II denote two independently drawn panels within the same setting. Loss and gain compare the first recall with the second using a strict margin. Hidden events also require identical normal decisions. `hidden_both` is the union of the two disjoint directions. Conditional percentages divide averaged probabilities. The 100,000 group resamples (seed 20261226) assess sensitivity to the ten-group mix. Coupling bounds relax independent pairing while preserving the marginals.
* `similarity/scenarios.csv` compares the original queries with a set omitting all 17 distinct normal queries with at least one candidate above 0.90. `D28` is the full-reuse interaction. `bounds.csv` covers all 131,072 subsets of the 17 queries. `panels.csv` also removes the linked sources from calibration eligibility. Test scores, selected patches and the reference banks remain fixed. These retrospective checks cannot establish which views share a specimen.
