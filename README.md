# FabricLeak

How much does the choice of retained patches affect false alarms when the same normal images populate a memory bank and set its threshold? This CPU package recomputes the numerical study from frozen image scores and selected patch indices. It includes the two earlier ranking controls, the first calibration test and the ten-group comparison of reuse, exclusion and outside calibration.

## Run

Use standard Python 3.10 or later with LZMA support. Tested on Linux with Python 3.12.16, NumPy 2.3.5 and pandas 2.2.3. In a clean environment, from this directory:

```bash
python -B reproduce.py --verify-only
python -m pip install -r requirements.txt
python -B reproduce.py --out results
```

After installing the dependencies the replay works offline. Choose a new output folder for each run. Keep assertions enabled. Do not unpack the input ZIP. The runner checks SHA-256 digests, unpacks inputs temporarily, reconstructs folds, evaluates all 100 settings and compares selected results against fixed regression targets with absolute tolerance 0.000001. These targets are checks on the implementation, not independent evidence. See `results/checks.csv` after a successful run.

## Find the evidence

Paths below are relative to the chosen output folder. See [the data dictionary](DATA_DICTIONARY.md) for definitions, assumptions, seeds and measurement units.

| Question | Start here |
|---|---|
| Does overlap change ranking or a fixed operating point? | `history/ranking_summary.csv`, `history/ranking_intervals.csv`, `history/S4_intervals.csv` |
| How does reuse affect each selector? | `s5/curve.csv`, `s5/interaction.csv`, `s5/paired.csv`, `s5/fixed_budget.csv` |
| What changes across reference draws or image roles? | `diagnostics/era.csv`, `diagnostics/role_summary.csv`, `s5/bank_overlap.csv` |
| Which images contribute most? | `diagnostics/partition.csv`, `diagnostics/partition_leave_one_group.csv`, `diagnostics/patch_locations.csv` |
| Can normal decisions agree while defect recall changes? | `diagnostics/direction_and_margin.csv`, `diagnostics/conditional_group_diagnostics.csv`, `diagnostics/coupling_bounds.csv` |
| Do candidate related views affect the contrast? | `similarity/scenarios.csv`, `similarity/bounds.csv`, `similarity/panels.csv` |

With full reuse and the maximum rule, the greedy direct-minus-excluded false-positive rate gap exceeds its matched-random counterpart by **67.09 percentage points**. This is an equal-group comparison on fixed scores. The calibration experiments reuse test identities. The 100 settings are crossed conditions, not 100 independent replications. The screen in `s5/budget_screen.json` records a design-stage criterion only. It does not establish deployment readiness.

## Scope and data credit

* Sewing inputs derive from H. Kim and J. Park, [StitchingNet-Seg, version 5](https://doi.org/10.6084/m9.figshare.31222708.v5), 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original archive MD5 `4a72707e58069a793ebd85287c4e81e9`. See also the [dataset paper](https://doi.org/10.1038/s41597-026-08496-2). Derived materials include decoded-image and mask hashes, image labels, allocation records, pair similarities, model scores and selection indices.
* Grid and yellow cloth controls use the Woven Fabric Defect Detection benchmark documented by Q. Chen et al. in the [ECCV 2024 paper](https://doi.org/10.1007/978-3-031-72855-6_3) and [supplement](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/08382-supp.pdf). The package contains derived scores, hashes and audit counts. Original benchmark terms remain with its providers.
* The related-view checks use computed image correlations only. All 25 pairs above the cutoff enter the sensitivity analysis without any further filtering. The public package contains no original photographs, masks, model weights or feature caches.

The default statistical replay does not rerun decoding, feature extraction, selection, nearest-neighbor inference, or image registration. It cannot authenticate the original physical specimens, establish the independence of views or measure inference speed. Acquisition controls are conditional on the stored banks. No additional code or data license is conferred here.

## Manuscript and figure checks

This archive supports the study *False alarms under high image reuse in maximum-score calibration for seam inspection* by Zhimin Ren and Yi Bao. The [manuscript map](MANUSCRIPT_MAP.md) locates calculations for each table and figure. Use the commands below after the numerical replay.

```bash
python -B figures/from_replay.py --results results
python -m pip install "matplotlib>=3.7,<4" "Pillow>=10"
python -B figures/from_replay.py --results results --out artwork --archive /path/to/stitch.zip
```

The first command recomputes the numerical inputs of all six figures and checks seven reference tables. The last command writes figures to a new folder. Without the archive argument it renders Figures 1–5. Figure 6 needs the original StitchingNet-Seg v5 archive. See [figure instructions](figures/README.md). A separate [optional image audit](optional/README.md) verifies archive contents and weights and provides a PyTorch path for checking selected S5 scores. Its dependencies are separate from the CPU analysis.

## Optional statistical checks

The following retrospective checks require only the CPU dependencies and use the bundled score archive directly. A new folder is required.

```bash
python -B optional/adversarial.py --out sensitivity
```

This independent calculation checks the effects of changing one normal query or one source's eligibility, compares nonzero recall changes with changes above two percentage points, and enumerates the exact empirical group resampling distribution. See [the optional analysis guide](optional/README.md#additional-score-level-sensitivity) for outputs and limitations. These checks leave the primary analysis unchanged.

## Provenance

OpenAI ChatGPT with Codex assisted with research code, statistical checks, figure preparation and documentation. The image scores originate from the archived experiments, and the plotting scripts do not synthesize specimen photographs. Issues about reuse permissions should be resolved with the corresponding rights holders.
