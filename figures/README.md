# Reproducing the six figures

Rendering uses Python, NumPy, pandas and Matplotlib. Figure 6 also imports Pillow, a Matplotlib dependency. The reference exports used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8 and Pillow 13.0.0. Once the packages and input files are available, rendering is offline. It requires no model weights, feature cache or GPU.

## Regenerate from the public score replay

Run these commands from the **repository root**. If the score replay has already completed, start with the second command. Both output folders (`results` and `artwork`) must be new when first created.

```sh
python -B reproduce.py --out results
python -B figures/from_replay.py --results results
```

The second command checks all eight plotting tables without importing Matplotlib. It verifies the bank and panel sizes, computes paired ratios and patch counts directly from the 100 score files in `data/scores.zip`, and compares the regenerated tables with `figures/data/` at absolute tolerance 1e−10 and zero relative tolerance. The four case labels, public image and mask paths, and foreground pixel counts are looked up in `cases.csv`. Case selection, hashes, scores and thresholds are recovered independently of this lookup. The original photographs are unnecessary for these numerical checks.

To render Figures 1–5, run the following from the repository root. Skip the installation command if Matplotlib is already installed.

```sh
python -m pip install "matplotlib>=3.7,<4" "Pillow>=10"
python -B figures/from_replay.py --results results --out artwork
```

With the original public archive available, use the following rendering command instead to include Figure 6.

```sh
python -B figures/from_replay.py --results results --out artwork --archive /path/to/stitch.zip
```

The generated tables go to `artwork/data/` and plots to `artwork/export/`. The script checks all eight tables before rendering. `--scores /path/to/scores.zip` overrides the default archive location when the figures directory is separate from the repository. This step reads eight score replay outputs.

- `s5/max_source.csv`, `s5/interaction.csv` and `s5/settings.csv`
- `diagnostics/spatial_density.csv` and `diagnostics/partition_detail.csv`
- `diagnostics/direction_and_margin.csv` and `diagnostics/visibility_summary.csv`
- `diagnostics/budget_pairs.csv.gz`

## Paired selection and four-series checks

For Figure 1(a), each patch index divided by 784 with integer division gives its source index. The replay compares the two vectors of 128 counts for each of the 100 settings. The two incoming lines form one continuous connector. The outgoing arrow points to the interaction.

Figure 2 uses the complete grid of G (greedy) and M (matched random) under R (direct) and E (source excluded). For each k in 0, 1, 7, 14, 21, 24, 27 and 28, the interaction in percentage points is

```text
delta_pp = (G_R - G_E) - (M_R - M_E)
```

The renderer derives the eight rows from `composition.csv` and checks them against `Fig2_values.csv`. The replay also checks the contrasts against the overall maximum-rule estimates in `s5/interaction.csv` with absolute tolerance 5e-10 pp. The two calculations differ slightly in decimal serialization. Display rounding occurs after subtraction. In both panels, symbols follow legend order from top to bottom. The last row of panel (b) has no outside image.

## Render directly from the bundled tables

For a standalone figure package, run the following commands inside the directory containing `plot.py`.

```sh
python -B plot.py
python -B plate.py --archive /path/to/stitch.zip
```

The first command draws Figures 1–5 from the distributed tables. To redraw only selected figures, for example Figures 3 and 4, run `python -B plot.py 3 4`. The second command reads the original public image archive directly. No files are extracted to disk. Both commands write to `export/` and replace any previously rendered versions of the same figures. Files share the same 6.40-inch page width. PDF embeds TrueType fonts, SVG retains editable text using DejaVu Sans, and PNG uses 600 pixels per inch, RGB and no alpha channel. The raster resolution of a rendered page does not increase the spatial information in a source image.

## Plotting inputs

The rendering scripts use derived scores. Regenerating the graphics does not repeat feature extraction or change any threshold.

| Figure | Input under data/ | How it is used |
| --- | --- | --- |
| 1 | Design constants in plot.py | Panel (a) compares the direct and excluded gaps within and between selectors. Each small box in panel (b) represents one calibration image. The allocation bars use widths proportional to 100 and 28 normal images. Retention counts are totals for each bank. |
| 2 | composition.csv | Each row is one tested combination of selector, search rule and in-bank count k. FPR is in percent. Multiply the outside maximum probability by 100. At k = 0 the outside maximum wins by convention. At k = 28 its stored zero is omitted because there is no outside score. |
| 2 | Fig2_values.csv | Eight derived rows in legend order. Rates and outside probabilities are percentages. delta_pp is the difference of the two direct-minus-excluded FPR gaps. |
| 3 | positions.csv, sorted_ratios.csv | Divide position counts by 12,800, then multiply by 100. The second file contains two independently sorted series of within-source ratios. A row in the two sorted columns does not identify the same image. Each series has 128 sources in each of 100 settings, with settings sharing images. |
| 4 | settings.csv | Add Both, G_only, M_only and Neither to recover the interaction in percentage points. Each component uses every normal query in that setting as its denominator. G_only is the contribution from queries above the direct full-reuse maximum for greedy selection alone. Recall change uses greedy E28 minus I0. Average over five draws within encoder and over two encoders for each group. |
| 5 | directions.csv, verification.csv | Probability values are percentages. Each joint event requires identical normal decisions and a recall change exceeding 2 percentage points in the indicated direction. EI, EE and II encode ordered independent panel draws from E28 or I0. Panel a covers ten groups using each group’s full normal set. Panel b uses 1–11 normal queries in a fixed set of nine groups. Each calibration panel still has 28 images. |
| 6 | cases.csv and the original public archive | Read full RGB views and grayscale masks. Verify each decoded pixel array by SHA-256. Subtract each allocation’s own threshold from its query score. The reuse columns refer to exclusion with the 128-image, 10,035-patch bank. The four examples come from ResNet-18 draw 3. |

For Figure 6, the original analysis selected the smallest public ID within each of two defect classes and two outcome sets. In the first set, reserve detected the image and reuse with exclusion missed it in draws 2 and 3. In the second, all three allocations detected the image in all five draws. These examples illustrate individual decisions and are unsuitable for estimating event frequencies.

## Image and mask attribution

The original images and masks are © Hyungjung Kim and Junhyeok Park (2026), [StitchingNet-Seg v5](https://doi.org/10.6084/m9.figshare.31222708.v5), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain the original archive separately. Its expected MD5 is `4a72707e58069a793ebd85287c4e81e9`. The displayed images use the complete 224 × 224 views. Display changes comprise RGB decoding, resizing, binary masks, labels and signed margins. Preserve this credit and license information when distributing the rendered Figure 6. No software license supersedes the license of the images.
