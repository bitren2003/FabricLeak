# Optional checks

For the score-only checks, see [Additional score-level sensitivity](#additional-score-level-sensitivity). The image audit below is independent of those checks.

Use this directory inside the FabricLeak repository. The main score replay runs independently. The image scripts cover StitchingNet-Seg S5. They use the original S5 PyTorch engine, the repository's ordered fold builder and the stored patch indices. They never overwrite the archived scores.

## Anchor and patch checks

Run `python -B optional/audit_anchors.py data/scores.zip` from the repository root. Only the CPU dependencies in `requirements.txt` are required. Use assertions. The check reconstructs the five draws for each eligible group from stored identities, checks the denim duplicate and the size of the excluded group, and computes the anchor ranks and second-ring counts directly from the archived arrays. The output should end in `PASS`. No image archive, weights or output folder is required. These are comparisons of fixed scores, with the same targets recurring across banks.

## Inputs

Run the commands from the repository root. Use Python 3.10 or later, NumPy and Pillow. The full audit requires both original weight files but does not import PyTorch. For inference, use a compatible [PyTorch and torchvision installation](https://pytorch.org/get-started/locally/) for your CPU or CUDA device. Keep your existing working environment if it already supplies these packages.

Use an existing local copy of [StitchingNet-Seg v5](https://doi.org/10.6084/m9.figshare.31222708.v5) and the model files when available. The original archive must stay zipped. The folder passed to `--weights` should contain `res.pth` and `wide.pth`. For a single inference check, only the selected encoder's file is required. To download missing inputs to a **new directory outside the repository**, run the relevant lines:

```bash
python -m pip install Pillow
mkdir ../fabric-inputs
curl -fL https://ndownloader.figshare.com/files/71541556 -o ../fabric-inputs/stitch.zip
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o ../fabric-inputs/res.pth
curl -fL https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth -o ../fabric-inputs/wide.pth
```

The photographs and masks are by H. Kim and J. Park, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The weights are original torchvision checkpoints. The external assets remain subject to their respective terms. No photographs, masks or model parameters are bundled here.

## 1. Verify every input without inference

```bash
python -B optional/audit_images.py --verify-inputs \
  --images ../fabric-inputs/stitch.zip --weights ../fabric-inputs
```

This verifies the input ZIP and checkpoint SHA-256 digests, reconstructs all decoded RGB and grayscale mask identities and compares the complete grouping and split inventory. It rebuilds the 50 ordered group–draw combinations, checks the dimensions and finite values of the associated score arrays and checks every retained index vector for size, uniqueness and range. It also verifies the 7,840-patch greedy prefix and the source-count match. It does not regenerate any embeddings or selected patches.

A full input-only run passed on the original assets with 10,836 photographs and masks, 10,702 RGB identities, 100 settings and 400 index vectors. The package-validation environment lacked PyTorch and torchvision, so no new neural inference or reselection was run there.

## 2. Recompute scores with the frozen indices

```bash
python -B optional/audit_images.py \
  --images ../fabric-inputs/stitch.zip --weights ../fabric-inputs \
  --group A --encoder res --draw 0 --limit 2
```

The program uses CUDA when available. Add `--cpu` to force CPU. The engine checks its distance and sampling routines on a small artificial example before loading the model. It encodes all 128 bank images, verifies decoded image hashes and gathers the 10,035 frozen patches for each selector. The first two bank sources are queried with and without same-source patches. The first two available outside calibrators, normal tests and defect tests are also scored. The reported rows are `inside` (R), `excluded` (E), `outside` (I pool), `normal` and `defect`. A small selection tests the pipeline and cannot establish a population error rate.

* Use `--limit 0` to evaluate every query in the chosen setting. Positive limits select at most that many per role in stored order. The bank is always complete.
* Valid groups are A, B, C, E, F, G, H, I, J and K. Encoders are `res` and `wide`. Draws are 0–4. Use `--batch 1` or set the environment variable `CHUNK=256` to reduce peak memory.
* The frozen-index check uses absolute error ≤ 0.00002 + r × |reference|, with r = 0.001 on CUDA and 0.01 on CPU. These are numerical replay tolerances. The maximum normalized error must be at most one. An out-of-tolerance value returns a nonzero exit code.

## 3. Optionally compare a fresh selection

Append `--reselect` to the second command. This runs approximate greedy selection on all 100,352 patches, then redraws the matched control using the fresh source counts. The seeds are 4100 + draw and 6010 + 100 × draw. This step can be slow, especially on CPU.

The frozen-index check still runs first. The extra diagnostics compare ordered indices, overlapping patch identifiers and image scores with the archived baseline. Small changes in features or linear algebra can change a greedy selection path. Differences after reselection are reported separately and do not determine whether the frozen-index audit passes. The check covers the two main selectors. It does not repeat the 100-source reserve experiment or the WFDD controls.

## Additional score-level sensitivity

Run the following command from the repository root with NumPy and pandas installed. The script reads `data/scores.zip` directly, checks its digest and creates a new output directory. It does not need any image archive or model weights.

```bash
python -B optional/adversarial.py --out sensitivity
```

Each analysis is retrospective. The score archive and test identities are unchanged throughout.

| Output | Calculation |
|---|---|
| `event_crosscheck.csv` | One row per group, encoder and draw. For greedy E28 versus I0, `any_change` requires identical normal decisions and a nonzero recall difference. `small_change` restricts its magnitude to at most 2 percentage points. `loss` and `gain` require a strict difference beyond 2 points in the indicated direction and identical normal decisions. These four joint probabilities are expressed as percentages. |
| `exact_groups.csv` | Enumerate all 92,378 count vectors for ten draws with replacement from ten observed group means. Weight each by its multinomial probability. Endpoints are the 0.025 and 0.975 inverse empirical CDF quantiles. They can differ slightly from finite random resampling. This calculation conditions on the observed groups, scores and candidate pools. |
| `one_normal_replacement.csv` | Allow the score of one normal test identity to vary independently for each selector and setting. Within each setting evaluate both selector gaps at the distinct direct and excluded calibration scores and above the largest. The observed column is the original query contribution before group weighting. The lower and upper columns bound the revised ten-group interaction in percentage points. Arbitrary score combinations need not correspond to any real photograph. |
| `one_eligibility_change.csv` | For each eligible normal source omit it from its applicable calibration pool in every draw, without changing the selected memory. Report the greedy E28 minus I0 recall difference by group and overall within encoder, before and after the omission, in percentage points. |
| `eligibility_primary.csv` | Apply the same omission to the full-reuse false-alarm interaction, aggregated across encoders. In a draw where the omitted identity is outside the bank it has no effect on R28 or E28. |
| `jacquard_warnings.csv` | Count draws where greedy E28 recall on 38 skipped or broken stitches is more than 2 points below I0. Repeat after each separate omission from the jacquard calibration pool. |
| `I_00_150_stitches38.csv` | Inspect the corresponding differences by encoder and draw for the public image I_00_150. This example was selected after inspecting the scores. |

In the event and exact-group tables, `primary` denotes the greedy-minus-matched difference of the R28 minus E28 false-positive rate gaps. `recall` is greedy E28 minus I0 recall. `directional` is the difference between the joint loss and gain probabilities. `EI_minus_EE` compares the joint loss probabilities under E28 versus I0 and E28 versus another independent E28 panel. These differences use percentage points. `same` is the probability of identical normal decisions in percent.
