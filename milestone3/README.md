# Milestone 3 — Contribute

Four questions, answered with PraNet and Polyp-PVT:

| | Question | Where |
|---|---|---|
| A | How well do the models work on data from another hospital? | `M3b_Analysis.ipynb` section A |
| B | How does each model perform with only 10 %, 25 % or 50 % of the labels? | `M3a` section 2 + section 4, `M3b` section B |
| C | Where do the models fail (small, flat or blurred polyps)? | `M3b` section C |
| D | Do evaluation choices change the ranking? | `M3b` section D |

## Files

```
M3a_Train_and_Test.ipynb     Colab, GPU: ClinicDB sequences and label subsets, training runs, one test per model
M3b_Analysis.ipynb           Colab, CPU: tables, figures and statistics for A–D; writes results/M3_results_summary.md
M3_Train_and_Analysis.ipynb  M3a followed by M3b in one Colab session (the Polyp-PVT label runs and the analysis)
m3_lib.py                    helpers used by the notebooks (builds on src/training/m2_pipeline.py)
results/                     per-image scores, run records, label subsets, tables, figures, executed notebook (no weights, no maps)
```

## Method

**Models.** Tasks A, C and D analyse the authors' PraNet and Polyp-PVT (Milestone 1 checkpoints; Polyp-PVT's epoch was
chosen on the test set). For task B both models are trained with **one recipe**: the Milestone 2 pipeline, 288 × 288,
structure loss, AdamW 1e-4, weight decay 1e-4, batch 8, 100 epochs, clipping 0.5, AMP, seed 2026. The checkpoint is
chosen **on the 90-image Kvasir validation set only**; each model is scored once on the five test sets. The 100 %
reference for Polyp-PVT is the Milestone 2 `size_288` model (this recipe, all labels); for PraNet it is the authors'
model. PraNet starts from the ImageNet Res2Net-50 v1b weights linked in the official README (the pinned code loads
them from a hard-coded path, so `m3_lib.make_pranet` loads them itself).

**Scoring.** All models go through the same code (`m3_lib.test_model`): 256-threshold mean Dice / IoU with
pysodmetrics, as in Milestones 1 and 2. Two details are handled explicitly because they change the numbers:

- *Resize.* Every model is fed images resized the way it was trained: PIL for the authors' models (the official
  scripts), OpenCV for ours (`m2_pipeline`). PIL smooths when it shrinks an image, OpenCV does not; the authors' PraNet
  scored on OpenCV-resized images loses 0.02 Dice on ETIS and 0.011 on CVC-ColonDB and gains 0.016 on CVC-300.
- *Stretching.* The official test scripts stretch each map to its own min..max before rounding it to 8 bits, so a
  response far below 1/255 becomes a full-range map and can score. We round first (as in Milestone 2), so a map with
  no real response stays empty. With the official rule (`dice_stretch`, choice 14 of task D) the authors' models
  match Milestone 1 within 0.001 on every set; with ours PraNet is 0.005 lower on CVC-ColonDB and 0.007 on ETIS,
  Polyp-PVT is unchanged.

**A – other centres.** Seen sources = Kvasir and CVC-ClinicDB test images; unseen = CVC-ColonDB,
ETIS-LaribPolypDB, CVC-300. We report mean Dice per set, seen/unseen means and the gap.

**B – fewer labels.** Nested subsets (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %) of the 1360 training images, for PraNet and for Polyp-PVT. Kvasir-SEG is
sampled at random. CVC-ClinicDB is sampled by **whole video sequence**: sequences are rebuilt from the frame
numbering (recording order) and cut where consecutive frames change abruptly (dHash distance > 20 or HSV
histogram correlation < 0.5), then checked on a contact sheet (`results/splits/`). This gives 56 segments for the
550 training frames, more than the roughly 30 videos of the dataset: the rule also cuts inside a video when the
camera moves fast. That is the safe direction, because a subset then contains at most as many videos as segments.
The subsets have 138 / 343 / 673 images (81 / 202 / 405 Kvasir and 57 / 141 / 268 ClinicDB frames from 9 / 16 / 31
segments). Validation and test sets are the same at every fraction.

**C – failures.** Per test image: polyp size (share of the image), blur (variance of the Laplacian) and
polyp/tissue colour contrast in CIELAB as a proxy for flat polyps (no flat/sessile labels exist in these sets).
We report Dice and the share of complete misses per group, error types at threshold 0.5, and the worst cases.

**D – evaluation choices.** The same prediction maps are re-scored under 14 choices (threshold 256-mean / 0.5 /
best-on-test, per-image vs pooled Dice, dataset vs image averaging, IoU, recall, precision, HD95, low-resolution
scoring, removing the 49 near-duplicate images, seen-only / unseen-only, stretching the map before rounding as the
official scripts do), and the ranks are compared.
Paired Wilcoxon tests with Benjamini–Hochberg correction and bootstrap 95 % CIs tell whether gaps exceed the
test-set noise. This follows the recommendations of the 2026 audit
([arXiv:2607.08203](https://arxiv.org/abs/2607.08203)): report recall and HD95, state the split, test on unseen
centres, and test significance.

## How to run

Google Colab, Drive mounted; everything is kept in `MyDrive/PolypVision_M3` (downloads, checkpoints, maps, results).

1. `M3a_Train_and_Test.ipynb`, GPU runtime, Run all: about 5 min for the authors' models and about 1.5 h per model for
   the three label fractions on a T4. `MY_RUNS` restricts a session to some of the runs, so they can be spread over
   several sessions or accounts that share the Drive folder. Finished runs are skipped when the notebook is run again.
   The subset fingerprints printed in section 2 are `ad2741e3a3` (10 %), `23dc88f591` (25 %), `c21fd1cbd0` (50 %).
2. `M3b_Analysis.ipynb`, CPU runtime, Run all (about 15 min). Copy `results/` from Drive to this folder.

`M3_Train_and_Analysis.ipynb` does both steps in one session. **Its executed copy, with all outputs, is on Colab:
[M3_Train_and_Analysis (executed)](https://colab.research.google.com/drive/1vUbC0TZDjzHNziopJ5StRNOTUmFM0D3K?usp=sharing).** The copy in this repository is saved without outputs, so use the link to
see the results of the Polyp-PVT label runs and of the analysis.

## Results

All tables are in [`results/M3_results_summary.md`](results/M3_results_summary.md), figures in `results/figures/`.

**A – other centres.** Mean Dice:

| Model | Kvasir | ClinicDB | ColonDB | ETIS | CVC-300 | Seen | Unseen | Gap | Relative drop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PraNet, authors | 0.894 | 0.898 | 0.706 | 0.621 | 0.871 | 0.896 | 0.732 | 0.164 | 18 % |
| Polyp-PVT, authors (epoch chosen on test) | 0.917 | 0.937 | 0.808 | 0.787 | 0.900 | 0.927 | 0.832 | 0.095 | 10 % |

Both models are worse on the unseen centres, and PraNet loses almost twice as much. CVC-300 stays close to the seen
sources for both; the loss is on CVC-ColonDB and ETIS.

**B – fewer labels.** PraNet, Colab T4 (executed notebook:
[`results/M3a_initial_results_2026-12-07_executed.ipynb`](results/M3a_initial_results_2026-12-07_executed.ipynb),
per-image scores in `results/per_image/`). Mean Dice, one test per model:

| Labels (training images) | Best epoch | Validation | Kvasir | ClinicDB | ColonDB | ETIS | CVC-300 | Mean of 5 | Seen | Unseen |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 % (138) | 51 | 0.858 | 0.831 | 0.730 | 0.588 | 0.474 | 0.827 | 0.690 | 0.780 | 0.630 |
| 25 % (343) | 52 | 0.887 | 0.854 | 0.782 | 0.618 | 0.597 | 0.856 | 0.741 | 0.818 | 0.690 |
| 50 % (673) | 28 | 0.900 | 0.866 | 0.823 | 0.685 | 0.662 | 0.865 | 0.780 | 0.844 | 0.737 |
| 100 % (authors' model) | | | 0.894 | 0.898 | 0.706 | 0.621 | 0.871 | 0.798 | 0.896 | 0.732 |

Each step up in labels gives PraNet +0.053 Dice per image over the 798 test images (95 % bootstrap CI +0.038 to
+0.068 for 10 → 25 %, +0.039 to +0.068 for 25 → 50 %). The labels matter most where the data is unfamiliar: from
10 % to 50 % the unseen centres gain 0.107 and the seen sources 0.064, and ETIS alone gains 0.19. With a tenth of
the labels PraNet still reaches 0.83 on Kvasir and CVC-300 but falls to 0.47 on ETIS. With half of the labels it is
within noise of the authors' PraNet trained on everything (0.780 against 0.798 mean of 5; per-image difference
+0.010, CI −0.005 to +0.025). Among the seen sources ClinicDB suffers most (0.730 at 10 %), as expected when only
9 of the 56 video segments are in the training subset.

Polyp-PVT at the same fractions is trained and tested in `M3_Train_and_Analysis.ipynb`
([executed copy on Colab](https://colab.research.google.com/drive/1vUbC0TZDjzHNziopJ5StRNOTUmFM0D3K?usp=sharing)); its section B
gives this table and the label curve for both models, with the Milestone 2 `size_288` model (mean of 5: 0.829) as the
100 % point.

![label curve](results/figures/B_label_curve.png)

**C – failures.** Mean Dice, and in brackets the share of images where the model finds nothing (Dice@0.5 < 0.1):

| Group (n of 798) | PraNet, authors | Polyp-PVT, authors |
|---|---:|---:|
| tiny polyp, < 1 % of the image (114) | 0.346 (58 %) | 0.638 (12 %) |
| small, 1–5 % (357) | 0.770 (10 %) | 0.855 (1 %) |
| medium, 5–15 % (216) | 0.856 (4 %) | 0.899 (0.5 %) |
| large, > 15 % (111) | 0.794 (9 %) | 0.837 (2 %) |
| blurred third (266) | 0.641 (26 %) | 0.792 (4 %) |
| sharp third (266) | 0.840 (6 %) | 0.878 (2 %) |
| low-contrast third, flat-like (266) | 0.625 (27 %) | 0.774 (6 %) |
| high-contrast third (266) | 0.834 (6 %) | 0.882 (1 %) |

Size matters most (Spearman correlation of Dice with polyp size 0.45 / 0.41, with contrast 0.36 / 0.34, with
sharpness 0.31 / 0.26). The two models fail differently: at threshold 0.5 PraNet predicts **nothing at all** on
12.7 % of the test images, Polyp-PVT on 0.1 %; Polyp-PVT's errors are mostly partial segmentations (13.7 % of
images with Dice 0.5–0.8).

![dice by group](results/figures/C_dice_by_group.png)

**D – evaluation choices.** Polyp-PVT ranks first under all 14 choices and on each of the five test sets. Its
per-image advantage over PraNet is +0.098 Dice over all 798 images (95 % CI +0.081 to +0.114) and significant on
every set after FDR correction, from +0.023 on Kvasir to +0.166 on ETIS. What the choices do change is the size of
the numbers: PraNet's "mean Dice" is 0.798 by the paper protocol, 0.857 when the pixels of a set are pooled and
0.736 when the 798 images are weighted equally. Whether a choice can swap two models therefore depends on how
close they are; these two are far apart.

![rank table](results/figures/D_rank_table.png)

## Limitations

- One training seed per configuration unless `EXTRA_SEEDS` is used; the audit reports ±0.005–0.007 Dice
  between seeds, so smaller gaps are not conclusive.
- Tasks A, C and D are analysed on the authors' models; the 100 % reference of PraNet in task B is the authors' model,
  trained with their recipe and not with ours.
- ClinicDB sequence boundaries are reconstructed, not official IDs.
- "Flat" is a contrast proxy, not a clinical label.
- The official ClinicDB test frames have neighbouring frames in the training set (Milestone 2 audit); choice 11
  of task D shows how much this matters.
- HD95 is in pixels of the original image and the image sizes differ between sets; a missed polyp counts as the
  image diagonal, so the mean HD95 is dominated by complete misses.
- pysodmetrics' own "binary" Dice thresholds the stretched map, not the probability; `M3b` uses a real 0.5
  threshold on the saved maps for everything called "at 0.5".
