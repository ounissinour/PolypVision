# Milestone 3 — Contribute

Four questions, answered with PraNet and Polyp-PVT:

| | Question | Where |
|---|---|---|
| A | How well do the models work on data from another hospital? | `M3b_Analysis.ipynb` §A |
| B | How does each model perform with only 10 %, 25 % or 50 % of the labels? | `M3a` §2 + §4, `M3b` §B |
| C | Where do the models fail (small, flat or blurred polyps)? | `M3b` §C |
| D | Do evaluation choices change the ranking? | `M3b` §D |

## Files

```
M3a_Train_and_Test.ipynb   Colab, GPU: ClinicDB sequences and label subsets, training runs, one test per model
M3b_Analysis.ipynb         Colab, CPU: tables, figures and statistics for A–D; writes results/M3_results_summary.md
m3_lib.py                  helpers used by both notebooks (builds on src/training/m2_pipeline.py)
results/                   copied from MyDrive/PolypVision_M3/results after the runs (no weights, no maps)
```

## Method

**Models.** Four models are compared: the authors' PraNet and Polyp-PVT (Milestone 1 checkpoints; Polyp-PVT's
epoch was chosen on the test set), and our PraNet and Polyp-PVT, both trained with **one recipe**: the Milestone 2
pipeline, 288 × 288, structure loss, AdamW 1e-4, weight decay 1e-4, batch 8, 100 epochs, clipping 0.5, AMP,
seed 2026. The checkpoint is chosen **on the 90-image Kvasir validation set only**; each model is scored once
on the five test sets. Our Polyp-PVT at 100 % is the Milestone 2 `size_288` model. PraNet starts from the
ImageNet Res2Net-50 v1b weights linked in the official README (the pinned code loads them from a hard-coded
path on the authors' machine, so `m3_lib.make_pranet` loads them itself).

**A – other centres.** Seen sources = Kvasir and CVC-ClinicDB test images; unseen = CVC-ColonDB,
ETIS-LaribPolypDB, CVC-300. We report mean Dice per set, seen/unseen means and the gap.

**B – fewer labels.** Nested subsets (10 % ⊂ 25 % ⊂ 50 % ⊂ 100 %) of the 1360 training images. Kvasir-SEG is
sampled at random. CVC-ClinicDB is sampled by **whole video sequence**: sequences are rebuilt from the frame
numbering (recording order) and cut where consecutive frames change abruptly (dHash distance > 20 or HSV
histogram correlation < 0.5), then checked on a contact sheet (`results/splits/`). Validation and test sets are
the same at every fraction.

**C – failures.** Per test image: polyp size (share of the image), blur (variance of the Laplacian) and
polyp/tissue colour contrast in CIELAB as a proxy for flat polyps (no flat/sessile labels exist in these sets).
We report Dice and the share of complete misses per group, error types at threshold 0.5, and the worst cases.

**D – evaluation choices.** The same prediction maps are re-scored under 13 choices (threshold 256-mean / 0.5 /
best-on-test, per-image vs pooled Dice, dataset vs image averaging, IoU, recall, precision, HD95, low-resolution
scoring, removing the 49 near-duplicate images, seen-only / unseen-only), and the ranks are compared.
Paired Wilcoxon tests with Benjamini–Hochberg correction and bootstrap 95 % CIs tell whether gaps exceed the
test-set noise. This follows the recommendations of the 2026 audit
([arXiv:2607.08203](https://arxiv.org/abs/2607.08203)): report recall and HD95, state the split, test on unseen
centres, and test significance.

## How to run (team of three, in parallel)

1. Nour creates `MyDrive/PolypVision_M3`, puts `m3_lib.py` in it (unless it is already on GitHub), shares the
   folder with Taha and Baha as editors, opens `M3a_Train_and_Test.ipynb` in Colab (GPU), sets
   `MY_RUNS = ["authors", "pranet_100"]` and runs all. Downloads go to the shared cache.
2. Taha and Baha add a shortcut to the shared folder in the root of their own My Drive and run `M3a` with
   `MY_RUNS = ["pranet_10", "pranet_25", "pranet_50"]` (Taha) and
   `MY_RUNS = ["pvt_100", "pvt_10", "pvt_25", "pvt_50"]` (Baha). The subset fingerprints printed in §2 must
   be identical for everyone.
3. When all runs are done, run `M3b_Analysis.ipynb` once (CPU runtime) and copy `results/` here.

## Results

See [`results/M3_results_summary.md`](results/M3_results_summary.md) (generated) — answers to A–D to be written here.

## Limitations

- One training seed per configuration unless `EXTRA_SEEDS` is used; the audit reports ±0.005–0.007 Dice
  between seeds, so smaller gaps are not conclusive.
- ClinicDB sequence boundaries are reconstructed, not official IDs.
- "Flat" is a contrast proxy, not a clinical label.
- The official ClinicDB test frames have neighbouring frames in the training set (Milestone 2 audit); choice 11
  of task D shows how much this matters.
