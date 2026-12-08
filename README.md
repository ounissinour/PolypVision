# PolypVision

Automatic polyp segmentation in colonoscopy images: a comparison of
[PraNet](https://github.com/DengPingFan/PraNet) (CNN, MICCAI 2020) and
[Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT) (transformer, 2023).

BME · MSc Deep Learning (VITMMA19) · Fall 2026

## Team

**Team name:** PolypVision

| Member | Neptun code |
|---|---|
| Nour Ounissi | RSPN69 |
| Taha Mersni | K1TO74 |
| Baha Amar | ZXQA2V |

Who does what is in [`docs/Team_Tasks.md`](docs/Team_Tasks.md).

## Project description

Polyp segmentation predicts a pixel-level binary mask of the polyp in a colonoscopy frame. We compare
two representative models from the same research line, PraNet (convolutional, reverse attention) and
Polyp-PVT (Pyramid Vision Transformer backbone). Both are trained on Kvasir-SEG + CVC-ClinicDB and
tested on five public sets (Kvasir, CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, CVC-300) with mean
Dice and mean IoU, so they can be compared fairly.

Research question: how do a CNN and a transformer compare in segmentation accuracy, generalisation to
data from other sources, robustness with few labels, and sensitivity to the evaluation protocol?

| Milestone | What | Status | Where |
|---|---|---|---|
| **1 · Reproduce** | Run both official test scripts on the five test sets with the authors' trained weights, score with pysodmetrics, compare with the paper tables; explore the data and prepare train / validation / test loaders | **done** | [`milestone1/`](milestone1/) |
| 2 · Improve | Retrain Polyp-PVT with validation-based checkpoint selection; compare losses, augmentations, and image sizes | **done** — six validation runs, validation-selected `size_288`, one-time test on the five sets | [`notebooks/03_PolypPVT_Retraining.ipynb`](notebooks/03_PolypPVT_Retraining.ipynb), [`notebooks/03b_PolypPVT_Final_Test.ipynb`](notebooks/03b_PolypPVT_Final_Test.ipynb) |
| 3 · Contribute | Other-hospital data, 10/25/50 % labels, failure analysis, evaluation-choice audit | both models analysed on seen and unseen collections, by polyp size, blur and contrast, and under 14 evaluation choices; **done** — both models analysed on seen and unseen collections, by polyp size, blur and contrast, and under 14 evaluation choices; both trained with 10 / 25 / 50 % of the labels | [`milestone3/`](milestone3/) |

Full project outline: [`docs/Project_Documentation.md`](docs/Project_Documentation.md).

## Files in the repository

```
README.md                          this file
requirements.txt                   packages to install on top of Colab's defaults (for a local run)
docs/
  Project_Documentation.md         project idea, research question, approach
  Team_Tasks.md                    members and task split
milestone1/
  M1_Reproduce.ipynb               THE notebook of Milestone 1, self-contained (see "How to run")
  prepare_data.py                  Python script: data exploration, train / validation / test split, PyTorch datasets and loaders
  README.md                        Milestone 1 write-up: method, results, PraNet/Kvasir investigation, data preparation
  results/PraNet_summary.csv       mean Dice / IoU per test set, our maps     (same for Polyp-PVT_summary.csv)
  results/PraNet_per_image.csv     per-image scores                            (same for Polyp-PVT_per_image.csv)
  results/comparison.csv|md        ours vs paper, side by side
  results/authors_maps_check/      evaluator check: the authors' published maps scored with our code
  results/splits.csv               every image with its split (train / val / test), source, size and polyp size
  figures/reproduced_vs_paper.png  bar chart, ours vs paper
  figures/largest_disagreements.png images where the two models disagree most
  figures/data_samples.png         sample images with mask outlines from every split and source
  figures/data_stats.png           polyp size distribution and images per split
notebooks/03_PolypPVT_Retraining.ipynb  Colab notebook for Milestone 2 (six runs, validation selection)
notebooks/03b_PolypPVT_Final_Test.ipynb Colab notebook for the one-time test of the selected size_288 model
notebooks/results/                  M2 executed records, split manifest, validation and audit artifacts
notebooks/results/final_test/       M2 test results: tables, per-image scores, figures, run record
src/training/m2_pipeline.py        M2 training / validation / test helpers (used by both M2 notebooks)
milestone3/
  M3a_Train_and_Test.ipynb         Colab, GPU: ClinicDB sequences, 10/25/50 % label subsets, PraNet and Polyp-PVT training, one test per model
  M3b_Analysis.ipynb               Colab, CPU: tables, figures and statistics for the four Milestone 3 questions
  M3_Train_and_Analysis.ipynb      M3a followed by M3b in one Colab session, saved with all outputs
  m3_lib.py                        helpers of the notebooks (models, scoring, extra metrics, image attributes)
  README.md                        Milestone 3 write-up: method, how to run, results, limitations
  results/                         per-image scores, run records, label subsets, tables, figures
```

Data, weights, checkpoints and prediction maps are never committed (see `.gitignore`); the notebooks
download them and keep them on Google Drive.

## Data source and how it is downloaded

All data and weights come from the Google Drive links published in the official READMEs of
[PraNet](https://github.com/DengPingFan/PraNet) and [Polyp-PVT](https://github.com/DengPingFan/Polyp-PVT).
The download cell of the Milestone 1 notebook fetches them with `gdown`; nothing is committed to
this repository.

| What | Content | From |
|---|---|---|
| `TestDataset.zip` | the five test sets: Kvasir 100, CVC-ClinicDB 62, CVC-ColonDB 380, ETIS-LaribPolypDB 196, CVC-300 60 images + masks | PraNet README |
| `TrainDataset.zip` | Kvasir-SEG 900 + CVC-ClinicDB 550 training images + masks (not needed for Milestone 1) | PraNet README |
| `PraNet-19.pth` | PraNet trained weights | PraNet README |
| `PolypPVT.pth` | Polyp-PVT trained weights | Polyp-PVT README section 4.7 |
| `pvt_v2_b2.pth` | PVTv2-B2 ImageNet backbone (Polyp-PVT's constructor loads it even at test time) | Polyp-PVT README section 4.3 |
| authors' prediction maps | used only to check our evaluator | both READMEs |

The cell caches the zips and weights in a work folder (your Google Drive when `USE_DRIVE = True`),
unzips to local disk, removes `__MACOSX` folders, and fails loudly if any test set does not have the
expected number of images and masks. One copy of `TestDataset` is shared by both models, so they are
scored against identical masks.

Original dataset pages: [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/),
[CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/) (research and education use only).
Pretrained weights are the authors' own, unchanged.

**Preparation for training.** `milestone1/prepare_data.py` holds out 10 % of `TrainDataset` as a
validation set (Kvasir at random, CVC-ClinicDB in blocks of consecutive video frames), keeps the five
test sets as the papers use them, and builds PyTorch loaders that return 3×352×352 normalised image
tensors as inputs and 1×352×352 binary masks as outputs (train 1285, val 165, test 798 images). Details
and data figures in [`milestone1/README.md`](milestone1/README.md).

## How to run

Every milestone runs in Google Colab (GPU runtime, Runtime → Run all; the notebooks mount Google Drive).

- **Milestone 1:** `milestone1/M1_Reproduce.ipynb` (about 15 min), details below.
- **Milestone 2:** `notebooks/03_PolypPVT_Retraining.ipynb` trains the six configurations (about 1.5–2 h each on a
  T4, resumable) and locks the validation winner; `notebooks/03b_PolypPVT_Final_Test.ipynb` scores the selected
  `size_288` model once on the five test sets (`MODE = "retrain"` re-trains it first, about 70 min).
- **Milestone 3:** `milestone3/M3a_Train_and_Test.ipynb` (GPU) scores the authors' models and trains PraNet and
  Polyp-PVT on 10, 25 and 50 % of the labels (about 1.5 h per model on a T4; finished runs are skipped when it is run
  again); `milestone3/M3b_Analysis.ipynb` (CPU, about 15 min) writes all tables and figures.
  `milestone3/M3_Train_and_Analysis.ipynb` does both in one session and is saved with all outputs (also
  [on Colab](https://colab.research.google.com/drive/1vUbC0TZDjzHNziopJ5StRNOTUmFM0D3K?usp=sharing)).
  Details in [`milestone3/README.md`](milestone3/README.md).

**Milestone 1 in detail.** The solution is one Jupyter notebook, **`milestone1/M1_Reproduce.ipynb`**, plus the Python script
**`milestone1/prepare_data.py`** that the notebook fetches for its last section (so the notebook needs
nothing else from this repository).

1. Open it in Google Colab:
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ounissinour/PolypVision/blob/main/milestone1/M1_Reproduce.ipynb)
2. Runtime → Change runtime type → GPU (a T4 is enough).
3. Runtime → Run all. The second cell asks to mount Google Drive (set `USE_DRIVE = False` to skip).

About 15 minutes end to end, most of it downloads. The notebook clones the two official repositories
at fixed commits, downloads data and weights, patches the test scripts, runs `MyTest.py` (PraNet) and
`Test.py` (Polyp-PVT), evaluates the prediction maps, scores the authors' published maps as a check,
prints the comparison with the paper tables, draws the figures, and finally explores the data and
builds the train / validation / test loaders. Results and figures are written to `/content/m1` and
copied to the work folder.

To run locally instead, install `requirements.txt` plus PyTorch and OpenCV and run the cells in order
(every step is plain Python or bash). A full CPU run on a Mac takes about 30 minutes, mostly
Polyp-PVT inference.

## Milestone 1 results

Mean Dice / mean IoU on the five test sets, authors' trained models, Colab T4. Paper value in
brackets; full write-up, per-image scores and figures in [`milestone1/README.md`](milestone1/README.md).

| Dataset (n) | PraNet | Polyp-PVT |
|---|---|---|
| Kvasir (100) | 0.894 (0.898) / 0.836 (0.840) | 0.917 (0.917) / 0.864 (0.864) |
| CVC-ClinicDB (62) | 0.899 (0.899) / 0.849 (0.849) | 0.937 (0.937) / 0.889 (0.889) |
| CVC-ColonDB (380) | 0.712 (0.709) / 0.640 (0.640) | **0.808** (0.808) / 0.727 (0.727) |
| ETIS-LaribPolypDB (196) | 0.628 (0.628) / 0.567 (0.567) | 0.787 (0.787) / 0.706 (0.706) |
| CVC-300 (60) | 0.871 (0.871) / 0.797 (0.797) | 0.900 (0.900) / 0.833 (0.833) |

Polyp-PVT matches the paper on every set, including the 0.808 target on CVC-ColonDB. PraNet matches
on four; on Kvasir we get 0.894 instead of 0.898 with the released checkpoint (investigated in the
Milestone 1 README). Scoring the authors' own published prediction maps with our evaluator gives all
ten paper values, so the metric is the papers' metric: mean Dice over 256 thresholds, not Dice at a
single 0.5 threshold, which is 0.003–0.009 higher on every set. An independent CPU re-run gives the
same ten numbers.

## Milestone 2 — Improve Polyp-PVT

Milestone 2 is complete: six controlled training runs, validation-based selection, and a one-time test of the selected model (see *Final test* below). The source Colab notebook is [`notebooks/03_PolypPVT_Retraining.ipynb`](notebooks/03_PolypPVT_Retraining.ipynb), and the reusable pipeline is [`src/training/m2_pipeline.py`](src/training/m2_pipeline.py). The executed notebook, validation table, and run provenance are archived under [`notebooks/results/`](notebooks/results/). Milestone 1 material and results remain intact. MedSAM (optional) was not undertaken.

### What we changed in the Milestone 1 baseline, and why

The Milestone 1 baseline is the authors' Polyp-PVT. Its official training script keeps the epoch with the best
Dice on the **test** sets, so that model was chosen on the test data.

| Change | Why we expected it to help |
|---|---|
| Choose the epoch (and every option below) on a validation split instead of the test sets | It does not raise the score. It gives a test score that no decision was based on, which the official protocol cannot |
| Loss: BCE + soft Dice instead of the structure loss | Dice optimises the overlap we measure and is not dominated by background pixels when the polyp is small |
| Loss: focal Tversky | Penalises missed polyp pixels more than false alarms and focuses on hard images: fewer missed small or flat polyps |
| Augmentation: paired flips and right-angle rotations | Only 1360 training images, and the endoscope has no fixed orientation: less overfitting, better on other hospitals |
| Input size 288 instead of 352 | Cheaper; a test of how much resolution the model needs |
| Input size 416 | More pixels on small polyps, which the 352-pixel model may lose |

How each change was tested is described in the next sections: one change at a time against the same baseline, same
split, seed, metric and 100-epoch budget; validation selects; the test sets are scored once, for the selected model.

### Validation split and leakage controls

The official training archive contains 900 Kvasir-SEG images and 550 CVC-ClinicDB frames. The M1 materials do not provide verified CVC-ClinicDB video-sequence identifiers, so all 550 ClinicDB frames were retained in training. A fixed-seed (2026) 10% holdout was created from Kvasir-SEG after image/mask pairing, dimension, exact-duplicate, and near-duplicate checks. The resulting split contains 810 Kvasir and 550 ClinicDB training images, plus 90 Kvasir validation images. This gives a Kvasir-only validation estimate; sequence-level ClinicDB validation remains unavailable without verified video IDs.

All six experiment runs used this same split. The five official test datasets were excluded from training, tuning, and checkpoint selection. After validation selection was locked, the test archive was downloaded only for a post-selection overlap audit. The upstream Polyp-PVT test-set checkpoint-selection behavior was bypassed. The final selection was locked using validation dynamic mean Dice (256 thresholds), with validation mean IoU as the tie-breaker. The selected model was then scored once on the five test sets (see *Final test*).

### Post-selection overlap audit

The post-selection audit flagged 49 test images with a nearest training image at 64-bit dHash distance 0–3; none was an exact SHA-256 match. Visual review of all seven contact sheets found several CVC-ClinicDB test/train pairs with the same lesion and camera view across small frame-to-frame changes (for example, stems 353/354 and 429/436). These are consistent with video-sequence overlap, but verified sequence IDs are unavailable, so the sequence assignments remain unconfirmed. Several cross-dataset candidates were visually different images, showing that the dHash threshold alone over-flags similar endoscopy scenes.

Because the ClinicDB sequence overlap is unresolved, the ClinicDB test score is not an independent sequence-level evaluation. The final test below is therefore reported twice, on all test images and without the 49 flagged ones. The audit counts, candidate pairs, and review notes are archived in [`notebooks/results/`](notebooks/results/).

### Controlled experiments and validation results

All runs used the official Polyp-PVT architecture and PVT-v2-B2 pretrained backbone, seed 2026, AdamW (learning rate 1e-4, weight decay 1e-4), batch size 8, up to 100 epochs, global gradient-norm clipping at 0.5, and mixed precision. The fixed learning rate follows the notebook configuration. Each comparison changes one factor from the 352-pixel, original structure-loss, no-augmentation baseline. The original two-output structure loss is retained for the baseline; alternative losses are applied to both output heads. Geometric augmentation applies identical right-angle rotations and horizontal/vertical flips to each image/mask pair. Images use bilinear resizing and masks nearest-neighbor resizing. Sizes are multiples of 32; the upstream per-batch multi-scale resizing is omitted in the size comparison.

| Experiment | Input | Loss | Augmentation | Best epoch | Validation mean Dice | Validation mean IoU | Training time | Status |
|---|---:|---|---|---:|---:|---:|---:|---|
| `baseline_352` | 352 | Structure | None | 92 | 0.916565 | 0.866418 | 1 h 32 min | Complete |
| `loss_bce_dice_352` | 352 | BCE + soft Dice | None | 24 | 0.915268 | 0.865554 | 1 h 31 min | Complete |
| `loss_focal_tversky_352` | 352 | Focal Tversky | None | 77 | 0.913884 | 0.861342 | 1 h 31 min | Complete |
| `augment_flip_rotate_352` | 352 | Structure | Paired flips and right-angle rotations | 74 | 0.914234 | 0.864610 | 1 h 34 min | Complete |
| `size_288` | 288 | Structure | None | 100 | **0.919632** | **0.867804** | 1 h 21 min | Complete |
| `size_416` | 416 | Structure | None | 86 | 0.917901 | 0.867589 | 2 h 02 min | Complete |

The validation-selected checkpoint is `MyDrive/PolypVision_M2/runs/size_288/best.pt` in the Colab Drive folder; it was selected at epoch 100. The result is a validation result only, not a test-set result. The full precision values and recorded training seconds are in [`validation_summary.csv`](notebooks/results/validation_summary.csv).

### Colab environment and reproducibility

The executed run used Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA 13.0, a Tesla T4 GPU, OpenCV 4.14.0, NumPy 2.4.6, pandas 2.2.3, timm 1.0.31, and pysodmetrics 1.6.2. The official Polyp-PVT repository was pinned to commit `cd71fbf9fcd8c32cc0f33699f4e0186073c64dc4`. The notebook preserves the Colab-provided PyTorch/torchvision stack, mounts Drive for persistent archive/checkpoint/log storage, and extracts images to temporary Colab storage. Epoch checkpoints include optimizer and RNG state and allow resuming after runtime disconnection. The exact runtime, split counts, training settings, validation-selected run, and test-evaluation status are recorded in [`run_provenance.json`](notebooks/results/run_provenance.json).

| M2 status | Result |
|---|---|
| Completed validation experiments | 6 / 6 |
| Validation-selected checkpoint | `size_288/best.pt` (epoch 100) |
| Locked validation mean Dice / mean IoU | 0.919632 / 0.867804 |
| Final evaluation on five official test sets | Done once with the re-trained `size_288` (see below) |

### Final test of the selected model

Notebook: [`notebooks/03b_PolypPVT_Final_Test.ipynb`](notebooks/03b_PolypPVT_Final_Test.ipynb) (executed copy and all outputs in
[`notebooks/results/final_test/`](notebooks/results/final_test/)).

**Checkpoint.** The `size_288/best.pt` found in the shared Drive folder was an epoch-19 save (validation Dice 0.908),
not the locked epoch-100 checkpoint (0.9196); the notebook's validation re-check caught this before any test image was
scored. `size_288` was therefore re-trained with the identical recipe (same split manifest, seed 2026, 100 epochs,
`train_experiment` unchanged). Its validation-selected epoch is **56**, validation Dice **0.9184** / IoU 0.8676
(original locked run: 0.9196 / 0.8678), and re-scoring validation reproduces it exactly. GPU training is not
bit-for-bit deterministic, so this is a faithful re-run, not the identical file.

**Test.** One evaluation on the five sets, same preprocessing as validation, same 256-threshold metric as Milestone 1.
Mean Dice (authors' models: Milestone 1 per-image scores):

| Model | Kvasir | ClinicDB | ColonDB | ETIS | CVC-300 | Mean of 5 |
|---|---:|---:|---:|---:|---:|---:|
| PraNet, authors | 0.894 | 0.899 | 0.712 | 0.628 | 0.871 | 0.801 |
| Polyp-PVT, authors (epoch chosen on test) | 0.917 | 0.937 | 0.808 | 0.787 | 0.900 | 0.870 |
| **Polyp-PVT `size_288`, ours (validation-selected)** | **0.899** | **0.889** | **0.782** | **0.706** | **0.871** | **0.829** |

Mean IoU of our model: 0.846 / 0.835 / 0.703 / 0.625 / 0.801 (mean 0.762).

- Our validation-selected Polyp-PVT beats PraNet on average (+0.028), mostly on the unseen hospitals
  (ColonDB +0.071, ETIS +0.077).
- It is 0.041 below the authors' Polyp-PVT. Likely causes: the authors' epoch was chosen on the test sets (optimistic),
  our recipe omits the official multi-scale training and uses batch 8 and 288 px, and the 90-image validation set is
  noisy (validation Dice moves between 0.90 and 0.918 from epoch to epoch).
- **Overlap check.** Without the 49 flagged near-duplicate test images, our mean Dice is 0.831 (ClinicDB 0.886); for the
  authors' models the scores also rise slightly (Polyp-PVT ClinicDB 0.937 → 0.946). The flagged images do not inflate
  the results ([`final_comparison.md`](notebooks/results/final_test/final_comparison.md)).

![final comparison](notebooks/results/final_test/final_comparison.png)

### What we learned

- **No change clearly helped.** The six runs reach validation Dice 0.914–0.920, a spread of 0.006. That is the size of
  the noise: within one run, validation Dice moves by ±0.004 (standard deviation) from epoch to epoch after epoch 60,
  and training `size_288` a second time with identical settings gave 0.9184 instead of 0.9196. `size_288` was selected
  by the rule we fixed in advance, but its +0.003 over the baseline is not evidence that 288 pixels is better.
- **What did not help, and a likely reason.** BCE + Dice, focal Tversky and flip/rotation augmentation all ended
  slightly below the baseline (−0.001 to −0.003, also within noise). The structure loss already contains an overlap
  (IoU) term, so the other losses add little. Augmentation cannot show a benefit on a validation set drawn from the
  same Kvasir images as the training data; its expected benefit is on other hospitals, which validation does not
  measure. The one clear effect of input size is cost: 288 pixels is 12 % faster than 352, 416 is 32 % slower, for
  the same validation score.
- **The validation set is the weak point.** 90 Kvasir images cannot separate differences below about 0.01 Dice, and
  they say nothing about CVC-ClinicDB or unseen hospitals. More validation images, and several seeds per
  configuration, would be needed to rank these options.
- **Against PraNet the gain is real.** Per-image differences on the test sets with a 95 % paired-bootstrap interval:
  +0.071 [+0.048, +0.093] on CVC-ColonDB and +0.077 [+0.040, +0.116] on ETIS, +0.052 [+0.038, +0.068] over all 798
  images. On Kvasir, CVC-ClinicDB and CVC-300 the two models cannot be separated (intervals contain 0).
- **Against the authors' Polyp-PVT we are lower:** −0.041 [−0.052, −0.030] over all images, most on ETIS (−0.081).
  Three things differ at once (the authors' epoch was chosen on the test sets; we train without the official
  multi-scale step, with batch 8 and at 288 pixels), so this run cannot say how much of the gap is the optimistic
  protocol. We did not score our own baseline on the test sets, so we also cannot say whether 288 pixels changed
  the test result.
- **Benchmark caveat.** CVC-ClinicDB test images include near-copies of training frames (same lesion, neighbouring
  video frames), so that test score is closer to a training score than to an independent test.


## Milestone 3 — Contribute

Four questions, each answered for PraNet and Polyp-PVT; method, run instructions and all tables in
[`milestone3/README.md`](milestone3/README.md). Executed notebook with all outputs:
[`milestone3/M3_Train_and_Analysis.ipynb`](milestone3/M3_Train_and_Analysis.ipynb) ([same on Colab](https://colab.research.google.com/drive/1vUbC0TZDjzHNziopJ5StRNOTUmFM0D3K?usp=sharing)).

| | Question | Answer |
|---|---|---|
| A | Other hospitals? | Both models lose accuracy on the three unseen collections; PraNet loses more (mean Dice 0.896 → 0.732, −18 %) than Polyp-PVT (0.927 → 0.832, −10 %) |
| B | 10 / 25 / 50 % of the labels? | Mean Dice PraNet 0.690 / 0.741 / 0.780, Polyp-PVT 0.737 / 0.769 / 0.814: Polyp-PVT is ahead at every fraction (+0.04 to +0.06 per image), and with 10 % of the labels it matches PraNet with 25 %. Both keep 86–89 % of their full-label score with a tenth of the labels and 98 % with half; the unseen collections gain most from more labels |
| C | Where do they fail? | On tiny polyps (< 1 % of the image): PraNet 0.35 Dice and nothing found in 58 % of them, Polyp-PVT 0.64 and 12 %. Blurred and low-contrast images are second: PraNet misses 26–27 % of them, Polyp-PVT 4–6 % |
| D | Do evaluation choices change the ranking? | No: Polyp-PVT is first under all 14 choices and on every test set, and the gap is significant on each set. The choices move the scores themselves by up to 0.06 |

**Results table, baseline against experiments** (mean Dice over the five test sets):

| Model | Labels | Epoch chosen on | Mean of 5 | Seen | Unseen |
|---|---|---|---:|---:|---:|
| PraNet, authors (baseline) | 100 % | – | 0.798 | 0.896 | 0.732 |
| Polyp-PVT, authors (baseline) | 100 % | test sets | 0.870 | 0.927 | 0.832 |
| Polyp-PVT `size_288`, ours (Milestone 2) | 100 % | validation | 0.829 | 0.894 | 0.786 |
| Polyp-PVT, ours | 50 % | validation | 0.814 | 0.880 | 0.770 |
| Polyp-PVT, ours | 25 % | validation | 0.769 | 0.839 | 0.721 |
| Polyp-PVT, ours | 10 % | validation | 0.737 | 0.815 | 0.684 |
| PraNet, ours | 50 % | validation | 0.780 | 0.844 | 0.737 |
| PraNet, ours | 25 % | validation | 0.741 | 0.818 | 0.690 |
| PraNet, ours | 10 % | validation | 0.690 | 0.780 | 0.630 |

**Findings.** The transformer is the better model and the lead is robust: it wins on every test set and under every
evaluation rule, most clearly on other hospitals and on tiny polyps, where PraNet often predicts nothing. Published
numbers are optimistic and fragile: choosing the epoch on the test set, the resize library and the stretching of the
maps all shift scores by 0.005–0.04. Labels can be saved: with half of them PraNet is within noise of the full model and Polyp-PVT 0.015 below it, and
the transformer needs fewer labels than the CNN for the same score (10 % against 25 %).
**What did not work:** none of the Milestone 2 changes (losses, augmentation, input size) beat the noise of the
validation set, and our validation-selected Polyp-PVT stays 0.04 below the authors' model.
**Limitations:** one seed per run; a 90-image Kvasir-only validation set; CVC-ClinicDB video sequences are
reconstructed; "flat" is a contrast proxy; tasks A, C and D are analysed on the authors' models; the 100 % points of the label curves are reference models,
not retrained with the Milestone 3 script.

## References

- Fan et al., *PraNet: Parallel Reverse Attention Network for Polyp Segmentation*, MICCAI 2020 — [arXiv:2006.11392](https://arxiv.org/abs/2006.11392)
- Dong et al., *Polyp-PVT: Polyp Segmentation with Pyramid Vision Transformers*, 2021/2023 — [arXiv:2108.06932](https://arxiv.org/abs/2108.06932)
- Jha et al., *Kvasir-SEG: A Segmented Polyp Dataset* — [arXiv:1911.07069](https://arxiv.org/abs/1911.07069) · [dataset](https://datasets.simula.no/kvasir-seg/)
- CVC-ClinicDB — [polyp.grand-challenge.org](https://polyp.grand-challenge.org/CVCClinicDB/)
- Evaluation audit (2026) — [arXiv:2607.08203](https://arxiv.org/abs/2607.08203)
- Optional: [MedSAM](https://github.com/bowang-lab/MedSAM)
