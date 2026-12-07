"""Milestone 3 helpers (PolypVision).

Used by M3a_Train_and_Test.ipynb (GPU) and M3b_Analysis.ipynb (CPU). Builds on
src/training/m2_pipeline.py: the same split manifest, the same training loop
(validation-only checkpoint selection) and the same 256-threshold mean Dice.

Sections
  1. CVC-ClinicDB video sequences and nested label subsets (10 / 25 / 50 %)
  2. Models: PraNet and Polyp-PVT behind one interface
  3. One-time test scoring that keeps per-image scores and prediction maps
  4. Evaluation-choice audit (task D): extra metrics, ranks, statistics
  5. Failure analysis (task C): image attributes and groups
"""
from __future__ import annotations

import importlib
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TEST_SETS = ["Kvasir", "CVC-ClinicDB", "CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"]
TEST_COUNTS = {"Kvasir": 100, "CVC-ClinicDB": 62, "CVC-ColonDB": 380,
               "ETIS-LaribPolypDB": 196, "CVC-300": 60}
SEEN = ["Kvasir", "CVC-ClinicDB"]                    # same source as the training images
UNSEEN = ["CVC-ColonDB", "ETIS-LaribPolypDB", "CVC-300"]
IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
EXT = {".png", ".jpg", ".jpeg", ".tif", ".bmp"}


def index_by_stem(folder) -> dict:
    return {p.stem: p for p in sorted(Path(folder).iterdir())
            if p.suffix.lower() in EXT and not p.name.startswith(".")}


# ----------------------------------------------------------------------------------------------
# 1. CVC-ClinicDB sequences and nested subsets
# ----------------------------------------------------------------------------------------------
def _dhash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, b in enumerate(bits) if b))


def _hsv_hist(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.resize(bgr, (128, 96)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def clinicdb_sequences(manifest: pd.DataFrame, data_root, dhash_jump: int = 20,
                       hist_min: float = 0.5) -> pd.DataFrame:
    """Group the CVC-ClinicDB training frames into video sequences.

    The frames are numbered in recording order (1..612; the 62 official test frames are missing
    from the training archive). Walking through the frames in number order, a new sequence starts
    where the picture changes abruptly: a large dHash distance to the previous frame or a low
    colour-histogram correlation. Check the result on the contact sheet (contact_sheet()).
    """
    rows = manifest[manifest.source == "CVC-ClinicDB"].copy()
    rows["frame"] = rows.stem.astype(int)
    rows = rows.sort_values("frame").reset_index(drop=True)
    hashes, hists = [], []
    for image in rows.image:
        bgr = cv2.imread(str(Path(data_root) / image))
        if bgr is None:
            raise FileNotFoundError(Path(data_root) / image)
        hashes.append(_dhash(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
        hists.append(_hsv_hist(bgr))
    dist, corr, seq = [np.nan], [np.nan], [0]
    for i in range(1, len(rows)):
        d = (hashes[i] ^ hashes[i - 1]).bit_count()
        c = float(cv2.compareHist(hists[i], hists[i - 1], cv2.HISTCMP_CORREL))
        dist.append(d)
        corr.append(c)
        seq.append(seq[-1] + int(d > dhash_jump or c < hist_min))
    rows["dhash_to_prev"], rows["hist_corr_to_prev"], rows["sequence"] = dist, corr, seq
    return rows[["stem", "frame", "image", "sequence", "dhash_to_prev", "hist_corr_to_prev"]]


def contact_sheet(sequences: pd.DataFrame, data_root, out_png, thumb: int = 96):
    """One row per sequence: first, middle and last frame, with frame numbers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(sequences.groupby("sequence"))
    fig, axes = plt.subplots(len(groups), 3, figsize=(6, 1.55 * len(groups)), squeeze=False)
    for r, (sid, g) in enumerate(groups):
        g = g.sort_values("frame")
        for c, idx in enumerate([0, len(g) // 2, len(g) - 1]):
            row = g.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(Path(data_root) / row.image)), cv2.COLOR_BGR2RGB)
            axes[r, c].imshow(cv2.resize(img, (int(thumb * 4 / 3), thumb)))
            axes[r, c].set_title(f"seq {sid} | frame {row.frame} ({len(g)} fr.)", fontsize=6)
            axes[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def nested_subsets(manifest: pd.DataFrame, sequences: pd.DataFrame,
                   fractions=(0.10, 0.25, 0.50), seed: int = 2026) -> dict:
    """Nested training subsets (10 % in 25 % in 50 %), validation set untouched.

    Kvasir-SEG images are independent: a random fraction. CVC-ClinicDB is sampled by whole video
    sequence (never single frames), in one random sequence order, adding sequences while that brings
    the frame count closer to the target. Both orders are fixed by the seed, so the subsets are nested.
    """
    rng = np.random.default_rng(seed)
    train = manifest[manifest.split == "train"]
    kv = train[train.source == "Kvasir"].reset_index(drop=True)
    cl = train[train.source == "CVC-ClinicDB"].merge(
        sequences[["stem", "sequence"]], on="stem", how="left", validate="one_to_one")
    if cl.sequence.isna().any():
        raise ValueError("ClinicDB training frames without a sequence id")
    kv_order = rng.permutation(len(kv))
    seq_order = rng.permutation(np.sort(cl.sequence.unique()))
    seq_size = cl.sequence.value_counts()
    subsets = {}
    for f in sorted(fractions):
        target, chosen, n = f * len(cl), [], 0
        for s in seq_order:
            if n >= target or (n > 0 and n + seq_size[s] / 2 > target):
                break
            chosen.append(s)
            n += int(seq_size[s])
        part = pd.concat([kv.iloc[kv_order[:round(f * len(kv))]],
                          cl[cl.sequence.isin(chosen)].drop(columns="sequence")], ignore_index=True)
        part["fraction"], part["subset_seed"] = f, seed
        subsets[f] = part
    keys = [set(zip(s.source, s.stem.astype(str))) for _, s in sorted(subsets.items())]
    assert all(a <= b for a, b in zip(keys, keys[1:])), "subsets are not nested"
    return subsets


# ----------------------------------------------------------------------------------------------
# 2. Models
# ----------------------------------------------------------------------------------------------
def _purge_lib():
    for key in [k for k in sys.modules if k == "lib" or k.startswith("lib.")]:
        del sys.modules[key]


def _import_class(repo_dir, module: str, name: str):
    """Both official repositories call their package `lib`; import each one in isolation."""
    _purge_lib()
    sys.path.insert(0, str(repo_dir))
    try:
        return getattr(importlib.import_module(module), name)
    finally:
        sys.path.remove(str(repo_dir))
        _purge_lib()


def patch_pranet(pranet_dir):
    """The pinned PraNet loads its ImageNet backbone from a hard-coded path of the authors' machine.
    Build the backbone without weights instead; make_pranet() loads them from our download."""
    path = Path(pranet_dir) / "lib" / "PraNet_Res2Net.py"
    text = path.read_text()
    old, new = "res2net50_v1b_26w_4s(pretrained=True)", "res2net50_v1b_26w_4s(pretrained=False)"
    if old in text:
        path.write_text(text.replace(old, new))
    elif new not in text:
        raise RuntimeError(f"unexpected {path}")


def _torch():
    import torch
    return torch


def _wrapper_class():  # built lazily, so the CPU analysis notebook does not need torch
    torch = _torch()

    class PraNetForPipeline(torch.nn.Module):
        """PraNet behind the interface of m2_pipeline.

        Training: the four side outputs, each supervised with the structure loss (as MyTrain.py).
        Evaluation: (lateral_map_2, 0), so the pipeline's `P1 + P2` is PraNet's own final output.
        """

        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            maps = self.net(x)
            if self.training:
                return maps
            return maps[3], torch.zeros_like(maps[3])

    return PraNetForPipeline


def make_pranet(pranet_dir, res2net_weights=None, trained_weights=None):
    """PraNet (Res2Net-50 v1b). res2net_weights: ImageNet backbone for training;
    trained_weights: a full PraNet state dict (e.g. the authors' PraNet-19.pth)."""
    torch = _torch()
    patch_pranet(pranet_dir)
    PraNet = _import_class(pranet_dir, "lib.PraNet_Res2Net", "PraNet")
    net = PraNet()
    if res2net_weights is not None:
        state = torch.load(res2net_weights, map_location="cpu")
        state = state.get("state_dict", state)
        missing, unexpected = net.resnet.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"Res2Net weights do not fit, missing keys: {missing[:5]}")
        print(f"Res2Net ImageNet weights loaded ({len(state)} tensors, ignored: {list(unexpected)[:3]})")
    if trained_weights is not None:
        net.load_state_dict(torch.load(trained_weights, map_location="cpu"))
    return _wrapper_class()(net)


def make_pvt(pvt_dir, trained_weights=None):
    """Polyp-PVT; its constructor reads ./pretrained_pth/pvt_v2_b2.pth, so build it inside the repo."""
    import os
    torch = _torch()
    here = os.getcwd()
    os.chdir(pvt_dir)
    try:
        PolypPVT = _import_class(pvt_dir, "lib.pvt", "PolypPVT")
        model = PolypPVT()
    finally:
        os.chdir(here)
    if trained_weights is not None:
        model.load_state_dict(torch.load(trained_weights, map_location="cpu"))
    return model


# ----------------------------------------------------------------------------------------------
# 3. One-time test scoring
# ----------------------------------------------------------------------------------------------
def predict_prob(model, image_bgr, size, out_hw, device, resize="cv2"):
    """Probability map at the mask size (float32 in 0..1).

    resize="cv2": the preprocessing of m2_pipeline (OpenCV bilinear), used to train our models.
    resize="pil": the preprocessing of the official test scripts (PIL bilinear, which low-pass filters
    when it shrinks an image), used to train the authors' models. Every model is scored with the resize
    it was trained with: the authors' PraNet loses 0.02 Dice on ETIS when it is fed OpenCV-resized images.
    """
    torch = _torch()
    import torch.nn.functional as F
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if resize == "pil":
        from PIL import Image
        image = np.asarray(Image.fromarray(rgb).resize((size, size), Image.BILINEAR))
    elif resize == "cv2":
        image = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f"unknown resize: {resize}")
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    with torch.no_grad():
        p1, p2 = model(torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)[None].to(device))
        prob = torch.sigmoid(F.interpolate(p1 + p2, size=out_hw, mode="bilinear", align_corners=False))
    return prob[0, 0].float().cpu().numpy()


def to_uint8(prob):
    return np.clip(prob * 255, 0, 255).astype(np.uint8)


def predict(model, image_bgr, size, out_hw, device, resize="cv2"):
    """Prediction map as m2_pipeline writes it: P1 + P2, bilinear upsampling, sigmoid, x255 (uint8)."""
    return to_uint8(predict_prob(model, image_bgr, size, out_hw, device, resize))


def test_model(model, size, test_root, device, label, maps_zip=None, resize="cv2"):
    """Score once on the five test sets. Returns per-image scores and the per-threshold Dice curves;
    optionally zips the maps.

    dice, iou          256-threshold mean on the 8-bit map, as M2 validation and test (pysodmetrics
                       stretches each map to its own min..max first, like the papers' MATLAB toolbox)
    dice_0.5, iou_0.5  pysodmetrics' binary score: one threshold at 0.5 of the stretched map. For a real
                       0.5 probability threshold use audit_image_metrics()
    dice_stretch       256-threshold mean when the map is stretched before it is rounded to 8 bits, which
                       is what the official test scripts save and what Milestone 1 and the papers report.
                       It differs from `dice` only where the strongest response is a few 1/255 or less:
                       such a map rounds to (almost) nothing here, but is blown up to full range there.
    """
    from py_sod_metrics import DICEHandler, FmeasureV2, IOUHandler
    model.eval()
    frames, curves = [], {}
    archive = zipfile.ZipFile(maps_zip, "w", zipfile.ZIP_STORED) if maps_zip else None
    try:
        for dataset in TEST_SETS:
            root = Path(test_root) / dataset
            images, masks = index_by_stem(root / "images"), index_by_stem(root / "masks")
            if set(images) != set(masks) or len(images) != TEST_COUNTS[dataset]:
                raise ValueError(f"test set {dataset} incomplete")
            dice = DICEHandler(with_dynamic=True, with_adaptive=False, with_binary=True, sample_based=True)
            iou = IOUHandler(with_dynamic=True, with_adaptive=False, with_binary=True, sample_based=True)
            stretched = DICEHandler(with_dynamic=True, with_adaptive=False, with_binary=False, sample_based=True)
            metric = FmeasureV2(metric_handlers={"dice": dice, "iou": iou})
            metric_stretched = FmeasureV2(metric_handlers={"dice": stretched})
            stems = sorted(images)
            for stem in stems:
                gt = cv2.imread(str(masks[stem]), cv2.IMREAD_GRAYSCALE)
                gt = ((gt > 127) * 255).astype(np.uint8)
                prob = predict_prob(model, cv2.imread(str(images[stem])), size, gt.shape, device, resize)
                pred = to_uint8(prob)
                metric.step(pred=pred, gt=gt, normalize=True)
                metric_stretched.step(pred=to_uint8((prob - prob.min()) / (prob.max() - prob.min() + 1e-8)),
                                      gt=gt, normalize=True)
                if archive:
                    archive.writestr(f"{dataset}/{stem}.png", cv2.imencode(".png", pred)[1].tobytes())
            dyn = np.asarray(dice.dynamic_results)
            curves[dataset] = dyn
            frames.append(pd.DataFrame({
                "model": label, "dataset": dataset, "stem": stems,
                "dice": dyn.mean(axis=1), "iou": np.asarray(iou.dynamic_results).mean(axis=1),
                "dice_0.5": np.ravel(dice.binary_results), "iou_0.5": np.ravel(iou.binary_results),
                "dice_stretch": np.asarray(stretched.dynamic_results).mean(axis=1)}))
            print(f"  {label:28s} {dataset:18s} mean Dice {frames[-1].dice.mean():.4f}"
                  f"  (stretched maps {frames[-1].dice_stretch.mean():.4f})")
    finally:
        if archive:
            archive.close()
    return pd.concat(frames, ignore_index=True), curves


def dataset_table(per_image: pd.DataFrame, value="dice") -> pd.DataFrame:
    """model x dataset mean, plus mean of the 5 sets, of the seen and of the unseen sets."""
    t = per_image.pivot_table(index="model", columns="dataset", values=value, aggfunc="mean")[TEST_SETS]
    t["mean_5"] = t[TEST_SETS].mean(axis=1)
    t["seen"] = t[SEEN].mean(axis=1)
    t["unseen"] = t[UNSEEN].mean(axis=1)
    t["gap_seen_minus_unseen"] = t.seen - t.unseen
    return t


# ----------------------------------------------------------------------------------------------
# 4. Evaluation-choice audit
# ----------------------------------------------------------------------------------------------
def _surface(mask):
    """Border pixels of a mask. Outside the image counts as background, so a mask that touches the
    image edge (or fills the image) still has a surface there."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & ~inner.astype(bool)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance in pixels (medpy convention: max of the two
    directed 95th percentiles). Empty prediction with a polyp present: the image diagonal."""
    from scipy.ndimage import distance_transform_edt
    if not gt.any() and not pred.any():
        return 0.0
    if not gt.any() or not pred.any():
        return float(np.hypot(*gt.shape))
    sp, sg = _surface(pred), _surface(gt)
    d_to_g = distance_transform_edt(~sg)[sp]
    d_to_p = distance_transform_edt(~sp)[sg]
    return float(max(np.percentile(d_to_g, 95), np.percentile(d_to_p, 95)))


def audit_image_metrics(maps_zip, test_root, label, low_res: int = 352) -> pd.DataFrame:
    """Per image, from a saved map: Dice/IoU/recall/precision/HD95 at threshold 0.5, the pixel counts
    needed for pooled Dice, and Dice@0.5 scored at low resolution (both maps resized to low_res)."""
    rows = []
    with zipfile.ZipFile(maps_zip) as archive:
        names = set(archive.namelist())
        for dataset in TEST_SETS:
            masks = index_by_stem(Path(test_root) / dataset / "masks")
            for stem, mpath in masks.items():
                key = f"{dataset}/{stem}.png"
                if key not in names:
                    raise KeyError(f"{label}: no map for {key}")
                prob = cv2.imdecode(np.frombuffer(archive.read(key), np.uint8), cv2.IMREAD_GRAYSCALE)
                gt = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) > 127
                pred = prob >= 128
                tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
                gl = cv2.resize(gt.astype(np.uint8), (low_res, low_res), interpolation=cv2.INTER_NEAREST) > 0
                pl = cv2.resize(prob, (low_res, low_res), interpolation=cv2.INTER_LINEAR) >= 128
                tpl = (pl & gl).sum()
                rows.append({
                    "model": label, "dataset": dataset, "stem": stem, "tp": tp, "fp": fp, "fn": fn,
                    "dice_0.5": 2 * tp / max(2 * tp + fp + fn, 1),
                    "recall_0.5": tp / max(tp + fn, 1), "precision_0.5": tp / max(tp + fp, 1),
                    "hd95_0.5": hd95(pred, gt),
                    "dice_0.5_lowres": 2 * tpl / max(pl.sum() + gl.sum(), 1),
                    "empty_prediction": not pred.any(),
                })
    return pd.DataFrame(rows)


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def paired_tests(per_image: pd.DataFrame, pairs, value="dice", n_boot=2000, seed=2026) -> pd.DataFrame:
    """For each pair (A, B) and each test set: mean difference A - B, bootstrap 95 % CI over images,
    paired Wilcoxon signed-rank p-value, Benjamini-Hochberg q-value over all tests."""
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(seed)
    wide = per_image.pivot_table(index=["dataset", "stem"], columns="model", values=value)
    rows = []
    for a, b in pairs:
        for dataset in TEST_SETS + ["all 798 images"]:
            sub = wide if dataset.startswith("all") else wide.loc[dataset]
            d = (sub[a] - sub[b]).dropna().to_numpy()
            boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
            p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
            rows.append({"A": a, "B": b, "dataset": dataset, "n": len(d), "mean_diff_A_minus_B": d.mean(),
                         "ci95_low": np.percentile(boot, 2.5), "ci95_high": np.percentile(boot, 97.5),
                         "wilcoxon_p": p})
    out = pd.DataFrame(rows)
    out["q_fdr"] = benjamini_hochberg(out.wilcoxon_p)
    out["significant_q<0.05"] = out.q_fdr < 0.05
    return out


# ----------------------------------------------------------------------------------------------
# 5. Failure analysis
# ----------------------------------------------------------------------------------------------
def image_attributes(test_root) -> pd.DataFrame:
    """Per test image: polyp size, blur and contrast (a proxy for flat polyps).

    polyp_fraction   ground-truth area / image area
    n_polyps         connected components of the mask
    blur_lapvar      variance of the Laplacian of the grey frame (low = blurred)
    blur_lapvar_roi  the same inside the polyp bounding box (+20 % margin)
    contrast_dE      CIELAB colour distance between the polyp and a ring of tissue around it
                     (low = the polyp looks like its surroundings; flat polyps tend to be low)
    edge_strength    mean Sobel gradient along the polyp border (low = no clear raised edge)
    """
    rows = []
    for dataset in TEST_SETS:
        root = Path(test_root) / dataset
        images, masks = index_by_stem(root / "images"), index_by_stem(root / "masks")
        for stem in sorted(images):
            bgr = cv2.imread(str(images[stem]))
            gt = cv2.imread(str(masks[stem]), cv2.IMREAD_GRAYSCALE) > 127
            if bgr.shape[:2] != gt.shape:
                bgr = cv2.resize(bgr, gt.shape[::-1])
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            area = int(gt.sum())
            row = {"dataset": dataset, "stem": stem, "height": gt.shape[0], "width": gt.shape[1],
                   "polyp_fraction": area / gt.size,
                   "n_polyps": cv2.connectedComponents(gt.astype(np.uint8))[0] - 1,
                   "blur_lapvar": float(lap.var())}
            if area:
                ys, xs = np.where(gt)
                my, mx = int(0.2 * (np.ptp(ys) + 1)), int(0.2 * (np.ptp(xs) + 1))
                y0, y1 = max(ys.min() - my, 0), min(ys.max() + my + 1, gt.shape[0])
                x0, x1 = max(xs.min() - mx, 0), min(xs.max() + mx + 1, gt.shape[1])
                row["blur_lapvar_roi"] = float(lap[y0:y1, x0:x1].var())
                width = max(3, int(0.15 * np.sqrt(area)))
                ring = cv2.dilate(gt.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool) & ~gt
                lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
                row["contrast_dE"] = float(np.linalg.norm(lab[gt].mean(0) - lab[ring].mean(0))) if ring.any() else np.nan
                gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
                row["edge_strength"] = float(np.hypot(gx, gy)[_surface(gt)].mean())
            rows.append(row)
    return pd.DataFrame(rows)


SIZE_BINS = [0, 0.01, 0.05, 0.15, 1.01]
SIZE_LABELS = ["tiny <1%", "small 1-5%", "medium 5-15%", "large >15%"]


def add_groups(attrs: pd.DataFrame) -> pd.DataFrame:
    """Size bins (fixed) and terciles over all 798 test images for blur and contrast."""
    a = attrs.copy()
    a["size_group"] = pd.cut(a.polyp_fraction, SIZE_BINS, labels=SIZE_LABELS, right=False)
    a["blur_group"] = pd.qcut(a.blur_lapvar, 3, labels=["blurred (low 1/3)", "medium", "sharp (high 1/3)"])
    a["contrast_group"] = pd.qcut(a.contrast_dE, 3, labels=["low contrast / flat-like (low 1/3)",
                                                            "medium", "high contrast"])
    return a


def failure_type(row) -> str:
    """Error type at threshold 0.5."""
    if row["dice_0.5"] >= 0.8:
        return "good (Dice>=0.8)"
    if row["dice_0.5"] >= 0.5:
        return "partial (0.5-0.8)"
    if row["empty_prediction"]:
        return "missed: nothing predicted"
    if row["tp"] == 0:
        return "missed: wrong location"
    if row["recall_0.5"] < 0.5 <= row["precision_0.5"]:
        return "under-segmented"
    if row["precision_0.5"] < 0.5 <= row["recall_0.5"]:
        return "over-segmented / false positives"
    return "poor overlap"
