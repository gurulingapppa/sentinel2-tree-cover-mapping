"""
exp_texture_gate.py
-----------------------
Tests whether a local-NDVI-texture (spatial heterogeneity) gate can recover
the precision lost by the green-duration rescue branch, on cached Bundi
data. Hypothesis: natural forest canopy is a heterogeneous mosaic (mixed
species/ages/gaps) so neighboring pixels' NDVI varies more; horticulture/
orchards are a uniform single-species grid so neighboring pixels look more
alike. Gating the duration-rescue branch on HIGH local texture should drop
the uniform-canopy false positives (orchards) while keeping heterogeneous
natural canopy (including dry-deciduous forest).

Compares against the already-known numbers on this same Bundi AOI:
  NDVI-only baseline (no rescue)  : OA=0.7433  Kappa=0.4867  IoU=0.5549  Prec=0.6400  Rec=0.8067
  Green-duration rescue (no gate) : OA=0.7400  Kappa=0.48    IoU=0.5155  Prec=0.5533  Rec=0.8830
"""
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from treecover.local_classify import (
    fill_and_smooth, otsu_threshold_np, rolling_max_smooth,
    detect_bimodal_cropping, classify_green_duration,
    compute_persistence_features, compute_texture_feature,
    classify_green_duration_rescue_textured, _load_aligned,
)

from treecover import config
OUT = config.OUTPUT_DIR
DW_PATH = f"{OUT}/bundi_forest_verified_2025_dw_prob.tif"
NDVI_PATH = f"{OUT}/bundi_forest_verified_2025_ndvi_36_raw.tif"
WC_PATH = f"{OUT}/bundi_forest_verified_2025_wc_tree.tif"

t0 = time.time()
print("Loading cached raw NDVI + DW prob...")
with rasterio.open(NDVI_PATH) as src:
    ndvi_raw = src.read().astype(np.float32)
    ref_transform, ref_crs, ref_shape = src.transform, src.crs, src.shape
dw_prob = _load_aligned(DW_PATH, ref_transform, ref_crs, ref_shape, dtype=np.float32)
print(f"  ({time.time()-t0:.1f}s)")

print("Gap-filling + baseline persistence (rolling-mean+Gaussian)...")
ndvi_filled_baseline = fill_and_smooth(ndvi_raw, rolling_window=3, gaussian_sigma=1.0)
ndvi_min, _, ndvi_amp = compute_persistence_features(ndvi_filled_baseline)
min_thr = otsu_threshold_np(ndvi_min)
amp_thr = otsu_threshold_np(ndvi_amp)
print(f"  min_thr={min_thr:.4f}  amp_thr={amp_thr:.4f}  ({time.time()-t0:.1f}s)")

print("Rolling-max smoothing + bimodal detection + green-duration (rescue branch inputs)...")
ndvi_gapfilled = fill_and_smooth(ndvi_raw, rolling_window=1, gaussian_sigma=0)
ndvi_rollmax = rolling_max_smooth(ndvi_gapfilled, window=3)
is_bimodal, prom_thr = detect_bimodal_cropping(ndvi_rollmax)
is_tree_duration, duration_thr = classify_green_duration(ndvi_rollmax, is_bimodal)
print(f"  prominence_thr={prom_thr:.4f}  bimodal_fraction={is_bimodal.mean():.4f}  "
      f"duration_thr={duration_thr:.4f}  ({time.time()-t0:.1f}s)")

print("Computing texture feature (local NDVI heterogeneity, window=5)...")
ndvi_peak = np.nanmax(ndvi_rollmax, axis=0)
texture_std = compute_texture_feature(ndvi_peak, window=5)
print(f"  texture_std range: [{np.nanmin(texture_std):.4f}, {np.nanmax(texture_std):.4f}]  "
      f"mean={np.nanmean(texture_std):.4f}  ({time.time()-t0:.1f}s)")

print("Classifying (texture-gated rescue)...")
final_textured, texture_thr = classify_green_duration_rescue_textured(
    ndvi_min, ndvi_amp, min_thr, amp_thr, is_tree_duration, texture_std)
print(f"  texture_thr={texture_thr:.4f}  tree_fraction={final_textured.mean():.4f}  ({time.time()-t0:.1f}s)")

# Apply the same DW confidence gate as classify() does -- confident DW
# pixels stand regardless, only the uncertain band uses our rescue logic.
from treecover import config
final = np.zeros(dw_prob.shape, dtype=np.uint8)
final[dw_prob >= config.DW_HIGH_CONF] = 1
uncertain = (dw_prob > config.DW_LOW_CONF) & (dw_prob < config.DW_HIGH_CONF)
final[uncertain] = final_textured[uncertain]

print("Loading + aligning ESA WorldCover reference...")
wc_tree = np.zeros(ref_shape, dtype=np.uint8)
with rasterio.open(WC_PATH) as src:
    reproject(source=rasterio.band(src, 1), destination=wc_tree,
              dst_transform=ref_transform, dst_crs=ref_crs, resampling=Resampling.nearest)

from sklearn.metrics import (
    confusion_matrix, accuracy_score, cohen_kappa_score,
    precision_recall_fscore_support, jaccard_score,
)

rng = np.random.default_rng(42)
rows = []
for cls in [0, 1]:
    idx = np.argwhere(final == cls)
    chosen = idx[rng.choice(len(idx), size=min(150, len(idx)), replace=False)]
    for r, c in chosen:
        rows.append({"pred": int(final[r, c]), "wc_tree": int(wc_tree[r, c])})
df = pd.DataFrame(rows)
y_true, y_pred = df["wc_tree"], df["pred"]

oa = accuracy_score(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred)
iou = jaccard_score(y_true, y_pred, pos_label=1, zero_division=0)
precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\n" + "=" * 70)
print("TEXTURE-GATED GREEN-DURATION RESCUE vs ESA WorldCover")
print("=" * 70)
print(f"OA={oa:.4f}  Kappa={kappa:.4f}  TreeIoU={iou:.4f}  n={len(df)}")
print(f"Tree  -- Precision: {precision[1]:.4f}  Recall: {recall[1]:.4f}  F1: {f1[1]:.4f}")
print(f"Non-tree -- Precision: {precision[0]:.4f}  Recall: {recall[0]:.4f}  F1: {f1[0]:.4f}")
print("Confusion matrix (rows=reference, cols=predicted):")
print(f"                 Pred: Non-tree   Pred: Tree")
print(f"Ref: Non-tree    {cm[0,0]:>12}   {cm[0,1]:>10}")
print(f"Ref: Tree        {cm[1,0]:>12}   {cm[1,1]:>10}")

print("\nFor comparison (known results, same Bundi AOI, same validation method):")
print("  NDVI-only baseline (no rescue)       : OA=0.7433  Kappa=0.4867  IoU=0.5549  Prec=0.6400  Rec=0.8067")
print("  Green-duration rescue (no texture gate): OA=0.7400  Kappa=0.48    IoU=0.5155  Prec=0.5533  Rec=0.8830")
print(f"  Texture-gated green-duration rescue (NEW): OA={oa:.4f}  Kappa={kappa:.4f}  IoU={iou:.4f}  "
      f"Prec={precision[1]:.4f}  Rec={recall[1]:.4f}")
print(f"\nTOTAL TIME: {time.time()-t0:.1f}s")
