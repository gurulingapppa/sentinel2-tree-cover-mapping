"""
exp_greenduration_rescue_hybrid.py
--------------------------------------
Tests the green-duration method as a RESCUE BRANCH inside the real
DW-gated hybrid pipeline (not a full DW replacement, which was already
tested and confirmed worse -- see exp_greenduration_variants.py), on
cached Bundi data. Compares against:
  - the known NDVI-only hybrid baseline: 74.3% OA / 0.49 Kappa / 0.55 IoU
  - the known SAR-rescue hybrid: 73.7% / 0.47 / 0.52
  - the known terrain-rescue hybrid: 71.0% / 0.42 / 0.48
"""
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from treecover.local_classify import run_local

from treecover import config
OUT = config.OUTPUT_DIR
DW_PATH = f"{OUT}/bundi_forest_verified_2025_dw_prob.tif"
NDVI_PATH = f"{OUT}/bundi_forest_verified_2025_ndvi_36_raw.tif"
WC_PATH = f"{OUT}/bundi_forest_verified_2025_wc_tree.tif"
OUT_PATH = f"{OUT}/bundi_forest_verified_2025_local_gdrescue_tree_cover.tif"

t0 = time.time()
print("Running run_local() with use_green_duration=True (DW-gated hybrid + rescue branch)...")
result = run_local(DW_PATH, NDVI_PATH, OUT_PATH, use_green_duration=True)
print(result)
print(f"  ({time.time()-t0:.1f}s)")

with rasterio.open(OUT_PATH) as src:
    pred = src.read(1)
    ref_transform, ref_crs, ref_shape = src.transform, src.crs, src.shape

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
    idx = np.argwhere(pred == cls)
    chosen = idx[rng.choice(len(idx), size=min(150, len(idx)), replace=False)]
    for r, c in chosen:
        rows.append({"pred": int(pred[r, c]), "wc_tree": int(wc_tree[r, c])})
df = pd.DataFrame(rows)
y_true, y_pred = df["wc_tree"], df["pred"]

oa = accuracy_score(y_true, y_pred)
kappa = cohen_kappa_score(y_true, y_pred)
iou = jaccard_score(y_true, y_pred, pos_label=1, zero_division=0)
precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\n" + "=" * 70)
print("GREEN-DURATION RESCUE BRANCH (DW-gated hybrid) vs ESA WorldCover")
print("=" * 70)
print(f"OA={oa:.4f}  Kappa={kappa:.4f}  TreeIoU={iou:.4f}  n={len(df)}")
print(f"Tree  -- Precision: {precision[1]:.4f}  Recall: {recall[1]:.4f}  F1: {f1[1]:.4f}")
print(f"Non-tree -- Precision: {precision[0]:.4f}  Recall: {recall[0]:.4f}  F1: {f1[0]:.4f}")
print("Confusion matrix (rows=reference, cols=predicted):")
print(f"                 Pred: Non-tree   Pred: Tree")
print(f"Ref: Non-tree    {cm[0,0]:>12}   {cm[0,1]:>10}")
print(f"Ref: Tree        {cm[1,0]:>12}   {cm[1,1]:>10}")

print("\nFor comparison (known results, same Bundi AOI, same validation method):")
print("  NDVI-only hybrid (no rescue)     : OA=0.743  Kappa=0.49  IoU=0.55")
print("  SAR-rescue hybrid                 : OA=0.737  Kappa=0.47  IoU=0.52")
print("  Terrain-rescue hybrid             : OA=0.710  Kappa=0.42  IoU=0.48")
print(f"  Green-duration-rescue hybrid (NEW): OA={oa:.3f}  Kappa={kappa:.2f}  IoU={iou:.2f}")
print(f"\nTOTAL TIME: {time.time()-t0:.1f}s")
