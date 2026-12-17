"""
exp_greenduration_variants.py
---------------------------------
One-off comparison script (not part of the production pipeline) answering
three open questions from the green-duration-alone test (2025-10-27, Bundi,
OA 62.0%/Kappa 0.24/IoU 0.26 vs the NDVI-only baseline's 74.3%/0.49/0.55):

  1. Is rolling-MAX smoothing actually the right choice, or does rolling-MEAN
     do better? (max can inflate green_days_fraction for seasonal/marginal
     vegetation, not just heal cloud noise -- see rolling_max_smooth()'s
     docstring in local_classify.py)
  2. Does ORing the green-duration rescue with the existing min/amplitude
     persistence rule recover precision while keeping some recall gain?
     (AND was considered and rejected by reasoning -- see
     classify_green_duration_rescue()'s docstring)
  3. Report honestly against the same WorldCover reference, same stratified-
     sampling methodology as every other experiment this session.

Reuses cached Bundi data -- no re-download. Gap-filling (the "cloud filling"
step) runs ONCE and is shared by both smoothing variants.
"""
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from treecover.local_classify import (
    fill_and_smooth, otsu_threshold_np, rolling_max_smooth, rolling_mean_smooth,
    detect_bimodal_cropping, compute_green_duration_feature, classify_green_duration,
    classify_green_duration_rescue, compute_persistence_features,
)

from treecover import config
OUT = config.OUTPUT_DIR
NDVI_PATH = f"{OUT}/bundi_forest_verified_2025_ndvi_36_raw.tif"
WC_PATH = f"{OUT}/bundi_forest_verified_2025_wc_tree.tif"

t0 = time.time()
print("Loading cached raw NDVI stack...")
with rasterio.open(NDVI_PATH) as src:
    ndvi_raw = src.read().astype(np.float32)
    ref_transform, ref_crs, ref_shape = src.transform, src.crs, src.shape
print(f"  shape={ndvi_raw.shape}  ({time.time()-t0:.1f}s)")

print("Loading + aligning ESA WorldCover reference...")
wc_tree = np.zeros(ref_shape, dtype=np.uint8)
with rasterio.open(WC_PATH) as src:
    reproject(source=rasterio.band(src, 1), destination=wc_tree,
              dst_transform=ref_transform, dst_crs=ref_crs, resampling=Resampling.nearest)

print(f"Gap-filling raw NDVI ONCE (shared by both smoothing variants)... ({time.time()-t0:.1f}s)")
ndvi_gapfilled = fill_and_smooth(ndvi_raw, rolling_window=1, gaussian_sigma=0)
print(f"  done ({time.time()-t0:.1f}s)")

print(f"Computing baseline persistence rule (rolling-mean+Gaussian, matches original 74.3% run)...")
ndvi_filled_baseline = fill_and_smooth(ndvi_raw, rolling_window=3, gaussian_sigma=1.0)
ndvi_min, ndvi_max_b, ndvi_amp = compute_persistence_features(ndvi_filled_baseline)
min_thr = otsu_threshold_np(ndvi_min)
amp_thr = otsu_threshold_np(ndvi_amp)
is_tree_persistence_baseline = (ndvi_min >= min_thr) & (ndvi_amp <= amp_thr)
print(f"  min_thr={min_thr:.4f}  amp_thr={amp_thr:.4f}  ({time.time()-t0:.1f}s)")


def run_variant(name, ndvi_smoothed):
    print(f"\n=== Variant: {name} ===")
    print(f"  Detecting bimodal (double-cropped) pixels...  ({time.time()-t0:.1f}s)")
    is_bimodal, prom_thr = detect_bimodal_cropping(ndvi_smoothed)
    print(f"    prominence_thr={prom_thr:.4f}  bimodal_fraction={is_bimodal.mean():.4f}")

    print(f"  Computing green-duration feature...  ({time.time()-t0:.1f}s)")
    green_days_fraction, green_thr = compute_green_duration_feature(ndvi_smoothed)
    print(f"    green_thr={green_thr:.4f}")

    is_tree_duration, duration_thr = classify_green_duration(ndvi_smoothed, is_bimodal, green_days_fraction)
    print(f"    duration_thr={duration_thr:.4f}  tree_fraction(duration-alone)={is_tree_duration.mean():.4f}")

    is_tree_rescue = classify_green_duration_rescue(ndvi_min, ndvi_amp, min_thr, amp_thr, is_tree_duration)
    print(f"    tree_fraction(rescue-OR)={is_tree_rescue.mean():.4f}")

    return {
        "duration_alone": is_tree_duration.astype(np.uint8),
        "rescue_or": is_tree_rescue.astype(np.uint8),
    }


results = {}
results["max"] = run_variant("rolling-MAX (window=3)", rolling_max_smooth(ndvi_gapfilled, window=3))
results["mean"] = run_variant("rolling-MEAN (window=3)", rolling_mean_smooth(ndvi_gapfilled, window=3))

print(f"\nTotal pipeline time (both variants, shared gap-fill): {time.time()-t0:.1f}s")

# ---- Validation: stratified sample by predicted class, same as validate_tree_cover.py ----
from sklearn.metrics import (
    confusion_matrix, accuracy_score, cohen_kappa_score,
    precision_recall_fscore_support, jaccard_score,
)


def validate(pred, label, n_per_class=150, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cls in [0, 1]:
        idx = np.argwhere(pred == cls)
        if len(idx) == 0:
            continue
        chosen = idx[rng.choice(len(idx), size=min(n_per_class, len(idx)), replace=False)]
        for r, c in chosen:
            rows.append({"pred": int(pred[r, c]), "wc_tree": int(wc_tree[r, c])})
    df = pd.DataFrame(rows)
    y_true, y_pred = df["wc_tree"], df["pred"]
    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    iou = jaccard_score(y_true, y_pred, pos_label=1, zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    print(f"\n--- {label} ---")
    print(f"  OA={oa:.4f}  Kappa={kappa:.4f}  TreeIoU={iou:.4f}  "
          f"TreePrecision={precision[1]:.4f}  TreeRecall={recall[1]:.4f}  n={len(df)}")
    return {"label": label, "oa": oa, "kappa": kappa, "iou": iou,
            "precision": precision[1], "recall": recall[1]}


print("\n" + "=" * 70)
print("VALIDATION (ESA WorldCover, stratified sample, 150/class)")
print("=" * 70)

summary = []
summary.append(validate(is_tree_persistence_baseline.astype(np.uint8), "BASELINE: NDVI-only persistence (known: 74.3%/0.49/0.55)"))
for variant_name, outputs in results.items():
    summary.append(validate(outputs["duration_alone"], f"Green-duration ALONE, rolling-{variant_name}"))
    summary.append(validate(outputs["rescue_or"], f"RESCUE-OR (persistence | duration), rolling-{variant_name}"))

print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
print(f"{'Method':<55} {'OA':>7} {'Kappa':>7} {'IoU':>7} {'Prec':>7} {'Recall':>7}")
for s in summary:
    print(f"{s['label']:<55} {s['oa']:>7.4f} {s['kappa']:>7.4f} {s['iou']:>7.4f} {s['precision']:>7.4f} {s['recall']:>7.4f}")

print(f"\nTOTAL TIME: {time.time()-t0:.1f}s")
