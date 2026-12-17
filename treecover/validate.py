"""
validate_tree_cover.py
------------------------
Accuracy assessment for the tree-cover classifier, following the standard
remote-sensing good-practice protocol (Olofsson et al. 2014, "Good practices
for estimating area and assessing accuracy of land change", Remote Sensing
of Environment) -- stratified random sampling by predicted class, confusion
matrix, and the standard accuracy metrics used to validate products like
Hansen Global Forest Change and ESA WorldCover.

IMPORTANT -- what counts as "independent" here:
  - ESA WorldCover (ESA/WorldCover/v200) is a genuinely independent reference:
    it is never used anywhere in our classification, so comparing against it
    is a real accuracy check.
  - Dynamic World is NOT fully independent: it directly supplies our
    classifier's high/low-confidence pixels (they are literally copied from
    it). Comparing against Dynamic World on THOSE pixels is circular -- it
    only tells you something new on the uncertain-band pixels, where our
    persistence/signature logic made the actual decision. Both numbers are
    reported, clearly labeled, so this distinction isn't lost.

Usage:
    python -m treecover.validate --aoi /path/to/district.shp --year 2024
    python -m treecover.validate --aoi /path/to/district.shp --year 2024 --mode merged --n 500

Outputs (in config.OUTPUT_DIR, or --out):
  <tag>_<year>_<mode>_validation_points.csv   -- every sampled point + predicted/reference labels
  <tag>_<year>_<mode>_accuracy_report.txt     -- confusion matrix + metrics, human-readable
"""
import os
import argparse
import ee
import pandas as pd
import numpy as np
import rasterio
from sklearn.metrics import (
    confusion_matrix, accuracy_score, cohen_kappa_score,
    precision_recall_fscore_support, jaccard_score,
)

from . import config
from .pipeline import init_ee, load_aoi, monitor_window, hybrid_classify, run_local, export_raster


def get_esa_worldcover_tree_mask(aoi_geom):
    wc = ee.ImageCollection(config.ESA_WORLDCOVER).first().select("Map")
    return wc.eq(config.WORLDCOVER_TREE_CLASS).rename("wc_tree").clip(aoi_geom)


def stratified_sample(final_image, reference_bands, aoi_geom, n_per_class, scale=config.EXPORT_SCALE_M, seed=42):
    """EE-native stratified sampling by our classifier's own predicted class
    (balanced tree/non-tree points, not a prevalence-biased simple random
    sample) -- standard practice per Olofsson et al. 2014."""
    sample_img = final_image.rename("pred").addBands(reference_bands)
    fc = sample_img.stratifiedSample(
        numPoints=n_per_class,
        classBand="pred",
        region=aoi_geom,
        scale=scale,
        seed=seed,
        classValues=[0, 1],
        classPoints=[n_per_class, n_per_class],
        geometries=True,
    )
    rows = fc.getInfo()["features"]
    out = []
    for r in rows:
        props = r["properties"]
        lon, lat = r["geometry"]["coordinates"]
        props["lon"] = lon
        props["lat"] = lat
        out.append(props)
    return pd.DataFrame(out)


def compute_metrics(y_true, y_pred, label):
    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    iou_tree = jaccard_score(y_true, y_pred, pos_label=1, zero_division=0)

    lines = [
        f"--- Accuracy vs {label} ---",
        f"Overall Accuracy   : {oa:.4f}",
        f"Cohen's Kappa       : {kappa:.4f}",
        f"Tree-class IoU      : {iou_tree:.4f}",
        "",
        "Confusion matrix (rows=reference, cols=predicted):",
        "                 Pred: Non-tree   Pred: Tree",
        f"Ref: Non-tree    {cm[0,0]:>12}   {cm[0,1]:>10}",
        f"Ref: Tree        {cm[1,0]:>12}   {cm[1,1]:>10}",
        "",
        "Per-class (Producer's = recall, User's = precision):",
        f"  Non-tree  -- User's: {precision[0]:.4f}  Producer's: {recall[0]:.4f}  F1: {f1[0]:.4f}  n={support[0]}",
        f"  Tree      -- User's: {precision[1]:.4f}  Producer's: {recall[1]:.4f}  F1: {f1[1]:.4f}  n={support[1]}",
        "",
    ]
    return "\n".join(lines), {"overall_accuracy": oa, "kappa": kappa, "tree_iou": iou_tree}


def run_validation(aoi_path, start_year, mode="hybrid", n_per_class=250, out_dir=None):
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    init_ee()

    gdf, aoi_geom = load_aoi(aoi_path)
    start, end = monitor_window(start_year)
    print(f"AOI: {aoi_path}  |  Window: {start} -> {end}  |  Mode: {mode}")

    print("Running classifier...")
    result = hybrid_classify(aoi_geom, start, end, mode=mode)

    print("Loading ESA WorldCover reference (independent) + Dynamic World argmax (consistency check)...")
    wc_tree = get_esa_worldcover_tree_mask(aoi_geom)
    dw_argmax_tree = result["dw_prob"].gte(0.5).rename("dw_tree")
    reference_bands = ee.Image.cat([wc_tree, dw_argmax_tree])

    print(f"Drawing stratified sample ({n_per_class} points/class)...")
    df = stratified_sample(result["final"], reference_bands, aoi_geom, n_per_class)
    df = df.dropna(subset=["pred", "wc_tree", "dw_tree"])
    print(f"  {len(df)} valid sample points collected")

    tag = os.path.splitext(os.path.basename(aoi_path))[0]
    csv_path = os.path.join(out_dir, f"{tag}_{start_year}_{mode}_validation_points.csv")
    df.to_csv(csv_path, index=False)

    report_lines = [
        f"TREE COVER ACCURACY REPORT",
        f"AOI: {aoi_path}",
        f"Year window: {start} -> {end}   Mode: {mode}   Sample: {len(df)} points (stratified by predicted class)",
        f"Reference: ESA WorldCover v200 (independent) + Dynamic World argmax (consistency check only -- not independent)",
        "=" * 70,
        "",
    ]
    metrics_all = {}
    wc_report, wc_metrics = compute_metrics(df["wc_tree"].astype(int), df["pred"].astype(int), "ESA WorldCover (independent reference)")
    report_lines.append(wc_report)
    metrics_all["vs_esa_worldcover"] = wc_metrics

    dw_report, dw_metrics = compute_metrics(df["dw_tree"].astype(int), df["pred"].astype(int), "Dynamic World argmax (NOT independent -- consistency check)")
    report_lines.append(dw_report)
    metrics_all["vs_dynamic_world"] = dw_metrics

    report_text = "\n".join(report_lines)
    report_path = os.path.join(out_dir, f"{tag}_{start_year}_{mode}_accuracy_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {report_path}")
    return {"points_csv": csv_path, "report": report_path, "metrics": metrics_all}


def run_validation_local(aoi_path, start_year, n_per_class=250, out_dir=None, seed=42):
    """Validation for --mode local. Avoids Earth Engine's stratifiedSample
    server call (same class of bottleneck as the fully-server-side
    classification path) by sampling locally in numpy against already-
    exported, pixel-aligned local rasters: the local classification output,
    the Dynamic World baseline (reused from the classification run), and a
    freshly-exported ESA WorldCover tree mask (the one genuinely independent
    reference -- see module docstring)."""
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    init_ee()

    gdf, aoi_geom = load_aoi(aoi_path)
    tag = os.path.splitext(os.path.basename(aoi_path))[0]

    final_path = os.path.join(out_dir, f"{tag}_{start_year}_local_tree_cover.tif")
    dw_path = os.path.join(out_dir, f"{tag}_{start_year}_dw_prob.tif")
    if not (os.path.exists(final_path) and os.path.exists(dw_path)):
        print("Classification outputs not found -- running local classification first...")
        run_local(aoi_path, start_year, out_dir)

    wc_path = os.path.join(out_dir, f"{tag}_{start_year}_wc_tree.tif")
    print("Exporting ESA WorldCover reference (independent)...")
    wc_tree = get_esa_worldcover_tree_mask(aoi_geom)
    export_raster(wc_tree, aoi_geom, wc_path, n_bands=1, bytes_per_pixel_band=1)  # boolean class comparison

    with rasterio.open(final_path) as src:
        pred = src.read(1)
        ref_transform = src.transform
        ref_crs = src.crs
        ref_shape = src.shape

    with rasterio.open(dw_path) as src:
        dw_prob = src.read(1)

    # CRITICAL: dw_prob/wc_tree and pred are each tiled+mosaicked independently
    # (different n_side per export, since bytes_per_pixel differs by type) --
    # confirmed directly that this produces measurably different origins/shapes
    # across "the same" AOI (up to ~7m offset, a full row difference), which
    # silently corrupts every pixel-by-pixel comparison (a near-zero Kappa
    # despite plausible aggregate stats is exactly that signature). Reproject
    # every reference onto pred's EXACT grid instead of assuming independently
    # tiled exports happen to land on the same pixels -- they don't.
    from rasterio.warp import reproject, Resampling
    wc_tree_arr = np.zeros(ref_shape, dtype=np.uint8)
    with rasterio.open(wc_path) as src:
        reproject(source=rasterio.band(src, 1), destination=wc_tree_arr,
                  dst_transform=ref_transform, dst_crs=ref_crs, dst_resolution=None,
                  resampling=Resampling.nearest)

    if dw_prob.shape != ref_shape:
        dw_prob_aligned = np.zeros(ref_shape, dtype=np.float64)
        with rasterio.open(dw_path) as src:
            reproject(source=rasterio.band(src, 1), destination=dw_prob_aligned,
                      dst_transform=ref_transform, dst_crs=ref_crs, dst_resolution=None,
                      resampling=Resampling.nearest)
        dw_prob = dw_prob_aligned

    shape = ref_shape

    dw_tree_arr = (dw_prob >= 0.5).astype(int)

    rng = np.random.default_rng(seed)
    rows = []
    for cls in [0, 1]:
        idx = np.argwhere(pred == cls)
        if len(idx) == 0:
            continue
        chosen = idx[rng.choice(len(idx), size=min(n_per_class, len(idx)), replace=False)]
        for r, c in chosen:
            rows.append({"row": int(r), "col": int(c), "pred": int(pred[r, c]),
                         "wc_tree": int(wc_tree_arr[r, c]), "dw_tree": int(dw_tree_arr[r, c])})
    df = pd.DataFrame(rows)
    print(f"  {len(df)} sample points collected")

    csv_path = os.path.join(out_dir, f"{tag}_{start_year}_local_validation_points.csv")
    df.to_csv(csv_path, index=False)

    report_lines = [
        "TREE COVER ACCURACY REPORT",
        f"AOI: {aoi_path}",
        f"Year: {start_year}   Mode: local   Sample: {len(df)} points (stratified by predicted class)",
        "Reference: ESA WorldCover v200 (independent) + Dynamic World argmax (consistency check only -- not independent)",
        "=" * 70,
        "",
    ]
    metrics_all = {}
    wc_report, wc_metrics = compute_metrics(df["wc_tree"], df["pred"], "ESA WorldCover (independent reference)")
    report_lines.append(wc_report)
    metrics_all["vs_esa_worldcover"] = wc_metrics
    dw_report, dw_metrics = compute_metrics(df["dw_tree"], df["pred"], "Dynamic World argmax (NOT independent -- consistency check)")
    report_lines.append(dw_report)
    metrics_all["vs_dynamic_world"] = dw_metrics

    report_text = "\n".join(report_lines)
    report_path = os.path.join(out_dir, f"{tag}_{start_year}_local_accuracy_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {report_path}")
    return {"points_csv": csv_path, "report": report_path, "metrics": metrics_all}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--mode", default="local", choices=["local", "hybrid", "merged"])
    ap.add_argument("--n", type=int, default=250, help="Sample points per class (tree/non-tree)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "local":
        run_validation_local(args.aoi, args.year, n_per_class=args.n, out_dir=args.out)
    else:
        run_validation(args.aoi, args.year, mode=args.mode, n_per_class=args.n, out_dir=args.out)
