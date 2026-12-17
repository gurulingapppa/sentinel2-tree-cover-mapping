"""
exp_selftrained.py
-------------------
Fifth attempt at the uncertain-band weakness, and the first that is NOT a
hand-built threshold rule (terrain, SAR, green-duration and texture gates
were all rules, all a wash or worse on Bundi).

Idea: self-training. Dynamic World's CONFIDENT pixels (prob >= DW_HIGH_CONF
-> tree, <= DW_LOW_CONF -> non-tree) are used as free, automatic training
labels for a LightGBM classifier over each pixel's full NDVI time-series
signature. The classifier then decides the UNCERTAIN band (where the
baseline uses the Otsu persistence rule). Zero manual labels, zero manual
tuning, re-trained per AOI -> stays district-agnostic. WorldCover is used
ONLY for evaluation.

Evaluation fix vs earlier tests: earlier tests drew 150+150 points
stratified by each method's OWN prediction (n=300, SE ~ +/-2.5%, and a
different sample per method). Here every method is scored against
WorldCover on ALL pixels of the AOI, plus separately on the uncertain band
(the only pixels where the methods differ).

Usage:  python exp_selftrained.py [aoi ...]    (default: all cached AOIs)
"""
import sys
import time
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling
import lightgbm as lgb
from scipy.ndimage import uniform_filter
from sklearn.metrics import cohen_kappa_score

from treecover import config
from treecover.local_classify import fill_and_smooth, compute_persistence_features, otsu_threshold_np, _load_aligned

OUT = config.OUTPUT_DIR
AOIS = ["bundi_forest_verified", "bundi_mixed", "hisar_mixed", "kodagu_center",
        "kodagu_east", "kodagu_west", "sirohi_mixed"]
N_PER_CLASS = 40000
SEED = 42


def metrics(ref, pred):
    ref = ref.astype(bool); pred = pred.astype(bool)
    tp = np.sum(ref & pred); fp = np.sum(~ref & pred); fn = np.sum(ref & ~pred); tn = np.sum(~ref & ~pred)
    n = tp + fp + fn + tn
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return dict(OA=oa, Kappa=kappa, IoU=iou, Prec=prec, Rec=rec, n=int(n))


def build_features(filled):
    """filled: (T, H, W) gap-filled NDVI. Returns (H*W, F) float32 + names.
    Length-agnostic: summary stats + series resampled to 12 monthly steps."""
    T, H, W = filled.shape
    X = filled.reshape(T, -1)
    feats, names = [], []

    def add(name, v):
        feats.append(v.astype(np.float32)); names.append(name)

    # 12-step monthly series (mean of consecutive groups)
    edges = np.linspace(0, T, 13).round().astype(int)
    monthly = np.stack([X[edges[i]:max(edges[i + 1], edges[i] + 1)].mean(0) for i in range(12)])
    for i in range(12):
        add(f"m{i:02d}", monthly[i])

    mn, mx = X.min(0), X.max(0)
    add("min", mn); add("max", mx); add("mean", X.mean(0)); add("std", X.std(0)); add("amp", mx - mn)
    for q in (10, 25, 50, 75, 90):
        add(f"p{q}", np.percentile(X, q, axis=0))
    for lvl in (0.3, 0.4, 0.5, 0.6, 0.7):
        add(f"dur{int(lvl*100)}", (X >= lvl).mean(0))
    # longest consecutive run above 0.4 (fraction of year)
    above = X >= 0.4
    run = np.zeros(X.shape[1], np.int16); best = np.zeros_like(run)
    for t in range(T):
        run = np.where(above[t], run + 1, 0); best = np.maximum(best, run)
    add("longest_run40", best / T)
    d = np.diff(monthly, axis=0)
    add("max_rise", d.max(0)); add("max_drop", d.min(0)); add("roughness", np.abs(d).mean(0))
    add("argmax_month", monthly.argmax(0).astype(np.float32)); add("argmin_month", monthly.argmin(0).astype(np.float32))
    # number of local peaks in the monthly curve (double-cropping signal)
    peaks = ((monthly[1:-1] > monthly[:-2]) & (monthly[1:-1] > monthly[2:]) & (monthly[1:-1] > 0.35)).sum(0)
    add("n_peaks", peaks.astype(np.float32))
    # spatial context: neighbourhood means/std of mean & min NDVI (3x3 and 7x7)
    for base_name in ("mean", "min"):
        img = feats[names.index(base_name)].reshape(H, W)
        for k in (3, 7):
            m = uniform_filter(img, size=k, mode="nearest")
            sq = uniform_filter(img * img, size=k, mode="nearest")
            add(f"{base_name}_ctx{k}", m.ravel())
            add(f"{base_name}_ctxstd{k}", np.sqrt(np.clip(sq - m * m, 0, None)).ravel())
    return np.stack(feats, axis=1), names


def run_aoi(aoi):
    t0 = time.time()
    ndvi_path = f"{OUT}/{aoi}_2025_ndvi_36_raw.tif"
    with rasterio.open(ndvi_path) as src:
        ndvi_raw = src.read().astype(np.float32)
        tr, crs, shape = src.transform, src.crs, src.shape
    dw = _load_aligned(f"{OUT}/{aoi}_2025_dw_prob.tif", tr, crs, shape)
    wc = np.zeros(shape, dtype=np.uint8)
    with rasterio.open(f"{OUT}/{aoi}_2025_wc_tree.tif") as src:
        reproject(rasterio.band(src, 1), wc, dst_transform=tr, dst_crs=crs, resampling=Resampling.nearest)
    valid_px = ~np.all(np.isnan(ndvi_raw), axis=0)

    # --- baseline (exactly classify() with no rescue branches) ---
    base_filled = fill_and_smooth(ndvi_raw, rolling_window=3, gaussian_sigma=1.0)
    ndvi_min, _, ndvi_amp = compute_persistence_features(base_filled)
    min_thr, amp_thr = otsu_threshold_np(ndvi_min), otsu_threshold_np(ndvi_amp)
    persist = (ndvi_min >= min_thr) & (ndvi_amp <= amp_thr)
    hi = dw >= config.DW_HIGH_CONF
    lo = dw <= config.DW_LOW_CONF
    unc = ~hi & ~lo
    baseline = hi.astype(np.uint8)
    baseline[unc] = persist[unc]

    # --- self-trained classifier ---
    X, names = build_features(base_filled)
    del base_filled
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(SEED)
    flat_valid = valid_px.ravel()
    pos = np.flatnonzero(hi.ravel() & flat_valid); neg = np.flatnonzero(lo.ravel() & flat_valid)
    n = min(N_PER_CLASS, len(pos), len(neg))
    idx = np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])
    y = np.concatenate([np.ones(n), np.zeros(n)])
    clf = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=SEED, verbose=-1)
    clf.fit(X[idx], y)  # numpy in, numpy out (no feature-name warning)
    unc_flat = np.flatnonzero(unc.ravel())
    p_unc = clf.predict_proba(X[unc_flat])[:, 1]

    selftrained = hi.astype(np.uint8).ravel().copy()
    selftrained[unc_flat] = (p_unc >= 0.5)
    selftrained = selftrained.reshape(shape)

    # variant: blend classifier prob with DW prob in the uncertain band
    blend = hi.astype(np.uint8).ravel().copy()
    blend[unc_flat] = ((p_unc + dw.ravel()[unc_flat]) / 2 >= 0.5)
    blend = blend.reshape(shape)

    # variant: classifier also decides the DW-low band (only DW-high is kept as-is)
    lo_flat = np.flatnonzero((lo & valid_px).ravel())
    p_lo = clf.predict_proba(X[lo_flat])[:, 1]
    full = selftrained.ravel().copy()
    full[lo_flat] = (p_lo >= 0.5)
    full = full.reshape(shape)
    wc_tree_px = (wc == 1) & valid_px
    miss_diag = dict(wc_tree_in_dw_high=float(hi[wc_tree_px].mean()),
                     wc_tree_in_uncertain=float(unc[wc_tree_px].mean()),
                     wc_tree_in_dw_low=float(lo[wc_tree_px].mean()))

    imp = pd.Series(clf.booster_.feature_importance("gain"), index=names).sort_values(ascending=False)

    rows = []
    for name, pred in [("baseline (Otsu persistence)", baseline),
                       ("self-trained LGBM", selftrained),
                       ("self-trained + DW blend", blend),
                       ("self-trained incl. DW-low band", full),
                       ("DW alone @0.5", (dw >= 0.5).astype(np.uint8))]:
        for scope, m in [("all", valid_px), ("uncertain", unc & valid_px)]:
            r = metrics(wc[m], pred[m]); r.update(aoi=aoi, method=name, scope=scope); rows.append(r)
    print(f"[{aoi}] T={ndvi_raw.shape[0]} uncertain={unc[valid_px].mean():.1%} "
          f"train n={n}/class  WC-tree location {miss_diag}  top feats: {', '.join(imp.index[:6])}  ({time.time()-t0:.0f}s)", flush=True)
    return rows


if __name__ == "__main__":
    aois = sys.argv[1:] or AOIS
    all_rows = []
    for a in aois:
        all_rows += run_aoi(a)
        df = pd.DataFrame(all_rows)
        df.to_csv(f"{OUT}/selftrained_eval.csv", index=False)
    df = pd.DataFrame(all_rows)
    pd.set_option("display.width", 200)
    for scope in ("all", "uncertain"):
        print(f"\n=== scope: {scope} pixels ===")
        print(df[df.scope == scope].pivot_table(index="aoi", columns="method", values="Kappa").round(3).to_string())
    print("\nFull table:")
    print(df.round(4).to_string(index=False))
