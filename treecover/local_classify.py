"""
local_classify.py
-------------------
The local processing path: Earth Engine's job shrinks to just
producing 36 cheap, independent per-period median composites (no expensive
cascading fallback graph) plus the Dynamic World baseline. Everything
temporal -- cloud-gap filling, smoothing, persistence features, Otsu
thresholding, final classification -- runs locally in numpy/scipy, the same
proven approach as the `_strong_fill_clouds` routine from my forest-loss
attribution pipeline:
linear interpolation across gaps, edge-extrapolation at the series
boundary, then Gaussian smoothing.

This exists because the fully-server-side approach (tree_cover_pipeline.py's
`build_composite_stack` + `build_persistence_mask`) was confirmed, by direct
testing, to time out on real AOIs: the per-period cascading unmask fallback
builds a ~1,260-operation Earth Engine graph (36 periods x up to 35 fallback
attempts each) that gets re-evaluated from scratch on every single tile
request, independent of AOI size.
"""
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from . import config


def fill_and_smooth(stack, rolling_window=3, gaussian_sigma=1.0):
    """stack: (T, H, W) array, NaN = masked/missing (cloud, no observation).
    Returns the same shape, gap-filled and smoothed.

    Step 1 -- linear interpolation across internal gaps + edge-extrapolation
    at the series boundary (mirrors the original np.interp + constant edge fill,
    vectorized across the whole raster via pandas instead of per-curve).
    Step 2 -- optional rolling-mean smoothing (default window=3): damps
    single-period noise before persistence features are computed from it,
    so a one-off cloud-contaminated value doesn't distort the min/amplitude
    the Otsu threshold is based on.
    Step 3 -- Gaussian smoothing (sigma=1, matching the original pipeline's parameter) as
    the final denoise pass.
    """
    T, H, W = stack.shape
    flat = stack.reshape(T, H * W)

    all_nan_cols = np.all(np.isnan(flat), axis=0)

    df = pd.DataFrame(flat)
    filled = df.interpolate(method="linear", axis=0, limit_direction="both").to_numpy(copy=True)

    if rolling_window and rolling_window > 1:
        filled = uniform_filter1d(filled, size=rolling_window, axis=0, mode="nearest")

    if gaussian_sigma and gaussian_sigma > 0:
        filled = gaussian_filter1d(filled, sigma=gaussian_sigma, axis=0, mode="nearest")

    filled[:, all_nan_cols] = np.nan  # pixels with zero valid observations all year stay null
    return filled.reshape(T, H, W)


def otsu_threshold_np(values, nbins=255):
    """Standard Otsu (1979): the threshold maximizing between-class variance
    over a histogram -- same algorithm as the EE version in
    tree_cover_pipeline.py, run locally on the already-downloaded data."""
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    hist, bin_edges = np.histogram(values, bins=nbins)
    bin_mids = (bin_edges[:-1] + bin_edges[1:]) / 2
    hist = hist.astype(np.float64)

    weight1 = np.cumsum(hist)
    weight2 = np.cumsum(hist[::-1])[::-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean1 = np.cumsum(hist * bin_mids) / np.maximum(weight1, 1)
        mean2 = (np.cumsum((hist * bin_mids)[::-1])[::-1]) / np.maximum(weight2, 1)

    inter_class_var = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = np.nanargmax(inter_class_var)
    return float(bin_mids[idx])


def rolling_max_smooth(stack, window=3):
    """stack: (T, H, W), already gap-filled (no NaN). Rolling MAX across the
    time axis, not rolling mean -- the original reasoning: cloud
    contamination and residual noise push NDVI DOWN, never up, so a local
    max "heals over" a transient dip while a mean would still be dragged
    down by it.

    CAVEAT found empirically (2025-10-27, Bundi green-duration test): this
    same healing-over property also inflates green_days_fraction for
    anything with brief seasonal dips -- not just cloud noise -- because
    taking the max of a window means ONE good observation makes the WHOLE
    window look green. That inflation hits marginal/seasonal vegetation
    (long-season crops, orchards) harder than true persistent forest (which
    was already high regardless), which is the likely cause of the
    precision collapse (0.2667) seen when this fed compute_green_duration_
    feature. See rolling_mean_smooth() for the side-by-side comparison this
    was built to enable -- don't assume max is the right choice here,
    verify against rolling_mean_smooth on real data.

    Vectorized via scipy's maximum_filter1d instead of a per-timestep
    Python loop (same result, ~Nx faster for large stacks)."""
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(stack, size=window, axis=0, mode="nearest")


def rolling_mean_smooth(stack, window=3):
    """stack: (T, H, W), already gap-filled (no NaN). Rolling MEAN across the
    time axis -- the direct comparison counterpart to rolling_max_smooth().
    Unlike max, mean does NOT "smear" a brief green excursion across the
    whole window, so it shouldn't inflate green_days_fraction for seasonal/
    marginal vegetation the way max can. Trade-off: a real cloud-
    contaminated dip still drags the mean down a bit (not fully healed),
    so this is a genuine precision/robustness trade to test empirically,
    not an assumed improvement either."""
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(stack, size=window, axis=0, mode="nearest")


def detect_bimodal_cropping(ndvi_rollmax, side_window=6, min_separation=4):
    """ndvi_rollmax: (T, H, W). Flags pixels whose annual curve has two (or
    more) distinct, well-separated green-up cycles -- the signature of a
    field double-cropped Kharif + Rabi in the same year. Needed specifically
    because rolling_max_smooth() can bridge over the short fallow gap
    between two cropping seasons, which would otherwise make a double-
    cropped field look falsely continuous to the green-duration check.

    A candidate peak is a local maximum that drops meaningfully on BOTH
    sides within `side_window` composites (~60 days at 10-day cadence) --
    this rejects single-step noise spikes, not just flat ground. The drop
    threshold ('prominence') is self-calibrated via Otsu on the pooled
    distribution of candidate-peak drops across the whole AOI, not a fixed
    number. Peaks closer together than `min_separation` composites are
    merged (same growing season, not two)."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    T = ndvi_rollmax.shape[0]
    is_local_max = maximum_filter1d(ndvi_rollmax, size=3, axis=0) == ndvi_rollmax
    # scipy caps |origin| at (size-1)//2 -- shift the centered window by the
    # max valid amount in each direction rather than a full half-window;
    # still gives a meaningfully preceding/following-biased window for
    # prominence purposes, doesn't need pixel-exact precision here.
    max_origin = (side_window - 1) // 2
    left_min = minimum_filter1d(ndvi_rollmax, size=side_window, axis=0, origin=max_origin)
    right_min = minimum_filter1d(ndvi_rollmax, size=side_window, axis=0, origin=-max_origin)
    drop_left = ndvi_rollmax - left_min
    drop_right = ndvi_rollmax - right_min
    prominence = np.minimum(drop_left, drop_right)

    candidate_prominences = prominence[is_local_max]
    prominence_thr = otsu_threshold_np(candidate_prominences) if candidate_prominences.size else 0.0

    is_significant_peak = is_local_max & (prominence >= prominence_thr)

    # Merge peaks closer than min_separation (same season, not two)
    peak_count = np.zeros(ndvi_rollmax.shape[1:], dtype=np.int32)
    last_peak_t = np.full(ndvi_rollmax.shape[1:], -min_separation - 1, dtype=np.int32)
    for t in range(T):
        new_peak = is_significant_peak[t] & ((t - last_peak_t) >= min_separation)
        peak_count[new_peak] += 1
        last_peak_t[is_significant_peak[t]] = t

    is_bimodal = peak_count >= 2
    return is_bimodal, prominence_thr


def compute_green_duration_feature(ndvi_rollmax):
    """ndvi_rollmax: (T, H, W), already rolling-max smoothed. Returns, per
    pixel, the FRACTION of the year spent above a self-calibrated 'green'
    threshold -- not whether it's green every single step (that's the old
    min/amplitude rule's assumption, confirmed wrong for dry-deciduous
    forest), but for how LONG. The green threshold itself is an Otsu split
    on the pooled per-composite NDVI distribution across the whole AOI."""
    T = ndvi_rollmax.shape[0]
    green_thr = otsu_threshold_np(ndvi_rollmax.ravel())
    green_days_fraction = (ndvi_rollmax >= green_thr).sum(axis=0) / T
    return green_days_fraction, green_thr


def classify_green_duration(ndvi_rollmax, is_bimodal, green_days_fraction=None):
    """The full method: rolling-max smoothing -> exclude double-cropped
    (bimodal) pixels -> count green-duration for the rest -> self-calibrate
    the duration threshold itself via Otsu (not a fixed '220 days') ->
    decide tree/non-tree. Fully automated, no manual thresholds anywhere.
    Does not depend on Dynamic World, SAR, or terrain at all -- just the
    Sentinel-2 NDVI stack already pulled for every AOI, so this is the
    cheapest and fastest method to run (no extra data pull whatsoever)."""
    if green_days_fraction is None:
        green_days_fraction, _ = compute_green_duration_feature(ndvi_rollmax)

    non_bimodal_fractions = green_days_fraction[~is_bimodal]
    duration_thr = otsu_threshold_np(non_bimodal_fractions) if non_bimodal_fractions.size else 0.5

    is_tree = (~is_bimodal) & (green_days_fraction >= duration_thr)
    return is_tree.astype(np.uint8), duration_thr


def compute_texture_feature(ndvi_peak, window=5):
    """ndvi_peak: (H, W) single 2D image -- the per-pixel annual-peak NDVI
    (e.g. nanmax of the rolling-max stack). Returns local spatial NDVI
    heterogeneity (std over a window x window neighborhood), a fast
    texture proxy (not full GLCM) for the forest-vs-horticulture
    discrimination the green-duration method alone can't make:

    Natural forest canopy is a MOSAIC -- mixed species, mixed crown ages,
    gaps -- so neighboring pixels' NDVI varies more. Horticulture/orchards/
    plantations are a single species at a single age in an even grid, so
    neighboring pixels look more alike -- lower local std. This is the
    textbook remote-sensing cue for plantation-vs-natural-forest
    discrimination, computed here as a vectorized local std instead of a
    full GLCM for speed (uniform_filter-based: var = E[x^2] - E[x]^2).

    Caveat, stated up front rather than discovered later: at Sentinel-2's
    10m pixel size, individual tree crowns and orchard rows are mostly NOT
    resolved -- this measures heterogeneity at the ~30-50m neighborhood
    scale (window=5 -> 50m), not at the single-crown scale a drone or
    high-res satellite would see.

    RESULT (tested 2025-10-27, Bundi, as a gate on the green-duration
    rescue branch): the caveat above was the real failure mode, not just
    hedging. Local NDVI std at this window/resolution did NOT cleanly
    separate forest from horticulture -- gating on it cut true positives
    almost as much as false positives (Tree recall 0.8830 -> 0.8155,
    nearly erasing the rescue branch's whole recall gain, for almost no
    precision gain: 0.5533 -> 0.5600) and made overall accuracy WORSE than
    both the untextured rescue (0.74 -> 0.7167 OA) and the plain baseline
    (0.7433). Simple local-std texture at 10m/50m scale is NOT the fix for
    this problem -- a genuinely higher-resolution texture signal (not
    available for free at this cadence) or a different discriminator
    entirely would be needed; not recommended for further tuning at this
    resolution."""
    from scipy.ndimage import uniform_filter
    ndvi_peak = np.nan_to_num(ndvi_peak, nan=0.0)
    local_mean = uniform_filter(ndvi_peak, size=window, mode="nearest")
    local_mean_sq = uniform_filter(ndvi_peak ** 2, size=window, mode="nearest")
    local_var = np.maximum(local_mean_sq - local_mean ** 2, 0.0)
    return np.sqrt(local_var)


def classify_green_duration_rescue_textured(ndvi_min, ndvi_amp, min_thr, amp_thr,
                                             is_tree_duration, texture_std):
    """Same rescue-OR logic as classify_green_duration_rescue(), but the
    duration-only branch additionally requires HIGH local texture (natural-
    forest-like heterogeneity) -- gating out the uniform, low-texture
    horticulture/orchard pixels that were inflating green-duration's false
    positive rate. The texture threshold is self-calibrated via Otsu on the
    SPECIFIC candidate population (pixels duration already flagged as
    tree), not the whole AOI -- the whole-AOI texture distribution is
    dominated by non-vegetation contrast and would miscalibrate the split
    for this specific forest-vs-horticulture question."""
    is_tree_persistence = (ndvi_min >= min_thr) & (ndvi_amp <= amp_thr)
    duration_mask = is_tree_duration.astype(bool)
    candidate_texture = texture_std[duration_mask]
    texture_thr = otsu_threshold_np(candidate_texture) if candidate_texture.size else 0.0
    is_textured = texture_std >= texture_thr
    is_tree_duration_textured = duration_mask & is_textured
    final = (is_tree_persistence | is_tree_duration_textured).astype(np.uint8)
    return final, texture_thr


def classify_green_duration_rescue(ndvi_min, ndvi_amp, min_thr, amp_thr, is_tree_duration):
    """Combines the green-duration method with the existing min/amplitude
    persistence rule via RESCUE-OR, not AND. AND was considered and
    rejected by reasoning: ANDing with the strict persistence rule can only
    REMOVE pixels the persistence rule already rejects -- and dry-deciduous
    forest is rejected BY DEFINITION (that's the exact gap green-duration
    was built to close), so AND would silently re-introduce the same miss
    and provide no benefit.

    OR is the correct combination for the stated goal: keep every pixel the
    precise persistence rule already calls tree (that rule's own precision
    is unaffected), and ADD back pixels that only the duration-based rule
    catches (the recall rescue for dry-deciduous canopy). is_tree_duration
    is expected to already have double-cropped (bimodal) pixels excluded by
    classify_green_duration(), so bimodal fields can't sneak in through this
    rescue path."""
    is_tree_persistence = (ndvi_min >= min_thr) & (ndvi_amp <= amp_thr)
    return (is_tree_persistence | is_tree_duration.astype(bool)).astype(np.uint8)


def compute_persistence_features(ndvi_filled):
    """ndvi_filled: (T, H, W). Returns ndvi_min, ndvi_max, ndvi_amp -- same
    definitions as the EE version: trees hold a high annual minimum and low
    seasonal amplitude; crops/grass crash to a low minimum with high
    amplitude. ndvi_max is used separately by the terrain-assisted branch
    (see classify())."""
    ndvi_min = np.nanmin(ndvi_filled, axis=0)
    ndvi_max = np.nanmax(ndvi_filled, axis=0)
    ndvi_amp = ndvi_max - ndvi_min
    return ndvi_min, ndvi_max, ndvi_amp


def compute_sar_stability_features(vv_filled, vh_filled):
    """vv_filled, vh_filled: (T, H, W) backscatter stacks (dB), gap-filled.
    Returns vv_mean, vh_mean, vh_std.

    The discriminating feature is STABILITY, not level: forest canopy
    structure barely changes across a year (even leaf-off -- branches and
    trunk are still there), so its backscatter stays close to its own mean.
    Cropland backscatter swings a lot (tillage exposes bare soil = very
    different return; dense crop canopy = different again; harvest stubble
    = different again), so its std is much higher. VH (cross-polarized) is
    used for the std/stability check -- it's generally more sensitive to
    volume scattering from vegetation structure than VV. VV mean is kept as
    a sanity floor so a stable but very LOW-backscatter surface (open water,
    very smooth bare ground) doesn't get mistaken for stable-because-forest."""
    vv_mean = np.nanmean(vv_filled, axis=0)
    vh_mean = np.nanmean(vh_filled, axis=0)
    vh_std = np.nanstd(vh_filled, axis=0)
    return vv_mean, vh_mean, vh_std


def classify(dw_prob, ndvi_min, ndvi_amp, min_thr, amp_thr,
             ndvi_max=None, slope=None, max_thr=None, slope_thr=None,
             vv_mean=None, vh_mean=None, vh_std=None, vv_mean_thr=None, vh_std_thr=None,
             is_tree_green_duration=None):
    """Same confidence-gated cascade as the EE version, plus three optional
    rescue branches for the uncertain band:

    GREEN-DURATION (off by default). Tested twice on Bundi, 2025-10-27:
    (1) as a full Dynamic-World REPLACEMENT, applied AOI-wide -- confirmed
    worse than the hybrid baseline at every setting tried (best case 62.7%
    OA/0.25 Kappa vs the hybrid's 74.3%/0.49): Dynamic World's confident
    high/low gating is doing real work pure Sentinel-2 persistence/duration
    signal processing doesn't yet replicate.
    (2) as a RESCUE branch restricted to the uncertain band only (this
    param) -- genuinely raises tree recall (0.8067 -> 0.8830, confirming
    the branch does catch dry-deciduous canopy the plain persistence rule
    misses) but at a real precision cost (0.6400 -> 0.5533, same
    horticulture/long-season-vegetation confound diagnosed in the
    AOI-wide test), netting to a WASH on aggregate accuracy (OA 0.7433 ->
    0.7400, Kappa 0.4867 -> 0.48, IoU 0.5549 -> 0.5155) -- not a clear win,
    not a clear loss, so kept off by default pending a better forest-vs-
    horticulture discriminator (texture/spatial-regularity is the most
    promising untried option -- orchards/plantations have regular planting
    geometry that natural forest canopy doesn't). is_tree_green_duration is
    expected to already come from classify_green_duration() (rolling-MAX
    smoothing confirmed necessary -- rolling-mean collapsed the bimodal-
    crop filter to flagging 75% of a forest AOI as double-cropped, see
    rolling_mean_smooth() docstring).

    TERRAIN (off by default -- tested directly on Bundi 2025-10-14, confirmed
    to make accuracy slightly WORSE; kept for reference, not recommended).

    SAR (off by default -- see config.ENABLE_SAR_RESCUE) -- added after
    confirming the real root cause:
    tropical dry-deciduous forest (Bundi/Sirohi) sheds leaves seasonally, so
    its NDVI persistence signature (near-zero annual min, large amplitude)
    is nearly indistinguishable from cropland to the optical-only rule, AND
    Dynamic World is also weak on it (median prob 0.28 on missed pixels vs
    0.66 on caught ones) -- not fixable by moving a confidence threshold,
    needs an independent signal that doesn't depend on leaf presence. SAR
    backscatter responds to woody structure, not leaves: a pixel whose VH
    backscatter stays STABLE across the year (low std -- consistent with
    structure that doesn't change season to season) AND reaches a real
    (non-water, non-bare-smooth-ground) VV level is accepted as tree even
    when the optical rule alone would reject it."""
    is_tree_persistence = (ndvi_min >= min_thr) & (ndvi_amp <= amp_thr)

    is_tree_terrain = np.zeros_like(is_tree_persistence)
    if ndvi_max is not None and slope is not None and max_thr is not None and slope_thr is not None:
        is_tree_terrain = (ndvi_max >= max_thr) & (slope >= slope_thr)

    is_tree_sar = np.zeros_like(is_tree_persistence)
    if vv_mean is not None and vh_std is not None and vv_mean_thr is not None and vh_std_thr is not None:
        is_tree_sar = (vh_std <= vh_std_thr) & (vv_mean >= vv_mean_thr)

    is_tree_gd = np.zeros_like(is_tree_persistence)
    if is_tree_green_duration is not None:
        is_tree_gd = is_tree_green_duration.astype(bool)

    is_tree_uncertain = is_tree_persistence | is_tree_terrain | is_tree_sar | is_tree_gd

    final = np.zeros(dw_prob.shape, dtype=np.uint8)
    final[dw_prob >= config.DW_HIGH_CONF] = 1
    uncertain = (dw_prob > config.DW_LOW_CONF) & (dw_prob < config.DW_HIGH_CONF)
    final[uncertain] = is_tree_uncertain[uncertain].astype(np.uint8)
    return final


def _load_aligned(path, ref_transform, ref_crs, ref_shape, dtype=np.float32):
    """Reproject onto the exact reference grid rather than assume independent
    exports happen to land on the same pixels -- confirmed directly that
    they don't always (see tree_cover_pipeline.py's export-tiling notes)."""
    with rasterio.open(path) as src:
        if src.shape == ref_shape and src.transform == ref_transform:
            return src.read(1).astype(dtype)
        from rasterio.warp import reproject, Resampling
        out = np.zeros(ref_shape, dtype=dtype)
        reproject(source=rasterio.band(src, 1), destination=out,
                  dst_transform=ref_transform, dst_crs=ref_crs, resampling=Resampling.bilinear)
        return out


def _load_aligned_stack(path, ref_transform, ref_crs, ref_shape):
    """Multi-band version of _load_aligned -- reprojects every band onto the
    reference grid individually and stacks them back into (T, H, W)."""
    with rasterio.open(path) as src:
        if src.shape == ref_shape and src.transform == ref_transform:
            return src.read().astype(np.float32)
        from rasterio.warp import reproject, Resampling
        n = src.count
        out = np.zeros((n, *ref_shape), dtype=np.float32)
        for b in range(1, n + 1):
            reproject(source=rasterio.band(src, b), destination=out[b - 1],
                      dst_transform=ref_transform, dst_crs=ref_crs, resampling=Resampling.bilinear)
        return out


def run_local(dw_path, ndvi_path, out_path, rolling_window=3, gaussian_sigma=1.0,
              slope_path=None, vv_path=None, vh_path=None, use_green_duration=False):
    """dw_path: single-band Dynamic World tree-probability GeoTIFF.
    ndvi_path: N-band raw (gappy) NDVI composite stack GeoTIFF.
    slope_path: optional static terrain-slope GeoTIFF (off by default upstream).
    vv_path/vh_path: optional Sentinel-1 SAR composite stacks (on by default
    upstream) -- enables the stability-based rescue branch for dry-deciduous
    forest (see classify()).
    use_green_duration: optional rescue branch using the Sentinel-2 NDVI
    green-duration feature (rolling-max smoothed, bimodal-crop-filtered,
    self-calibrated via Otsu) -- restricted to DW's uncertain band only,
    not a DW replacement (see classify() docstring for why).
    Writes the final binary tree_cover raster to out_path."""
    with rasterio.open(ndvi_path) as src:
        ndvi_raw = src.read().astype(np.float32)  # (T, H, W)
        profile = src.profile
        ref_transform, ref_crs, ref_shape = src.transform, src.crs, src.shape

    dw_prob = _load_aligned(dw_path, ref_transform, ref_crs, ref_shape, dtype=np.float32)

    print(f"  Loaded dw_prob {dw_prob.shape}, ndvi_raw {ndvi_raw.shape}")
    print("  Filling gaps + smoothing (local)...")
    ndvi_filled = fill_and_smooth(ndvi_raw, rolling_window=rolling_window, gaussian_sigma=gaussian_sigma)

    print("  Computing persistence features...")
    ndvi_min, ndvi_max, ndvi_amp = compute_persistence_features(ndvi_filled)

    print("  Computing Otsu thresholds (local)...")
    min_thr = otsu_threshold_np(ndvi_min)
    amp_thr = otsu_threshold_np(ndvi_amp)
    print(f"    ndvi_min_threshold={min_thr:.4f}  ndvi_amp_threshold={amp_thr:.4f}")

    slope = max_thr = slope_thr = None
    if slope_path:
        print("  Loading terrain slope + computing terrain-branch thresholds...")
        slope = _load_aligned(slope_path, ref_transform, ref_crs, ref_shape, dtype=np.float32)
        max_thr = otsu_threshold_np(ndvi_max)
        slope_thr = otsu_threshold_np(slope)
        print(f"    ndvi_max_threshold={max_thr:.4f}  slope_threshold={slope_thr:.4f} deg")

    vv_mean = vh_std = vv_mean_thr = vh_std_thr = None
    if vv_path and vh_path:
        print("  Loading SAR VV/VH + filling gaps...")
        vv_raw = _load_aligned_stack(vv_path, ref_transform, ref_crs, ref_shape)
        vh_raw = _load_aligned_stack(vh_path, ref_transform, ref_crs, ref_shape)
        vv_filled = fill_and_smooth(vv_raw, rolling_window=rolling_window, gaussian_sigma=gaussian_sigma)
        vh_filled = fill_and_smooth(vh_raw, rolling_window=rolling_window, gaussian_sigma=gaussian_sigma)
        print("  Computing SAR stability features + Otsu thresholds...")
        vv_mean, vh_mean, vh_std = compute_sar_stability_features(vv_filled, vh_filled)
        vv_mean_thr = otsu_threshold_np(vv_mean)
        vh_std_thr = otsu_threshold_np(vh_std)
        print(f"    vv_mean_threshold={vv_mean_thr:.4f} dB  vh_std_threshold={vh_std_thr:.4f} dB")

    is_tree_gd = None
    if use_green_duration:
        print("  Computing green-duration rescue branch (rolling-max, bimodal-filtered)...")
        ndvi_gapfilled = fill_and_smooth(ndvi_raw, rolling_window=1, gaussian_sigma=0)
        ndvi_rollmax = rolling_max_smooth(ndvi_gapfilled, window=3)
        is_bimodal, prom_thr = detect_bimodal_cropping(ndvi_rollmax)
        is_tree_gd, duration_thr = classify_green_duration(ndvi_rollmax, is_bimodal)
        print(f"    prominence_thr={prom_thr:.4f}  bimodal_fraction={is_bimodal.mean():.4f}  "
              f"duration_thr={duration_thr:.4f}")

    print("  Classifying...")
    final = classify(dw_prob, ndvi_min, ndvi_amp, min_thr, amp_thr,
                      ndvi_max=ndvi_max, slope=slope, max_thr=max_thr, slope_thr=slope_thr,
                      vv_mean=vv_mean, vh_std=vh_std, vv_mean_thr=vv_mean_thr, vh_std_thr=vh_std_thr,
                      is_tree_green_duration=is_tree_gd)

    out_profile = profile.copy()
    out_profile.update(count=1, dtype="uint8")
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(final, 1)

    tree_fraction = float(np.nanmean(final))
    dw_binary = (dw_prob >= 0.5).astype(np.uint8)
    agreement = float(np.nanmean(final == dw_binary))

    summary = {
        "tree_cover_fraction": tree_fraction,
        "agreement_with_dynamic_world": agreement,
        "ndvi_min_threshold": min_thr,
        "ndvi_amp_threshold": amp_thr,
        "rolling_window": rolling_window,
        "gaussian_sigma": gaussian_sigma,
        "terrain_assisted": slope_path is not None,
        "sar_assisted": vv_path is not None,
    }
    if slope_path:
        summary["ndvi_max_threshold"] = max_thr
        summary["slope_threshold_deg"] = slope_thr
    if vv_path:
        summary["vv_mean_threshold"] = vv_mean_thr
        summary["vh_std_threshold"] = vh_std_thr
    print(f"  Saved: {out_path}")
    print(f"  {summary}")
    return summary
