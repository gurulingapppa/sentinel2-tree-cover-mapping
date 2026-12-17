"""
tree_cover_pipeline.py
-----------------------
Independent, district-agnostic tree-cover classifier. No per-region
signature files, no training labels, no third-party proprietary APIs --
only Google Earth Engine's public Sentinel-2 and Dynamic World collections.

Two modes, both fully self-contained (no external signature files, no
manual labels, no proprietary dependency):

  MODE "hybrid" (default):
    1. Dynamic World (pretrained globally on dense-to-sparse forest of every
       biome) gives a per-pixel tree-probability baseline for the AOI/year
       with zero manual calibration.
    2. Pixels where Dynamic World is confident (>= DW_HIGH_CONF or
       <= DW_LOW_CONF) are accepted as-is.
    3. Pixels in the uncertain band are refined using a self-calibrating
       phenology rule computed from the AOI's own Sentinel-2 NDVI/EVI
       36-composite annual time series: trees hold canopy greenness
       persistently (high annual min, low seasonal amplitude) vs. crops/
       grass (seasonal crash, high amplitude). Thresholds are derived from
       the AOI's own pixel distribution via Otsu, not hardcoded.

  MODE "merged" (hybrid + self-derived nearest-centroid shape matching):
    Adds a third classifier for the uncertain band, built the same way the
    original nearest-centroid signature-matching method worked (z-normalized NDVI curve,
    Euclidean distance to reference signature curves) -- but instead of a
    hand-built signature library, the "tree" and "non-tree" reference curves
    are derived AUTOMATICALLY per-AOI: bootstrap a few hundred points from
    Dynamic World's own high/low-confidence pixels, k-means them into a
    handful of per-class shape centroids, and classify every uncertain
    pixel by nearest centroid -- entirely self-contained, per-AOI, zero
    manual signature curation. The persistence rule and the signature-match
    rule are both computed and their agreement rate in the uncertain band
    is reported, so disagreement between the two independent methods is
    visible rather than silently resolved.

Public entry point: `run(aoi_path, start_year, out_dir, mode="hybrid")`.
"""
import os
import glob
import shutil
import tempfile
import ee
import geemap
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from sklearn.cluster import KMeans

from . import config


def init_ee():
    if not config.GEE_PROJECT:
        raise RuntimeError("Set the GEE_PROJECT environment variable to your Earth Engine-enabled "
                           "Google Cloud project ID (see README).")
    try:
        ee.Initialize(project=config.GEE_PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=config.GEE_PROJECT)


def load_aoi(path):
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    else:
        gdf = gdf.to_crs("EPSG:4326")
    dissolved = gdf.dissolve().geometry.iloc[0]
    geom = ee.Geometry(dissolved.__geo_interface__)
    return gdf, geom


def monitor_window(start_year):
    m, d = config.MONITOR_START_MONTH_DAY
    start = f"{start_year}-{m:02d}-{d:02d}"
    end = f"{start_year + 1}-{m:02d}-{d:02d}"
    return start, end


def mask_s2_clouds(img):
    scl = img.select("SCL")
    mask = scl.remap(config.SCL_CLOUD_CLASSES, [0] * len(config.SCL_CLOUD_CLASSES), 1)
    return img.updateMask(mask)


def add_indices(img):
    refl = img.select(["B2", "B3", "B4", "B8"]).divide(10000)
    ndvi = refl.normalizedDifference(["B8", "B4"]).rename("NDVI")
    evi = refl.expression(
        "2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)",
        {"nir": refl.select("B8"), "red": refl.select("B4"), "blue": refl.select("B2")},
    ).clamp(-1.5, 1.5).rename("EVI")
    # Clamp applied: the raw EVI denominator can go near zero on water/shadow/
    # cloud-edge pixels, producing numerical spikes (observed as low as -81 in
    # testing) with no physical meaning -- EVI is conventionally bounded to
    # roughly [-1, 1]; clamping to a slightly wider [-1.5, 1.5] preserves real
    # signal while removing the artifact spikes.
    return img.addBands([ndvi, evi])


def get_dynamic_world_baseline(aoi_geom, start, end):
    dw = (
        ee.ImageCollection(config.DW_COLLECTION)
        .filterBounds(aoi_geom)
        .filterDate(start, end)
        .select("trees")
    )
    return dw.median().rename("dw_trees_prob").clip(aoi_geom)


def get_terrain_slope(aoi_geom):
    """Static, single-pull auxiliary signal -- no temporal compositing, no
    seasonality to worry about. Added after diagnosing a real failure mode:
    tropical dry-deciduous forest (confirmed on Bundi/Sirohi, Aravalli hill
    forest) sheds leaves in the dry season, so its NDVI persistence signature
    (near-zero annual minimum, large amplitude) is nearly indistinguishable
    from cropland to the NDVI-only persistence rule -- confirmed directly:
    missed-tree and correctly-caught-tree pixels had almost identical
    min/amplitude stats. Dynamic World is ALSO weak here (median probability
    0.28 on the missed pixels, vs 0.66 on the caught ones) -- this is not
    fixable by adjusting a confidence threshold, it needs an independent
    signal. Terrain slope is the standard auxiliary disambiguator used in
    Indian forestry mapping for exactly this case: dry-deciduous forest sits
    overwhelmingly on hillslopes (Aravalli/Vindhyan), cropland in flatter
    valleys -- a real, physically grounded signal, not a proxy guess."""
    dem = ee.Image("USGS/SRTMGL1_003")
    return ee.Terrain.slope(dem).rename("slope").clip(aoi_geom)


def build_composite_periods(start, end, n):
    dates = pd.date_range(start, end, periods=n + 1)
    return [(dates[i].strftime("%Y-%m-%d"), dates[i + 1].strftime("%Y-%m-%d")) for i in range(n)]


def build_composite_stack(aoi_geom, start, end, n=None):
    n = n or config.N_COMPOSITES_PER_YEAR
    periods = build_composite_periods(start, end, n)
    s2 = (
        ee.ImageCollection(config.S2_COLLECTION)
        .filterBounds(aoi_geom)
        .filterDate(start, end)
        .map(mask_s2_clouds)
        .map(add_indices)
    )

    composites = []
    for p_start, p_end in periods:
        comp = s2.filterDate(p_start, p_end).select(["NDVI", "EVI"]).median()
        composites.append(comp.clip(aoi_geom).set("period_start", p_start))

    # Gap-fill empty periods (no clear S2 pass) from the nearest valid
    # neighbour period, forward then backward -- mirrors the cloud-gap
    # fill used in standard phenology compositing.
    #
    # NOTE: this cascade is O(n^2) in the number of periods (~1,260 chained
    # operations for n=36) and gets re-evaluated by Earth Engine on every
    # single export request -- confirmed by direct testing to cause request
    # timeouts independent of AOI size. Still used by "merged" mode's
    # server-side signature matching, which needs a server-side normalized
    # stack. For actual production runs, use build_raw_composite_stack()
    # below + local_classify.py instead, which does the gap-filling locally.
    filled = []
    for i, comp in enumerate(composites):
        fallback = comp
        for j in list(range(i + 1, n)) + list(range(i - 1, -1, -1)):
            fallback = ee.Image(fallback).unmask(composites[j])
        filled.append(ee.Image(fallback))
    return filled


def build_raw_composite_stack(aoi_geom, start, end, n=None):
    """Cheap version: 36 independent per-period median composites, masked
    where no clear observation exists, with NO cascading fallback -- gaps
    are filled locally afterward (local_classify.fill_and_smooth) instead of
    inside the Earth Engine graph. This is what keeps export requests fast."""
    n = n or config.N_COMPOSITES_PER_YEAR
    periods = build_composite_periods(start, end, n)
    s2 = (
        ee.ImageCollection(config.S2_COLLECTION)
        .filterBounds(aoi_geom)
        .filterDate(start, end)
        .map(mask_s2_clouds)
        .map(add_indices)
    )
    composites = []
    for p_start, p_end in periods:
        comp = s2.filterDate(p_start, p_end).select(["NDVI", "EVI"]).median()
        composites.append(comp.clip(aoi_geom).set("period_start", p_start))
    return composites


def build_raw_sar_stack(aoi_geom, start, end, n=None):
    """Sentinel-1 GRD VV+VH, composited into n periods (default
    config.N_SAR_COMPOSITES=12, monthly -- SAR's value here is TEMPORAL
    STABILITY of backscatter, not fine phenology timing, so coarser cadence
    than the optical NDVI stack is a deliberate, justified choice, not a
    shortcut: a tree's woody structure doesn't change week to week the way
    its leaf greenness does.

    Added specifically to fix a confirmed, diagnosed gap: tropical
    dry-deciduous forest sheds leaves seasonally, making it nearly
    indistinguishable from cropland to NDVI-only methods (confirmed directly
    on Bundi/Sirohi -- missed-tree and correctly-caught-tree pixels had
    almost identical NDVI min/amplitude). SAR backscatter responds to woody
    structure, not leaf presence, so it doesn't share that blind spot.

    Orbit direction matters in hilly terrain (layover/shadow differ by
    geometry) -- ascending and descending passes are not mixed; ascending is
    tried first, descending only if ascending has no coverage for this AOI.
    No cloud masking needed -- radar penetrates cloud cover."""
    n = n or config.N_SAR_COMPOSITES
    periods = build_composite_periods(start, end, n)

    def _collection(orbit):
        return (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi_geom)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
            .filter(ee.Filter.eq("orbitProperties_pass", orbit))
            .select(["VV", "VH"])
        )

    s1_asc = _collection("ASCENDING")
    has_ascending = s1_asc.size().getInfo() > 0
    s1 = s1_asc if has_ascending else _collection("DESCENDING")
    print(f"    [SAR] using {'ascending' if has_ascending else 'descending'} orbit "
          f"({s1.size().getInfo()} scenes in window)")

    composites = []
    for p_start, p_end in periods:
        comp = s1.filterDate(p_start, p_end).median()
        composites.append(comp.clip(aoi_geom).set("period_start", p_start))
    return composites


def compute_persistence_features(composite_stack):
    ndvi_stack = ee.ImageCollection([c.select("NDVI") for c in composite_stack])
    evi_stack = ee.ImageCollection([c.select("EVI") for c in composite_stack])

    ndvi_min = ndvi_stack.reduce(ee.Reducer.min()).rename("ndvi_min")
    ndvi_max = ndvi_stack.reduce(ee.Reducer.max()).rename("ndvi_max")
    ndvi_amp = ndvi_max.subtract(ndvi_min).rename("ndvi_amp")

    evi_min = evi_stack.reduce(ee.Reducer.min()).rename("evi_min")
    evi_max = evi_stack.reduce(ee.Reducer.max()).rename("evi_max")
    evi_amp = evi_max.subtract(evi_min).rename("evi_amp")

    return ee.Image.cat([ndvi_min, ndvi_amp, evi_min, evi_amp])


def _otsu_threshold(histogram):
    counts = ee.Array(ee.Dictionary(histogram).get("histogram"))
    means = ee.Array(ee.Dictionary(histogram).get("bucketMeans"))
    size = means.length().get([0])
    total = counts.reduce(ee.Reducer.sum(), [0]).get([0])
    sum_ = means.multiply(counts).reduce(ee.Reducer.sum(), [0]).get([0])
    mean = sum_.divide(total)
    indices = ee.List.sequence(1, size)

    def bss_func(i):
        a_counts = counts.slice(0, 0, i)
        a_count = a_counts.reduce(ee.Reducer.sum(), [0]).get([0])
        a_means = means.slice(0, 0, i)
        a_mean = a_means.multiply(a_counts).reduce(ee.Reducer.sum(), [0]).get([0]).divide(a_count)
        b_count = ee.Number(total).subtract(a_count)
        b_mean = ee.Number(sum_).subtract(ee.Number(a_count).multiply(a_mean)).divide(b_count)
        return ee.Number(a_count).multiply(ee.Number(a_mean).subtract(mean).pow(2)).add(
            b_count.multiply(b_mean.subtract(mean).pow(2))
        )

    bss = indices.map(bss_func)
    return means.sort(bss).get([-1])


def otsu_for_band(image, band, aoi_geom, scale=config.EXPORT_SCALE_M):
    histogram = image.select(band).reduceRegion(
        reducer=ee.Reducer.histogram(255, None, None),
        geometry=aoi_geom,
        scale=scale,
        maxPixels=1e10,
        bestEffort=True,
    ).get(band)
    return ee.Number(_otsu_threshold(histogram))


def build_persistence_mask(features, aoi_geom):
    # IMPORTANT: .getInfo() materializes the threshold as a plain Python
    # float RIGHT HERE, once. Without this, min_thr/amp_thr stay lazy
    # ee.Number expressions embedded inside the returned image -- and since
    # each one is itself a reduceRegion histogram scan over the WHOLE AOI,
    # every downstream tile export silently re-triggers that full-AOI scan
    # from scratch. Confirmed directly: this was the actual cause of tile
    # downloads timing out on the full Kodagu run, not export size.
    min_thr_val = otsu_for_band(features, "ndvi_min", aoi_geom).getInfo()
    amp_thr_val = otsu_for_band(features, "ndvi_amp", aoi_geom).getInfo()
    is_tree = (features.select("ndvi_min").gte(ee.Image.constant(min_thr_val))
               .And(features.select("ndvi_amp").lte(ee.Image.constant(amp_thr_val))))
    return is_tree.rename("persistence_tree"), min_thr_val, amp_thr_val


def _band_names(n):
    return [f"b{i:02d}" for i in range(n)]


def _normalized_ndvi_stack(composite_stack):
    """Per-pixel z-normalized NDVI across the 36-step annual series --
    shape-only signal (removes absolute greenness offset/amplitude), the
    same transform the original signature-matching method relied on."""
    n = len(composite_stack)
    names = _band_names(n)
    raw = ee.Image.cat([c.select("NDVI").rename(b) for c, b in zip(composite_stack, names)])
    ndvi_coll = ee.ImageCollection([c.select("NDVI") for c in composite_stack])
    mean_img = ndvi_coll.reduce(ee.Reducer.mean())
    std_img = ndvi_coll.reduce(ee.Reducer.stdDev()).max(1e-6)  # avoid /0 on flat pixels
    normalized = raw.subtract(mean_img).divide(std_img).rename(names)
    return normalized, names


def derive_self_signatures(aoi_geom, composite_stack, dw_prob, normalized_stack, band_names):
    """Bootstrap per-AOI 'tree' and 'non-tree' shape centroids from Dynamic
    World's own confident pixels -- no external file, no manual labels.
    Pulls a small point sample locally (sklearn needs it client-side),
    everything else stays server-side in Earth Engine."""
    sample_img = normalized_stack.addBands(dw_prob)
    sample_fc = sample_img.sample(
        region=aoi_geom, scale=config.EXPORT_SCALE_M,
        numPixels=config.SIGNATURE_BOOTSTRAP_POINTS * 4,
        seed=config.SIGNATURE_RANDOM_SEED, dropNulls=True, geometries=False,
    )
    rows = sample_fc.getInfo()["features"]
    df = pd.DataFrame([r["properties"] for r in rows]).dropna()
    if df.empty:
        return None  # not enough valid samples (e.g. all-cloud AOI/year) -- caller falls back to persistence-only

    tree_df = df[df["dw_trees_prob"] >= config.DW_HIGH_CONF][band_names]
    nontree_df = df[df["dw_trees_prob"] <= config.DW_LOW_CONF][band_names]
    k = config.SIGNATURE_N_CENTROIDS
    centroids, labels = [], []
    for subset, label in [(tree_df, 1), (nontree_df, 0)]:
        if len(subset) < k:
            continue
        km = KMeans(n_clusters=k, random_state=config.SIGNATURE_RANDOM_SEED, n_init=10).fit(subset.values)
        centroids.extend(km.cluster_centers_.tolist())
        labels.extend([label] * k)
    if not centroids:
        return None
    return centroids, labels


def signature_classify(normalized_stack, band_names, centroids, labels):
    """Nearest-centroid classification, computed server-side in Earth Engine
    via per-band squared-distance sums -- same Euclidean-on-normalized-curve
    method as the original signature-matching approach, just with centroids
    derived automatically instead of loaded from a hand-built file."""
    dist_bands = []
    for c in centroids:
        const = ee.Image.constant(c).rename(band_names)
        dist = normalized_stack.subtract(const).pow(2).reduce(ee.Reducer.sum())
        dist_bands.append(dist)
    dist_stack = ee.Image.cat(dist_bands).rename([f"d{i}" for i in range(len(centroids))])
    min_dist = dist_stack.reduce(ee.Reducer.min())
    is_nearest = dist_stack.eq(min_dist)
    class_const = ee.Image.constant(labels).rename([f"d{i}" for i in range(len(centroids))])
    return is_nearest.multiply(class_const).reduce(ee.Reducer.max()).rename("signature_tree")


def hybrid_classify(aoi_geom, start, end, mode="hybrid"):
    dw_prob = get_dynamic_world_baseline(aoi_geom, start, end)
    composite_stack = build_composite_stack(aoi_geom, start, end)
    features = compute_persistence_features(composite_stack)
    persistence_mask, min_thr, amp_thr = build_persistence_mask(features, aoi_geom)

    uncertain = dw_prob.gt(config.DW_LOW_CONF).And(dw_prob.lt(config.DW_HIGH_CONF))
    signature_mask = None
    sig_meta = {}

    if mode == "merged":
        normalized_stack, band_names = _normalized_ndvi_stack(composite_stack)
        sig_data = derive_self_signatures(aoi_geom, composite_stack, dw_prob, normalized_stack, band_names)
        if sig_data is not None:
            centroids, labels = sig_data
            signature_mask = signature_classify(normalized_stack, band_names, centroids, labels)
            sig_meta = {"n_centroids": len(centroids), "n_tree_centroids": sum(labels)}
        else:
            print("  [merged mode] insufficient bootstrap samples -- falling back to persistence-only for this AOI/year")

    final = ee.Image(0).rename("tree_cover")
    final = final.where(dw_prob.gte(config.DW_HIGH_CONF), 1)
    primary_uncertain_mask = signature_mask if signature_mask is not None else persistence_mask
    final = final.where(uncertain, primary_uncertain_mask)
    final = final.clip(aoi_geom).rename("tree_cover").toByte()

    return {
        "final": final,
        "dw_prob": dw_prob,
        "composite_stack": composite_stack,
        "features": features,
        "min_thr": min_thr,
        "amp_thr": amp_thr,
        "persistence_mask": persistence_mask,
        "signature_mask": signature_mask,
        "uncertain": uncertain,
        "mode": mode,
        "sig_meta": sig_meta,
    }


# Earth Engine's synchronous download endpoint (used by geemap.ee_export_image)
# caps a single request at 50,331,648 bytes (48MB) -- confirmed by hitting it
# directly on a ~5km test patch for a 36-band stack. Tile any export that
# risks exceeding it and mosaic the pieces back together locally, rather
# than switching to a slower async Drive-export + polling workflow.
EE_SYNC_DOWNLOAD_LIMIT_BYTES = 50_331_648
# ROOT CAUSE, found and fixed (2025-10-14): the earlier blanket margin=0.30
# was a band-aid over a wrong per-type assumption, not the real fix. Dynamic
# World's probability band is served as float64 (8 bytes/pixel), not
# float32 (4) -- confirmed directly: predicted ~34MB at 4 bytes, actual was
# 87.5MB, a ~2.6x gap that 8 bytes/pixel explains almost exactly. The NDVI
# stack genuinely is float32 and was fine at the old margin. Blanket-lowering
# the margin to compensate over-tiled EVERYTHING, including exports that
# didn't need it (kodagu_east needed 100 tiles instead of 36 under the old
# fix) -- each extra tile is a fixed-overhead network round-trip, so this
# was the dominant cause of slow runs. Fixed properly: pass the right
# bytes-per-pixel per export type instead of guessing low across the board.
_SAFETY_MARGIN = 0.65  # target this fraction of the hard limit per tile, now that the base estimate is accurate


def _aoi_bounds_deg(aoi_geom):
    coords = aoi_geom.bounds().getInfo()["coordinates"][0]
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    return min(xs), min(ys), max(xs), max(ys)


def _n_tiles_needed(bounds, n_bands, scale, bytes_per_pixel_band=4):
    minx, miny, maxx, maxy = bounds
    mean_lat = (miny + maxy) / 2
    m_per_deg_lon = 111_320 * np.cos(np.radians(mean_lat))
    m_per_deg_lat = 111_320
    width_px = (maxx - minx) * m_per_deg_lon / scale
    height_px = (maxy - miny) * m_per_deg_lat / scale
    total_bytes = width_px * height_px * n_bands * bytes_per_pixel_band
    budget = EE_SYNC_DOWNLOAD_LIMIT_BYTES * _SAFETY_MARGIN
    n_tiles_total = max(1, int(np.ceil(total_bytes / budget)))
    n_side = max(1, int(np.ceil(np.sqrt(n_tiles_total))))
    return n_side  # tiles per axis -> n_side x n_side grid


def _tile_grid(bounds, n_side):
    minx, miny, maxx, maxy = bounds
    xs = np.linspace(minx, maxx, n_side + 1)
    ys = np.linspace(miny, maxy, n_side + 1)
    tiles = []
    for i in range(n_side):
        for j in range(n_side):
            tiles.append((xs[i], ys[j], xs[i + 1], ys[j + 1]))
    return tiles


def _export_one_tile(image, tile_region, tile_path, scale, max_retries=3, timeout_s=90):
    """Transient network errors (connection reset, broken pipe) on a long
    sequence of requests are expected, not exceptional -- confirmed directly:
    a 36-tile export failed on tile 36/36 from a single BrokenPipeError with
    no retry logic to absorb it. Retry with backoff before giving up.

    Also confirmed directly (twice): geemap's underlying download call has
    no timeout, so a stalled connection hangs forever rather than failing.
    First fix used ThreadPoolExecutor + shutdown(wait=False) to avoid
    blocking the retry loop on a hung call -- but ThreadPoolExecutor threads
    are non-daemon, so a genuinely stuck thread then blocked the whole
    PYTHON PROCESS from exiting even after all real work was done (confirmed:
    bundi_mixed finished, printed its results, then sat alive for 20+ more
    minutes with 3 orphaned threads). Fixed properly with a raw daemon
    thread, which the interpreter is allowed to exit without waiting for."""
    import time
    import threading
    last_err = None
    for attempt in range(1, max_retries + 1):
        result = {}

        def _do_export():
            try:
                geemap.ee_export_image(image, filename=tile_path, scale=scale,
                                        region=tile_region, file_per_band=False)
                result["ok"] = True
            except Exception as e:
                result["err"] = e

        t = threading.Thread(target=_do_export, daemon=True)
        t.start()
        t.join(timeout=timeout_s)

        if t.is_alive():
            last_err = TimeoutError(f"export timed out after {timeout_s}s (no response from Earth Engine)")
            print(f"    [retry] tile download HUNG (attempt {attempt}/{max_retries}): {last_err}")
            # thread is daemon -- abandoning it here will NOT block process exit
        elif "err" in result:
            last_err = result["err"]
            print(f"    [retry] tile download failed (attempt {attempt}/{max_retries}): {type(last_err).__name__}: {last_err}")
            time.sleep(2 * attempt)
        elif os.path.exists(tile_path):
            return True
    print(f"    [retry] giving up on this tile after {max_retries} attempts: {last_err}")
    return False


def _export_tiled(image, aoi_geom, out_path, n_bands, scale, max_workers=None, bytes_per_pixel_band=4):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    max_workers = max_workers or config.TILE_DOWNLOAD_WORKERS
    bounds = _aoi_bounds_deg(aoi_geom)
    n_side = _n_tiles_needed(bounds, n_bands, scale, bytes_per_pixel_band=bytes_per_pixel_band)

    if n_side == 1:
        # Confirmed by direct failure: under heavy concurrent load, a single
        # unretried geemap.ee_export_image() call can fail silently -- it
        # prints its own error but doesn't always raise, leaving no file and
        # no exception to catch. Route through the same retry+verify wrapper
        # as the multi-tile path instead of a bare call.
        if not _export_one_tile(image, aoi_geom, out_path, scale):
            raise RuntimeError(f"Export failed after retries, no file written: {out_path}")
        return

    total = n_side * n_side
    workers = min(max_workers, total)
    print(f"    [tiling] request exceeds the {EE_SYNC_DOWNLOAD_LIMIT_BYTES/1e6:.0f}MB sync limit "
          f"-> splitting into {n_side}x{n_side} = {total} tiles, {workers} parallel workers")
    tmp_dir = tempfile.mkdtemp(prefix="treecover_tiles_")
    tile_paths = []
    try:
        jobs = []
        for idx, (tminx, tminy, tmaxx, tmaxy) in enumerate(_tile_grid(bounds, n_side)):
            tile_region = ee.Geometry.Rectangle([tminx, tminy, tmaxx, tmaxy])
            tile_path = os.path.join(tmp_dir, f"tile_{idx:04d}.tif")
            jobs.append((tile_region, tile_path))

        done_count = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_export_one_tile, image, region, path, scale): path for region, path in jobs}
            for fut in as_completed(futures):
                path = futures[fut]
                ok = fut.result()
                done_count += 1
                if ok:
                    tile_paths.append(path)
                print(f"    [tiling] {done_count}/{total} requests finished ({len(tile_paths)} succeeded)")

        if not tile_paths:
            raise RuntimeError("Tiled export produced no output files -- all tiles may have been empty/masked.")
        if len(tile_paths) < total:
            print(f"    [WARNING] only {len(tile_paths)}/{total} tiles succeeded -- "
                  f"mosaic will have gaps where failed tiles were.")

        srcs = [rasterio.open(p) for p in tile_paths]
        mosaic, out_transform = rio_merge(srcs)
        out_meta = srcs[0].meta.copy()
        out_meta.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": out_transform})
        with rasterio.open(out_path, "w", **out_meta) as dst:
            dst.write(mosaic)
        for s in srcs:
            s.close()
        print(f"    [tiling] mosaicked {len(tile_paths)} tiles -> {out_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def export_raster(image, aoi_geom, out_path, scale=config.EXPORT_SCALE_M, n_bands=1, bytes_per_pixel_band=8):
    # Default 8 bytes/pixel: correct for Dynamic World's float64 probability
    # band, which is what this function is mainly used for (single-band
    # exports). Pass 4 explicitly for a known-float32 single-band image.
    _export_tiled(image, aoi_geom, out_path, n_bands=n_bands, scale=scale, bytes_per_pixel_band=bytes_per_pixel_band)


def export_composite_stack(composite_stack, aoi_geom, out_path, band="NDVI", scale=config.EXPORT_SCALE_M,
                            bytes_per_pixel_band=None):
    n = len(composite_stack)
    stacked = ee.Image.cat([c.select(band).rename(f"{band}_{i+1:02d}") for i, c in enumerate(composite_stack)])
    if bytes_per_pixel_band is None:
        # NDVI/EVI composites are float32 (4 bytes) -- confirmed accurate on
        # kodagu_west's 36-tile export. Sentinel-1 VV/VH is NOT float32 the
        # same way -- confirmed directly: assuming 4 bytes caused every tile
        # in a 16-tile SAR export to exceed the real limit by ~2x (predicted
        # ~33MB, actual 65.8MB), the same signature as Dynamic World's
        # float64 band. Default by band name rather than assume one constant
        # covers every Earth Engine data type.
        bytes_per_pixel_band = 8 if band in ("VV", "VH") else 4
    _export_tiled(stacked, aoi_geom, out_path, n_bands=n, scale=scale, bytes_per_pixel_band=bytes_per_pixel_band)


def summarize(result, aoi_geom, scale=config.EXPORT_SCALE_M):
    tree_binary = result["final"]
    dw_prob = result["dw_prob"]
    dw_binary = dw_prob.gte(0.5)
    agreement = tree_binary.eq(dw_binary.toByte())

    bands = [tree_binary.rename("tree"), agreement.rename("agree")]

    method_agreement_available = (
        result.get("signature_mask") is not None and result.get("persistence_mask") is not None
    )
    if method_agreement_available:
        methods_agree = result["persistence_mask"].eq(result["signature_mask"].toByte())
        # Only meaningful where both methods were actually consulted (the uncertain band).
        methods_agree_masked = methods_agree.updateMask(result["uncertain"])
        bands.append(methods_agree_masked.rename("method_agree"))

    stats = ee.Image.cat(bands).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi_geom,
        scale=scale,
        maxPixels=1e10,
        bestEffort=True,
    ).getInfo()

    out = {
        "tree_cover_fraction": stats.get("tree"),
        "agreement_with_dynamic_world": stats.get("agree"),
    }
    if method_agreement_available:
        out["persistence_vs_signature_agreement_in_uncertain_band"] = stats.get("method_agree")
        out.update(result.get("sig_meta", {}))
    return out


def run(aoi_path, start_year, out_dir=None, mode="hybrid", export_stacks=True):
    """export_stacks=False skips the 36-band NDVI/EVI diagnostic exports --
    use this for district-scale AOIs. At full-district size those stacks
    need hundreds of tiles each via the synchronous-download tiling path
    (confirmed by direct size calculation: ~90M pixels x 36 bands is multiple
    GB, vs. the single binary tree-cover band which tiles fine in ~16
    requests) -- hours of sequential requests for diagnostic data that isn't
    the actual deliverable. The classification itself is unaffected; only
    the raw composite-stack export is skipped."""
    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    init_ee()

    gdf, aoi_geom = load_aoi(aoi_path)
    start, end = monitor_window(start_year)
    print(f"AOI: {aoi_path}  |  Window: {start} -> {end}  |  Mode: {mode}  |  Export stacks: {export_stacks}")

    result = hybrid_classify(aoi_geom, start, end, mode=mode)

    tag = os.path.splitext(os.path.basename(aoi_path))[0]
    final_path = os.path.join(out_dir, f"{tag}_{start_year}_{mode}_tree_cover.tif")
    ndvi_stack_path = os.path.join(out_dir, f"{tag}_{start_year}_ndvi_36.tif")
    evi_stack_path = os.path.join(out_dir, f"{tag}_{start_year}_evi_36.tif")

    print("Exporting final tree-cover raster...")
    export_raster(result["final"], aoi_geom, final_path, bytes_per_pixel_band=1)  # uint8 binary mask

    if export_stacks:
        print("Exporting 36-composite NDVI stack...")
        export_composite_stack(result["composite_stack"], aoi_geom, ndvi_stack_path, band="NDVI")
        print("Exporting 36-composite EVI stack...")
        export_composite_stack(result["composite_stack"], aoi_geom, evi_stack_path, band="EVI")
    else:
        ndvi_stack_path = evi_stack_path = None
        print("Skipping NDVI/EVI stack export (export_stacks=False)")

    print("Computing summary stats...")
    summary = summarize(result, aoi_geom)
    summary["ndvi_min_threshold"] = result["min_thr"]
    summary["ndvi_amp_threshold"] = result["amp_thr"]
    summary["mode"] = mode
    print(summary)

    return {"final_raster": final_path, "ndvi_stack": ndvi_stack_path, "evi_stack": evi_stack_path, "summary": summary}


def run_local(aoi_path, start_year, out_dir=None, rolling_window=3, gaussian_sigma=1.0, n_composites=None,
              use_terrain=False, use_sar=False, n_sar_composites=None):
    """The recommended path for real runs. Earth Engine only produces the
    Dynamic World baseline + N cheap, independent per-period composites
    (no cascading fallback graph -- this is what actually avoids the
    timeouts the fully-server-side path hit in testing). All gap-filling,
    smoothing, persistence-feature computation, Otsu thresholding, and the
    final classification run locally via local_classify.py.

    n_composites: override config.N_COMPOSITES_PER_YEAR (default 36). The
    dominant cost on a real run is downloading this stack -- it's genuine
    data volume (36 bands x float32 x ~8M pixels for a ~28km AOI = ~1.1GB),
    not a bug. Fewer composites cuts that volume and download time roughly
    proportionally, at the cost of coarser temporal resolution.

    use_terrain: OFF by default -- tested directly on Bundi (2025-10-14),
    confirmed to make accuracy slightly WORSE (slope alone can't distinguish
    forest from other hillside vegetation). Kept in the code for reference,
    not recommended.

    use_sar: OFF by default -- tested directly on both Bundi and Sirohi
    (2025-10-15), confirmed to NOT improve accuracy (Bundi: 74.3%->73.7%,
    Sirohi: 51.3%->50.3% vs ESA WorldCover -- flat to slightly worse on
    both, same outcome as the terrain experiment). The physics reasoning
    is still sound (SAR backscatter doesn't depend on leaf presence), but
    the specific feature (temporal std of VH over only 12 composites) is
    likely too simple/noisy a stability measure -- real operational SAR
    forest detection uses texture/polarimetric/coherence features, not a
    single std-dev threshold. Kept in the code, not recommended as-is."""
    from . import local_classify

    out_dir = out_dir or config.OUTPUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    init_ee()

    gdf, aoi_geom = load_aoi(aoi_path)
    start, end = monitor_window(start_year)
    n = n_composites or config.N_COMPOSITES_PER_YEAR
    print(f"AOI: {aoi_path}  |  Window: {start} -> {end}  |  Mode: local  |  Composites: {n}  |  SAR: {use_sar}")

    dw_prob = get_dynamic_world_baseline(aoi_geom, start, end)
    raw_stack = build_raw_composite_stack(aoi_geom, start, end, n=n)

    tag = os.path.splitext(os.path.basename(aoi_path))[0]
    dw_path = os.path.join(out_dir, f"{tag}_{start_year}_dw_prob.tif")
    ndvi_raw_path = os.path.join(out_dir, f"{tag}_{start_year}_ndvi_36_raw.tif")
    final_path = os.path.join(out_dir, f"{tag}_{start_year}_local_tree_cover.tif")

    print("Exporting Dynamic World baseline...")
    export_raster(dw_prob, aoi_geom, dw_path, n_bands=1, bytes_per_pixel_band=8)  # float64

    slope_path = None
    if use_terrain:
        slope = get_terrain_slope(aoi_geom)
        slope_path = os.path.join(out_dir, f"{tag}_{start_year}_slope.tif")
        print("Exporting terrain slope...")
        export_raster(slope, aoi_geom, slope_path, n_bands=1, bytes_per_pixel_band=4)

    vv_path = vh_path = None
    if use_sar:
        n_sar = n_sar_composites or config.N_SAR_COMPOSITES
        print(f"Pulling Sentinel-1 SAR ({n_sar} composites)...")
        sar_stack = build_raw_sar_stack(aoi_geom, start, end, n=n_sar)
        vv_path = os.path.join(out_dir, f"{tag}_{start_year}_sar_vv_raw.tif")
        vh_path = os.path.join(out_dir, f"{tag}_{start_year}_sar_vh_raw.tif")
        print("Exporting SAR VV stack...")
        export_composite_stack(sar_stack, aoi_geom, vv_path, band="VV", scale=config.EXPORT_SCALE_M)
        print("Exporting SAR VH stack...")
        export_composite_stack(sar_stack, aoi_geom, vh_path, band="VH", scale=config.EXPORT_SCALE_M)
    print("Exporting raw (unfilled) NDVI composite stack...")
    export_composite_stack(raw_stack, aoi_geom, ndvi_raw_path, band="NDVI")

    print("Running local gap-fill + classification...")
    summary = local_classify.run_local(dw_path, ndvi_raw_path, final_path,
                                        rolling_window=rolling_window, gaussian_sigma=gaussian_sigma,
                                        slope_path=slope_path, vv_path=vv_path, vh_path=vh_path)
    summary["mode"] = "local"

    return {"final_raster": final_path, "dw_raster": dw_path, "ndvi_raw_stack": ndvi_raw_path, "summary": summary}
