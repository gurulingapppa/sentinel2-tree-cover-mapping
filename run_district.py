"""
run_district.py
-----------------
CLI entry point. Reusable for any district/AOI -- just point it at a
boundary file and a start year.

    python run_district.py --aoi /path/to/district.shp --year 2024                  # recommended: local mode
    python run_district.py --aoi /path/to/district.shp --year 2024 --mode hybrid    # fully server-side (slow/unreliable at scale, see below)
    python run_district.py --aoi /path/to/district.shp --year 2024 --mode merged    # hybrid + self-derived signatures

--mode local (default, RECOMMENDED): Earth Engine only produces the Dynamic
World baseline + 36 cheap per-period composites; gap-filling, smoothing,
Otsu thresholding and classification all run locally (local_classify.py).
Confirmed working and fast on real AOIs.

--mode hybrid / merged: fully server-side classification. The gap-fill
cascade in this path was confirmed by direct testing to time out on
real AOIs (a ~1,260-operation Earth Engine graph gets re-evaluated on every
export request) -- kept available for the "merged" self-derived-signature
logic, which still needs a server-side normalized stack, but not recommended
for routine runs.

Produces, in config.OUTPUT_DIR (or --out):
  local mode:          <tag>_<year>_local_tree_cover.tif  (+ dw_prob.tif, ndvi_36_raw.tif)
  hybrid/merged mode:   <tag>_<year>_<mode>_tree_cover.tif  (+ ndvi_36.tif, evi_36.tif unless --no-stacks)
"""
import argparse
import sys
from treecover.pipeline import run, run_local

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", required=True, help="Path to district/AOI boundary (shp or geojson)")
    ap.add_argument("--year", type=int, required=True, help="Start year of the May->Apr monitoring window")
    ap.add_argument("--out", default=None, help="Output directory (default: config.OUTPUT_DIR)")
    ap.add_argument("--mode", default="local", choices=["local", "hybrid", "merged"],
                     help="local = fast, recommended (default). hybrid/merged = fully server-side, "
                          "confirmed slower/unreliable at scale -- see module docstring.")
    ap.add_argument("--no-stacks", action="store_true",
                     help="(hybrid/merged only) Skip the 36-band NDVI/EVI diagnostic exports.")
    ap.add_argument("--rolling-window", type=int, default=3,
                     help="(local only) Rolling-mean smoothing window in composite periods. Default 3.")
    ap.add_argument("--composites", type=int, default=None,
                     help="(local only) Override composites/year (default 36). Lower = faster download, "
                          "coarser temporal resolution -- e.g. --composites 12 for quick dev/tuning runs.")
    ap.add_argument("--sar", action="store_true",
                     help="(local only, experimental) Enable the Sentinel-1 SAR rescue branch -- "
                          "OFF by default: tested on Bundi/Sirohi, confirmed to not improve accuracy "
                          "as currently implemented. See tree_cover_pipeline.py run_local() docstring.")
    args = ap.parse_args()

    try:
        if args.mode == "local":
            result = run_local(args.aoi, args.year, args.out, rolling_window=args.rolling_window,
                                n_composites=args.composites, use_sar=args.sar)
        else:
            result = run(args.aoi, args.year, args.out, mode=args.mode, export_stacks=not args.no_stacks)
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(1)

    print("SUCCESS")
    print(result["summary"])
