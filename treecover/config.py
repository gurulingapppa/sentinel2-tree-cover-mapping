"""
config.py
---------
All tunables for the tree-cover pipeline live here. No credentials, no
per-region signature files, no proprietary dependency -- the only external
service this pipeline talks to is Google Earth Engine (free, public data).
"""
import os

# Your Google Cloud project ID with the Earth Engine API enabled. Read from
# the GEE_PROJECT environment variable so no account details live in code:
#   export GEE_PROJECT="your-cloud-project-id"
GEE_PROJECT = os.environ.get("GEE_PROJECT")

# Standard annual monitoring window used for every district/year going
# forward: 1 May -> 30 Apr next year (matches the agricultural year and
# gives a clean ~10-day composite cadence -> 36 steps/year).
MONITOR_START_MONTH_DAY = (5, 1)     # (month, day)
N_COMPOSITES_PER_YEAR = 36

# Sentinel-1 SAR composites/year -- deliberately coarser than optical (12 =
# monthly). SAR's role here is measuring BACKSCATTER STABILITY over the year
# (forest = stable woody structure; cropland = volatile due to tillage/
# planting/harvest), not fine phenology timing, so monthly cadence is a
# methodologically justified choice, not a shortcut -- this also keeps SAR
# data volume well under the optical stack's.
N_SAR_COMPOSITES = 12

# SAR stability threshold is self-calibrated (Otsu) per-AOI like everything
# else. ENABLE_SAR_RESCUE defaults OFF: tested directly on Bundi and Sirohi
# (2025-10-15), confirmed to NOT improve accuracy on either (flat to
# slightly worse vs ESA WorldCover on both) -- the reasoning (SAR doesn't
# depend on leaf presence) is sound, but temporal std of VH over 12
# composites is too simple/noisy a stability feature as implemented. Kept
# available for experimentation, not recommended as the default.
ENABLE_SAR_RESCUE = False

# Sentinel-2 cloud masking via the Scene Classification Layer (SCL band).
# Values masked out: 3=cloud shadow, 8=cloud medium prob, 9=cloud high prob,
# 10=thin cirrus. 11 (snow/ice) is kept since it's not a cloud artifact.
SCL_CLOUD_CLASSES = [3, 8, 9, 10]

# Dynamic World baseline confidence bands. Pixels with trees-probability
# >= DW_HIGH_CONF are accepted as tree with no further check; pixels <=
# DW_LOW_CONF are accepted as non-tree. Everything in between is "uncertain"
# and gets refined by the Sentinel-2 NDVI/EVI persistence rule.
#
# DW_LOW_CONF raised 0.15 -> 0.22 (first empirical tuning pass, 2025-10-13):
# kodagu_west validation showed 100% tree precision but only 65% recall vs.
# ESA WorldCover -- i.e. we never falsely call non-tree a tree, but we miss
# real trees. That pattern means real-but-faint tree signals were getting
# summarily zeroed out by DW_LOW_CONF before our own persistence rule got a
# chance to evaluate them. Widening the uncertain band gives more borderline
# pixels to the more nuanced local check instead of an outright DW reject.
# This is a real precision/recall tradeoff, not a free fix -- validate again
# after this change rather than assume it worked.
DW_HIGH_CONF = 0.65
DW_LOW_CONF = 0.22

# Sentinel-2 collection + resolution
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
EXPORT_SCALE_M = 10

# Reference product used ONLY for accuracy validation (validate_tree_cover.py)
# -- never used in training/classification, so it's a genuinely independent
# check, not circular validation against our own inputs.
ESA_WORLDCOVER = "ESA/WorldCover/v200"
WORLDCOVER_TREE_CLASS = 10  # ESA WorldCover class code for "Tree cover"

# --- Merged-method (self-derived signature matching) settings ---
# Number of bootstrap sample points pulled per class (tree / non-tree) from
# Dynamic World's own confident pixels, used to derive per-AOI phenology
# signatures via k-means -- no external signature file, no manual labels.
SIGNATURE_BOOTSTRAP_POINTS = 600
SIGNATURE_N_CENTROIDS = 3   # centroids per class (captures dense vs sparse canopy shapes)
SIGNATURE_RANDOM_SEED = 42

# Parallel tile downloads -- this is network/server-wait bound (Earth Engine
# rendering + transfer per tile), not local-CPU bound, so thread count isn't
# limited by physical cores the way CPU-bound work would be. Raised from 5
# to 8 after confirming 5-way concurrency completed a 36-tile export with
# zero failures on kodagu_west (2025-10-13) -- proven stable, pushing higher.
TILE_DOWNLOAD_WORKERS = 8

# Output directory (created if missing)
OUTPUT_DIR = os.environ.get("TREECOVER_OUTPUT_DIR", "outputs")
