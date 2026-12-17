# Sentinel-2 Tree Cover Mapping

[![tests](https://github.com/gurulingapppa/sentinel2-tree-cover-mapping/actions/workflows/tests.yml/badge.svg)](https://github.com/gurulingapppa/sentinel2-tree-cover-mapping/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

A district-agnostic, **label-free** tree-cover classifier for India, built only on free public data
(Sentinel-2, Google Dynamic World, Sentinel-1) through Google Earth Engine. Point it at any boundary file
and a year; it produces a 10 m binary tree-cover map and validates itself against an independent reference
(ESA WorldCover).

![Kodagu West, Western Ghats](docs/images/kodagu_west_comparison.png)

## The problem

Global land-cover products are good at dense evergreen forest but struggle with the forest types that
matter most for Indian forestry programmes:

- **Dry-deciduous forest** (Aravalli hills, Rajasthan) loses its leaves for months. Its NDVI curve looks like
  cropland, and Dynamic World is unsure about it (median tree probability 0.28 on the pixels we missed vs
  0.66 on the ones we caught).
- **Mixed agri-forest landscapes**, where orchards, long-season crops and scrub sit between tree and non-tree.

Hand-labelling training data for every district does not scale. This pipeline needs **zero manual labels
and zero per-district tuning**: every threshold is self-calibrated from the area's own pixel distribution.

## How it works

```mermaid
flowchart LR
    A[AOI boundary<br/>+ year] --> B[Earth Engine]
    B --> C[Dynamic World<br/>tree probability]
    B --> D[36 Sentinel-2 NDVI<br/>10-day composites<br/>cloud-masked via SCL]
    C --> E{DW confidence}
    E -- "≥ 0.65" --> T[Tree]
    E -- "≤ 0.22" --> N[Non-tree]
    E -- uncertain band --> F[Local processing<br/>gap-fill + smooth]
    D --> F
    F --> G[Persistence features<br/>annual min, amplitude]
    G --> H[Otsu thresholds<br/>self-calibrated per AOI]
    H --> T
    H --> N
    T & N --> V[Validation vs<br/>ESA WorldCover]
```

1. **Confidence gating.** Dynamic World's median tree probability for the May–April monitoring year.
   Confident pixels are accepted as-is; only the uncertain band (0.22–0.65) is re-decided.
2. **Phenology persistence.** For the uncertain band, a 36-step Sentinel-2 NDVI series is cloud-masked,
   gap-filled (linear interpolation + edge extrapolation), and smoothed (rolling mean + Gaussian). Trees hold a
   high annual minimum and low seasonal amplitude; crops crash to bare soil.
3. **Self-calibrated thresholds.** The min/amplitude cut-offs come from Otsu's method on the AOI's own
   distribution, so the same code runs in the Western Ghats and arid Rajasthan without retuning.
4. **Independent validation.** Stratified random sampling (Olofsson et al. 2014) against ESA WorldCover v200,
   which the classifier never sees. Agreement with Dynamic World is also reported, clearly labelled as
   *not* independent.

### Engineering decisions worth noting

- **Hybrid cloud/local split.** The first, fully server-side version timed out on real AOIs: its gap-fill
  cascade built a ~1,260-operation Earth Engine graph that was re-evaluated on every tile request. Moving
  gap-filling and classification into vectorised NumPy made runs fast and reliable
  ([`local_classify.py`](treecover/local_classify.py)).
- **Tiled parallel export.** Earth Engine's synchronous download caps at 48 MB. Exports are split into a
  tile grid sized from the real bytes-per-pixel of each data type (Dynamic World and Sentinel-1 are
  float64, not float32: assuming 4 bytes caused 2× overruns), downloaded on 8 threads with retry and
  daemon-thread timeouts, then mosaicked.
- **Grid alignment.** Independently tiled exports landed up to ~7 m apart, which silently destroyed
  pixel-wise accuracy (a near-zero Kappa despite plausible totals). Every raster is now reprojected onto
  one reference grid before comparison.

## Results

Validation against **ESA WorldCover v200** (independent), 300 points per AOI stratified by predicted class,
monitoring year 2025:

| AOI | Landscape | Overall acc. | Kappa | Tree IoU | Tree precision | Tree recall |
|---|---|---:|---:|---:|---:|---:|
| Kodagu East | Western Ghats forest | **84.7%** | 0.69 | 0.75 | 0.91 | 0.81 |
| Hisar | Haryana mixed agri | **79.7%** | 0.59 | 0.62 | 0.65 | 0.92 |
| Kodagu Centre | Western Ghats forest | **77.0%** | 0.54 | 0.68 | 0.98 | 0.69 |
| Bundi | Aravalli dry-deciduous forest | **74.3%** | 0.49 | 0.55 | 0.64 | 0.81 |
| Kodagu West | Western Ghats forest | **73.0%** | 0.46 | 0.65 | 1.00 | 0.65 |
| Bundi (mixed) | agri + scrub | 55.7% | 0.11 | 0.19 | 0.21 | 0.69 |
| Sirohi (mixed) | arid agri + scrub | 51.3% | 0.03 | 0.06 | 0.07 | 0.63 |

Full confusion matrices: [`results/accuracy_reports/`](results/accuracy_reports/).

**Honest reading:** the method is reliable on forest-dominated landscapes (73–85%). On sparse, arid mixed
landscapes, where trees are under 15% of the area, tree precision collapses: scattered scrub and orchards get
called tree. That is the open problem the experiments below go after.

| | |
|---|---|
| ![Bundi](docs/images/bundi_forest_verified_densematch_comparison.png) | ![Hisar](docs/images/hisar_mixed_comparison.png) |

## Experiments: what I tried and what the data said

Every idea was tested against the same independent reference before being kept or rejected. Code lives
in [`experiments/`](experiments/); the reasoning is in each function's docstring.

**Rescue branches for dry-deciduous forest** (Bundi, same 300-point protocol):

| Variant | OA | Kappa | Tree IoU | Verdict |
|---|---:|---:|---:|---|
| Baseline (DW + NDVI persistence) | **74.3%** | **0.49** | **0.55** | kept |
| + Sentinel-1 SAR backscatter stability | 73.7% | 0.47 | 0.52 | rejected: VH std over 12 composites is too noisy |
| + SRTM terrain slope | 71.0% | 0.42 | 0.48 | rejected: hillside scrub looks the same |
| Green-duration rule *replacing* DW | 62.0% | 0.24 | 0.26 | rejected |
| + Green-duration rescue (bimodal-crop filtered) | 74.0% | 0.48 | 0.52 | wash: recall 0.81→0.88, precision 0.64→0.55 |
| + Green-duration rescue + NDVI texture gate | 71.7% | — | — | rejected: 10 m texture can't separate orchards |

**Self-training (most promising).** [`exp_selftrained.py`](experiments/exp_selftrained.py) uses Dynamic
World's *confident* pixels as free training labels for a LightGBM classifier over each pixel's full NDVI
time-series signature, then lets it decide the uncertain band. It is re-trained per AOI, so it stays
label-free. Scored against WorldCover on **every pixel** of each AOI (5–10 M pixels), Cohen's Kappa:

| AOI | Baseline rule | Dynamic World alone | **Self-trained LightGBM** |
|---|---:|---:|---:|
| Kodagu West | 0.621 | 0.683 | **0.699** |
| Kodagu East | 0.668 | **0.775** | 0.774 |
| Kodagu Centre | 0.598 | **0.662** | 0.653 |
| Bundi (forest) | 0.283 | 0.418 | **0.446** |
| Sirohi (mixed) | 0.054 | 0.202 | **0.264** |
| Bundi (mixed) | 0.065 | 0.094 | **0.141** |
| Hisar (mixed) | **0.437** | 0.278 | 0.337 |

Self-training beats the rule-based baseline on 6 of 7 AOIs and Dynamic World alone on 5 of 7 (the other
two are within 0.01). Its biggest gains are on the hardest, mixed landscapes. Raw numbers:
[`results/selftrained_eval.csv`](results/selftrained_eval.csv). Promoting it into the main pipeline is the
next step.

## Quick start

```bash
git clone https://github.com/gurulingapppa/sentinel2-tree-cover-mapping.git
cd sentinel2-tree-cover-mapping
pip install -r requirements.txt

# one-time Earth Engine setup
earthengine authenticate
export GEE_PROJECT="your-cloud-project-id"

# classify one AOI for the May 2024 – Apr 2025 monitoring year
python run_district.py --aoi aois/kodagu_east.geojson --year 2024

# validate against ESA WorldCover
python -m treecover.validate --aoi aois/kodagu_east.geojson --year 2024
```

Outputs (GeoTIFFs + an accuracy report) go to `outputs/`, or set `TREECOVER_OUTPUT_DIR`.
Use `--composites 12` for a quick, coarser run.

Run the unit tests (no Earth Engine account needed; they use synthetic rasters):

```bash
pip install pytest && pytest -q
```

## Repository layout

```
treecover/
  config.py          all tunables, each with the experiment that justified it
  pipeline.py        Earth Engine: composites, Dynamic World, tiled export
  local_classify.py  NumPy: gap-fill, smoothing, Otsu, classification
  validate.py        stratified accuracy assessment vs ESA WorldCover
run_district.py      CLI entry point
experiments/         rescue-branch and self-training experiments
aois/                test areas (Western Ghats, Aravalli, Haryana, Himalaya)
results/             accuracy reports and experiment tables
tests/               unit tests on synthetic data
```

## Tech stack

Google Earth Engine · Sentinel-2 L2A · Sentinel-1 GRD · Dynamic World · ESA WorldCover · Python ·
NumPy / SciPy · rasterio · GeoPandas · scikit-learn · LightGBM · geemap

## References

- Brown et al. (2022). *Dynamic World, near real-time global 10 m land use land cover mapping.* Scientific Data.
- Zanaga et al. (2022). *ESA WorldCover 10 m 2021 v200.*
- Olofsson et al. (2014). *Good practices for estimating area and assessing accuracy of land change.* Remote Sensing of Environment.
- Otsu, N. (1979). *A threshold selection method from gray-level histograms.* IEEE Trans. SMC.

## License

MIT. See [LICENSE](LICENSE).
