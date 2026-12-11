# DeltaSAT backend — GeoTIFF edition (no Google Earth Engine)

Connects the `toolkit.html` WebGIS front-end to the **gbm-delta-toolkit**
(`gbm_delta` package) — and serves that front-end itself:

```bash
python run.py    # starts the backend and opens http://localhost:8000/toolkit.html
```

The map shows the **data region** (dashed GeoTIFF coverage outline + the
tide-gauge stations with water-level readings, `GET /coverage`). The user
draws a **polygon ROI** inside it, selects the **years**, and runs one of
three analyses (or all). Everything is fetched from
`NTahsin/Ganges-Brahmaputra-Meghna-Hydro-morpho` — no Earth Engine, no uploads.

## Processing chain (all analyses, clipped to the polygon ROI)

1. **Water mask** — Otsu threshold of the water index per scene
   (`skimage.filters.threshold_otsu`). Scenes are skipped when < 50 % of the ROI
   is valid or the index histogram is not bimodal (Ashman's D of a
   2-component Gaussian mixture < 1). QC per scene: `scene_qc.csv`.
2. **River mask** — connected components + shape filter
   (`extraction.river_mask.RiverFromGeotiff`); cloud / outside-ROI pixels are
   restored as no-data afterwards.
3. **Intertidal** — per season water frequency of the river masks: land
   f ≤ 0.05, river f ≥ 0.95, intertidal in between and connected to the
   permanent river. Default season: dry, Nov–Apr, named by the year it ends.

| Button | Analysis id | Method |
|---|---|---|
| Intertidal extent | `intertidal` | chain 1–3 → yearly maps + area (km²) |
| Intertidal elevation | `elevation` | waterline DEM (Khan et al. 2019 / pyIntertidalDEM): 0.5 contours of each scene's river mask in the intertidal zone, referenced to the water-surface profile at the image time, linear Delaunay gridding; per-pixel σ and volume above `volRefM` |
| Intertidal lifespan | `lifespan` | `morphodynamics.lifespan_v2.run_analysis` → 1/(1 − P_II,annual), block-bootstrap CI |
| Channel movement | `migration` | banks from the yearly maps (channel or shore edge) → `channel.metrics.compute_migration` (EDT, m/yr) between consecutive seasons |
| Water-surface profile | `profile` | gauge levels at each image time interpolated along the channel axis (linear, nearest, cubic spline, ordinary kriging); leave-one-out RMSE per method |
| Tide coverage | `tide` | water level at each image time (local cubic interpolation of the gauge record) vs. the gauge's range in the same season → spread, low/high-tide offsets (Bishop-Taylor et al. 2019), with a ± time-uncertainty test |

**On the map (WebGIS).** Every map result is a georeferenced layer:
rasters are reprojected to Web Mercator (EPSG:3857) before they are drawn,
so they sit exactly on the basemap. The *Results on the map* panel steps
through seasons (year slider), sets opacity and shows the legend; clicking
the map calls `GET /jobs/{id}/identify` and lists the state, water frequency
and image count of that pixel in every season, plus its lifespan. Tide
gauges are coloured by how much of their tide range the images cover.
All layers are also saved as GeoTIFFs for QGIS.

Image acquisition times are not stored in the database. Put a
`scene_times.csv` (date or Landsat scene ID + scene-centre time in UTC, or
GEE `system:time_start` in ms) in `WORK_DIR/_geodata/` or point
`SCENE_TIMES_CSV` to it; otherwise a nominal 04:05 UTC ± 30 min is assumed
and reported. Gauge clocks are assumed to be Bangladesh Standard Time (UTC+6).

## Job spec

```json
{
  "roi": {"type": "Polygon", "coordinates": [[[90.4,22.2],[91.1,22.2],[91.1,22.8],[90.4,22.8],[90.4,22.2]]]},
  "index": "fused", "threshold": "otsu", "season": "dry",
  "years": [1997, 2018],
  "minValidFrac": 0.5, "minAshmanD": 1.0, "minScenes": 2,
  "minComponentPx": 56, "elongation": 20, "bankType": "channel",
  "overpassUTC": "04:05", "timeUncertMin": 30, "gaugeUtcOffsetH": 6,
  "profileMethod": "linear", "volRefM": 0.0,
  "analyses": ["intertidal", "elevation", "lifespan", "migration", "tide", "profile"]
}
```

`roi` is optional GeoJSON (WGS84); without it the full scene footprint is
used. Results contain `status`, `files` (GeoTIFF/CSV download URLs) and
`layers` (map PNGs with bounds — auto-overlaid in Leaflet — and
time-series graphs).

## Quick start

```bash
cd demo
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

`MOCK_MODE=0` forces live, `MOCK_MODE=1` placeholders; default `auto` is
live whenever `gbm_delta` imports. Optional `GITHUB_TOKEN` raises the
GitHub API rate limit. The toolkit resolves the package from
`../gbm-delta-toolkit` (or `TOOLKIT_DIR`, or an installed `gbm_delta`).

## Caveats

- **Lifespan / migration need ≥ 2 years** of classified maps; with fewer,
  the status line says so and returns what exists.
- **Intertidal extent needs ≥ `minScenes`** (default 2) scenes per year.
- Scenes of different Landsat rows have different grids — draw the ROI
  within one row's footprint or extend scenes in the database.
