# DeltaSAT

**An open-source WebGIS toolkit for intertidal and channel change in the Lower Meghna–Tentulia estuary (Bengal delta).**

DeltaSAT combines Landsat water-index images (1996–2018, 30 m) with field tide-gauge records. It maps intertidal land and its elevation and lifespan, measures how fast channel banks move, and checks how much of the tide the satellite images captured. It runs in a web browser: no GIS or coding is needed to use it.

There are two ways to use it:

| | Prototype website | On your own computer |
|---|---|---|
| What you need | A web browser | Python 3.9 or newer |
| Start | Open the link below | `python run.py` |
| Speed | Shared server: one analysis at a time | Your computer, as fast as it allows |
| Results kept | 24 hours (download them) | Until you delete them |
| Best for | Trying DeltaSAT, demonstrations | Research use, large areas, long periods |

---

## 1. Prototype website

**http://141.148.247.150/toolkit.html**

The prototype website runs the same code as this repository on a small free server.

- Analyses run one at a time. If someone else's analysis is running, the page shows your place in the queue.
- The server is small, so large areas or long periods can take many minutes. For those, run DeltaSAT on your own computer (Section 2).
- Download what you need: results are deleted from the server after 24 hours.
- The website is a prototype and may occasionally be offline.

## 2. Run DeltaSAT on your own computer

Requires **Python 3.9 or newer** and an internet connection (for the first download of each satellite scene and for the basemaps).

1. **Download the code.** Clone this repository, or click **Code → Download ZIP** and unzip it. Keep the `demo/` and `gbm-delta-toolkit/` folders side by side.
2. **Open a terminal in the `demo` folder.**
   ```bash
   cd path/to/DeltaSAT-/demo
   ```
3. **Create and activate a virtual environment** (recommended).
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   .venv\Scripts\activate           # Windows (PowerShell)
   ```
4. **Install the requirements.**
   ```bash
   pip install -r requirements.txt
   ```
5. **Start DeltaSAT.**
   ```bash
   python run.py
   ```
   The toolkit opens in your browser at **http://localhost:8000/toolkit.html**. Stop it with **Ctrl+C** in the terminal.

The first run of each period downloads its satellite scenes (15–21 MB each) and keeps them on your computer, so later runs are faster.

**Optional settings** (environment variables, set before `python run.py`):

| Variable | Use |
|---|---|
| `GITHUB_TOKEN` | A read-only GitHub token, if downloads stop because of GitHub's rate limit |
| `WORK_DIR` | Folder for downloaded data and results (default `demo/_jobs`) |
| `SCENE_TIMES_CSV` | CSV with the real acquisition time of each scene (otherwise 04:05 UTC ± 30 min is assumed) |
| `PORT` | Port number (default 8000) |
| `MOCK_MODE=1` | Placeholder results, for demonstrations without data |

## 3. Quick start

The website and the local version work the same way.

1. Wait until the dashed **data region** and the **tide gauges** appear on the map.
2. **Choose an area:** draw a polygon (click the corners, then click the first corner to finish; Esc cancels), or click **Use whole region**.
3. **Choose the years.** Seasons are dry seasons named by the year they end: season "1998" is November 1997 to April 1998. Lifespan and migration need at least two seasons.
4. **Run** one analysis, or **Run all analyses** (faster than running them one by one, because they share the first steps).
5. **Read the results:** move the year slider, click a point on the map for its class, water frequency and elevation per season, and open the graphs and downloads in the results drawer.

**Example:** 90.55–90.95° E, 22.55–22.95° N, 1996–1998, all analyses: about 1 minute on a laptop with the data already downloaded; longer on the prototype website.

## 4. What DeltaSAT calculates

| Analysis | Question | Main output |
|---|---|---|
| Intertidal extent | How much intertidal land is there each season? | Class map (land, river, intertidal); area in km² |
| Elevation | How high is the intertidal land? | Elevation map (m) with uncertainty; sediment volume |
| Lifespan | How long does intertidal land last? | Lifespan (years) with confidence intervals; lifespan maps |
| Channel migration | How fast do the banks move? | Bank lines; rate (m/yr) |
| Tide-range capture | Did the images see the whole tide? | Share of the tide range imaged, per gauge and season |
| Water-surface profile | What was the water level along the channel at each image? | Profiles; accuracy (RMSE) of four interpolation methods |

The equations, assumptions and limits of each method are on the method pages of the website (*How this is calculated*) and in the [user manual](DeltaSAT%20User%20Manual.pdf). Every map can be downloaded as a GeoTIFF for QGIS or ArcGIS, and every table as a CSV.

## 5. Data

All data come from the open database [NTahsin/Ganges-Brahmaputra-Meghna-Hydro-morpho](https://github.com/NTahsin/Ganges-Brahmaputra-Meghna-Hydro-morpho) and are downloaded only when an analysis needs them. No Google Earth Engine account is needed.

- **Satellite:** 150 Landsat 5 TM and Landsat 8 OLI scenes (1996–2018, 30 m, clouds masked), each as a fused water index (MNDWI + AWEI)/2 and as MNDWI.
- **Tide gauges:** water levels from 10 stations on the Lower Meghna and Tentulia channels (2-hourly in the 1990s, more frequent later).

## 6. Repository contents

| Folder or file | Content |
|---|---|
| `demo/` | The web application: web pages, server (`app.py`), launcher (`run.py`), analysis pipeline (`pipeline.py`) and data access (`geodata.py`, `hydro.py`) |
| `gbm-delta-toolkit/` | The `gbm_delta` Python package with the analysis methods |
| `DeltaSAT User Manual.pdf` | Full user manual: settings, outputs, limitations, troubleshooting |
| `Dockerfile`, `deploy/`, `DEPLOY.md` | Hosting DeltaSAT on a server (how the prototype website is run) |

## 7. Limitations

- *Intertidal* means wet in some but not all dry-season images; it is not a tidal-datum zone. Run **Tide-range capture** before comparing seasons.
- Elevation exists only between the lowest and highest water levels that the images captured.
- Image times are assumed (04:05 UTC ± 30 min) unless real scene times are supplied.
- At 30 m resolution, features narrower than about 60–90 m are not resolved.
- Lifespans across multi-year gaps are upper estimates; migration rates are lower bounds.
- DeltaSAT shows where and how fast the estuary changes, not why.

## 8. Citation and licence

Tahsin, N., Nienhuis, J., Hoitink, A.J.F. (2026). *DeltaSAT: an open-source WebGIS toolkit for intertidal and channel change in the Bengal delta.* https://github.com/NTahsin/DeltaSAT-

Released under the Apache License 2.0 (see `LICENSE`). Landsat data courtesy of the U.S. Geological Survey; please credit the tide-gauge data providers as stated in the data repository.

Developed during an Engineering Doctorate at Wageningen University & Research.
