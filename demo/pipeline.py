"""
pipeline.py — DeltaSAT analysis orchestrator (no-GEE, polygon-ROI edition).

Imagery and water levels come from the GitHub hydro-morphological database
(demo/geodata.py, demo/hydro.py); nothing is uploaded and no Earth Engine
account is needed. Every analysis is clipped to the user's polygon ROI.

Processing chain (shared by all analyses, run once per job)
----------------------------------------------------------
  1. Water mask   Otsu threshold of the chosen water index, per scene
                  (scenes rejected when < minValidFrac of the ROI is valid or
                  the index histogram is not bimodal: Ashman's D of a
                  2-component Gaussian mixture < minAshmanD)  -> 01_water_mask/
  2. River mask   connected components + shape filter (RiverFromGeotiff),
                  then cloud/outside-ROI pixels restored as no-data
                                                       -> 03_river_mask/
  3. Intertidal   per season-year water frequency f = N_wet / N_valid of the
                  river masks: land f <= freqLow, river f >= freqHigh,
                  intertidal in between, and connected to the permanent river;
                  pixels with N_valid < minScenes are no-data -> 04_intertidal/
Then, from the yearly maps:
  lifespan   annual P(I->I) and lifespan 1/(1 - P_II)  (morphodynamics.lifespan_v2)
  migration  channel banks from the yearly maps, EDT migration rate between
             consecutive classified years             (channel.metrics.compute_migration)
  tide       tide-range coverage: water level at each image's acquisition time
             vs. the full range measured by the field tide gauges
             (Bishop-Taylor et al. 2019 spread / low- and high-tide offsets)

Season (spec["season"]): "dry" (default) uses Nov-Apr scenes and labels each
dry season by the year it ends in (Nov 1995-Apr 1996 = 1996), so the
pre- and post-monsoon dry seasons are never merged; "all" uses calendar years.

Toolkit resolution: env TOOLKIT_DIR -> ../gbm-delta-toolkit -> ../gbm-toolkit
-> installed gbm_delta. MOCK_MODE: "1" placeholders, "0" force live,
"auto" live when the toolkit imports.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

TOOLKIT_DIR = os.getenv("TOOLKIT_DIR", "")
WORK_ROOT = Path(os.getenv("WORK_DIR", "./_jobs")).resolve()

# Defaults: one place, mirrored in toolkit.html (Advanced settings).
DEFAULTS = dict(
    index="fused", threshold="otsu", season="dry",
    minValidFrac=0.5,        # BoR D6: >= 50 % of the ROI valid, else skip scene
    minAshmanD=1.0,          # reject non-bimodal scenes (companion research)
    minComponentPx=56, elongation=20.0,
    minScenes=2,             # min valid observations per pixel and season-year
    freqLow=0.05, freqHigh=0.95,
    connectedOnly=True,      # intertidal must connect to the permanent river
    bankType="channel",      # "channel": permanent-river edge; "shore": land/wet edge
    overpassUTC="04:05",     # nominal Landsat scene-centre time over the estuary
    timeUncertMin=30,        # +/- window used when the nominal time is assumed
    gaugeUtcOffsetH=6.0,     # gauge clock = Bangladesh Standard Time (UTC+6)
    maxGaugeGapMin=180,      # max gap between gauge readings used (2-hourly logs)
    minSpread=0.5,           # spread below this = inadequate tidal sampling
    profileMethod="linear",  # water-surface interpolation: linear|nearest|cubic|kriging
    volRefM=0.0,             # reference level for intertidal sediment volume (m, gauge datum)
)
DRY_MONTHS = {11, 12, 1, 2, 3, 4}
LAND, RIVER, INTERTIDAL, NODATA = 0, 1, 2, 255


def _p(spec, key):
    v = spec.get(key)
    return DEFAULTS[key] if v in (None, "") else v


# --------------------------------------------------------------------------- #
# toolkit resolution
# --------------------------------------------------------------------------- #
def _toolkit_candidates() -> list[Path]:
    here = Path(__file__).resolve().parent
    cands = [Path(TOOLKIT_DIR)] if TOOLKIT_DIR else []
    cands += [here.parent / "gbm-delta-toolkit", here.parent / "gbm-toolkit",
              here / "gbm-delta-toolkit"]
    return [c for c in cands if (c / "gbm_delta" / "__init__.py").exists()]


_API = None


def _api() -> SimpleNamespace:
    """Import the toolkit once; return the functions this pipeline uses."""
    global _API
    if _API is not None:
        return _API
    tried = [str(c) for c in _toolkit_candidates()]
    for c in tried:
        if c not in sys.path:
            sys.path.insert(0, c)
    try:
        import gbm_delta
        from skimage.filters import threshold_otsu
        from gbm_delta.extraction.river_mask import RiverFromGeotiff
        from gbm_delta.morphodynamics.lifespan_v2 import Config, run_analysis
        from gbm_delta.channel.metrics import compute_migration
        _API = SimpleNamespace(
            source=f"gbm_delta {getattr(gbm_delta, '__version__', '?')} "
                   f"({', '.join(tried) or 'installed'})",
            threshold_otsu=threshold_otsu,
            RiverFromGeotiff=RiverFromGeotiff,
            lifespan_Config=Config, lifespan_run=run_analysis,
            compute_migration=compute_migration)
        return _API
    except ImportError as exc:
        raise RuntimeError(
            f"gbm-delta-toolkit not importable (looked in: {tried or 'sys.path'};"
            f" last error: {exc}). Set TOOLKIT_DIR or place gbm-delta-toolkit "
            "next to demo/, and install its dependencies.") from exc


def toolkit_available() -> bool:
    try:
        _api()
        return True
    except Exception:
        return False


def resolve_mode(log) -> str:
    forced = os.getenv("MOCK_MODE", "auto").strip().lower()
    if forced == "1":
        return "mock"
    if forced == "0":
        _api()
        return "live"
    try:
        _api()
        return "live"
    except Exception as exc:
        log(f"gbm_delta toolkit unavailable ({exc}) — running in MOCK mode")
        return "mock"


# --------------------------------------------------------------------------- #
# workspace + small helpers
# --------------------------------------------------------------------------- #
def workspace(job_id: str) -> Path:
    d = WORK_ROOT / job_id
    for sub in ("01_index", "01_water_mask", "02_staged", "03_river_raw",
                "03_river_mask", "04_intertidal", "05_lifespan",
                "06_channel", "07_tide", "out"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def _collect(out_dir: Path, exts=(".png", ".csv", ".tif")) -> list[str]:
    return sorted(str(p) for e in exts for p in out_dir.rglob(f"*{e}"))


def _placeholder_png(path: Path, title: str, subtitle: str = "") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(16, 9), dpi=60)
        fig.patch.set_facecolor("#f5f0e6"); ax.axis("off")
        ax.text(.5, .56, title, ha="center", fontsize=30, color="#2f3b3a",
                weight="bold")
        ax.text(.5, .42, subtitle or "MOCK output — install the gbm_delta "
                "toolkit (and its deps) for real results", ha="center",
                fontsize=15, color="#5f7b86")
        fig.savefig(path, facecolor=fig.get_facecolor()); plt.close(fig)
    except Exception:
        path.write_text(f"{title}\n{subtitle}\n")


def _date_of(name: str) -> str:
    stem = Path(name).stem
    m = re.search(r"(\d{4}-\d{2}-\d{2})", stem)
    if m:
        return m.group(1)
    m = re.search(r"(?<!\d)(\d{4})(\d{2})(\d{2})(?!\d)", stem)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else stem


def _year_of(name: str) -> int:
    return int(re.search(r"(\d{4})", Path(name).stem).group(1))


def _sensor_of(name: str) -> str:
    m = re.search(r"(L[CTEMO]0\d)_\d{6}_\d{8}", name)
    return m.group(1) if m else ""


def _season_year(date: str, season: str) -> int | None:
    """Season-year a scene belongs to, or None when outside the season.
    dry: Nov(Y-1)-Apr(Y) -> Y.  all: calendar year."""
    y, m = int(date[:4]), int(date[5:7])
    if season == "dry":
        if m not in DRY_MONTHS:
            return None
        return y + 1 if m >= 11 else y
    return y


def _season_window(year: int, season: str):
    if season == "dry":
        return dt.datetime(year - 1, 11, 1), dt.datetime(year, 5, 1)
    return dt.datetime(year, 1, 1), dt.datetime(year + 1, 1, 1)


def _bounds_wgs84(path):
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.open(path) as src:
            if src.crs is None:
                return None
            b = transform_bounds(src.crs, "EPSG:4326", *src.bounds,
                                 densify_pts=21)
        return [[b[1], b[0]], [b[3], b[2]]]
    except Exception:
        return None


def _pixel_area_m2(profile) -> float:
    """Pixel area from the raster itself (not from a user-typed pixel size)."""
    t, crs = profile["transform"], profile.get("crs")
    if crs is not None and crs.is_geographic:      # degrees -> m at centre lat
        lat = t.f + t.e * profile["height"] / 2
        return abs(t.a) * 111320 * math.cos(math.radians(lat)) * abs(t.e) * 110574
    return abs(t.a * t.e)


# --------------------------------------------------------------------------- #
# ROI
# --------------------------------------------------------------------------- #
def _clip_raster(src_path, dst_path, geom):
    """Clip a GeoTIFF to a WGS84 GeoJSON Polygon. Floats -> NaN outside."""
    import numpy as np
    import rasterio
    from rasterio.mask import mask
    from rasterio.warp import transform_geom
    with rasterio.open(src_path) as src:
        g = transform_geom("EPSG:4326", src.crs, geom) if src.crs else geom
        if np.issubdtype(src.dtypes[0], np.floating):
            arr, tfm = mask(src, [g], crop=True, filled=False)
            a = arr[0].filled(np.nan).astype("float32")
            nd = np.nan
        else:
            nd = src.nodata if src.nodata is not None else 255
            arr, tfm = mask(src, [g], crop=True, filled=True, nodata=nd)
            a = arr[0]
        profile = src.profile.copy()
        profile.update(dtype=a.dtype.name, nodata=nd, transform=tfm,
                       width=a.shape[1], height=a.shape[0])
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(a, 1)
    return dst_path


def _maybe_clip(src_path, dst_path, roi):
    if roi and roi.get("type") == "Polygon":
        return _clip_raster(src_path, dst_path, roi)
    shutil.copy2(src_path, dst_path)
    return dst_path


def _roi_inside(profile, roi):
    """Boolean array: pixel centre inside the ROI polygon (all True without ROI)."""
    import numpy as np
    shape = (profile["height"], profile["width"])
    if not (roi and roi.get("type") == "Polygon"):
        return np.ones(shape, bool)
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    g = transform_geom("EPSG:4326", profile["crs"], roi) if profile.get("crs") else roi
    return geometry_mask([g], out_shape=shape, transform=profile["transform"],
                         invert=True)


def _roi_bbox(roi):
    if not roi or roi.get("type") != "Polygon":
        return None
    ring = roi["coordinates"][0]
    lons, lats = [p[0] for p in ring], [p[1] for p in ring]
    return {"w": min(lons), "s": min(lats), "e": max(lons), "n": max(lats)}


def _read(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1), src.profile.copy()


def _write(path, arr, profile, nodata=NODATA):
    import rasterio
    p = profile.copy()
    p.update(dtype=arr.dtype.name, count=1, nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **p) as dst:
        dst.write(arr, 1)


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def _fig(w=8, h=4.4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h), dpi=110)
    fig.patch.set_facecolor("#f5f0e6")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    return plt, fig, ax


def _int_years(ax):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _save(plt, fig, out_png, kind="graph", bounds=None):
    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    d = {"name": Path(out_png).stem.replace("_", " "), "png": str(out_png),
         "kind": kind}
    if bounds:
        d["bounds"] = bounds
    return d


def _extent(b):
    return [b[0][1], b[1][1], b[0][0], b[1][0]] if b else None


def _render_map_png(tif_path, out_png, kind="classified", title=""):
    """Classified (0/1/2/255) or continuous GeoTIFF -> PNG + Leaflet bounds."""
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    arr, _ = _read(tif_path)
    b = _bounds_wgs84(tif_path)
    plt, fig, ax = _fig(9.5, 7)
    if kind == "continuous":
        v = arr[np.isfinite(arr)]
        lo, hi = np.nanpercentile(v, [2, 98]) if v.size else (0, 1)
        cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#efe9dc")
        im = ax.imshow(arr.astype(float), cmap=cmap, vmin=lo, vmax=hi,
                       extent=_extent(b), origin="upper")
        fig.colorbar(im, ax=ax, fraction=.035, label="Lifespan (years)")
    else:
        disp = np.where(arr == NODATA, 3, arr)
        cols = ["#d9c7a3", "#5F7B86", "#D9A441", "#efe9dc"]
        ax.imshow(disp, cmap=ListedColormap(cols), vmin=0, vmax=3,
                  extent=_extent(b), origin="upper", interpolation="nearest")
        ax.legend(handles=[Patch(color=c, label=l) for c, l in
                           zip(cols, ["Land", "River (always wet)",
                                      "Intertidal", "No data"])],
                  loc="lower right", frameon=True, fontsize=8)
    ax.set_xlabel("Longitude" if b else "x"); ax.set_ylabel("Latitude" if b else "y")
    ax.set_title(title or Path(tif_path).name, fontsize=10, color="#5C6664")
    return _save(plt, fig, out_png, "map", b)


# Interactive-map overlays: raster pixels only (no axes), reprojected to Web
# Mercator (EPSG:3857) so that Leaflet's linear stretch between the WGS84
# corner coordinates places every pixel correctly. Stretching a figure or a
# Transverse-Mercator grid instead misplaces pixels (grid convergence ~0.2°
# here = ~10 px at the edge of a scene).
CLASS_RGBA = {LAND: (0, 0, 0, 0), RIVER: (11, 60, 93, 170),
              INTERTIDAL: (217, 164, 65, 235), NODATA: (190, 190, 190, 110)}
CLASS_LEGEND = [{"color": "#0B3C5D", "label": "River (always wet)"},
                {"color": "#D9A441", "label": "Intertidal"},
                {"color": "#BEBEBE", "label": "No data"},
                {"color": "transparent", "label": "Land (no colour)"}]


def _overlay(tif, out_png, kind, group, label="", vrange=None):
    """GeoTIFF -> RGBA PNG in EPSG:3857 + WGS84 bounds for L.imageOverlay.
    kind: classes (0/1/2/255) | banks (1 = earlier, 2 = later) |
          freq (0-1) | lifespan (years)."""
    import numpy as np
    import rasterio
    from matplotlib import colormaps
    from PIL import Image
    from rasterio.warp import (Resampling, calculate_default_transform,
                               reproject, transform_bounds)
    with rasterio.open(tif) as src:
        src_arr, crs, tfm = src.read(1), src.crs, src.transform
        tr, w, h = calculate_default_transform(crs, "EPSG:3857", src.width,
                                               src.height, *src.bounds)
    cont = kind in ("freq", "lifespan", "elev", "sigma")
    dst = np.full((h, w), np.nan if cont else 0, "float32" if cont else "uint8")
    src_in = src_arr.astype("float32") if cont else src_arr.astype("uint8")
    nd = np.nan if cont else (0 if kind == "banks" else NODATA)
    if not cont and kind == "classes":
        dst[:] = NODATA
    reproject(src_in, dst, src_transform=tfm, src_crs=crs, dst_transform=tr,
              dst_crs="EPSG:3857", src_nodata=nd, dst_nodata=nd,
              resampling=Resampling.nearest)
    rgba = np.zeros((h, w, 4), "uint8")
    legend = []
    if kind == "classes":
        for v, c in CLASS_RGBA.items():
            rgba[dst == v] = c
        legend = CLASS_LEGEND
    elif kind == "banks":
        rgba[dst == 1] = (11, 60, 93, 255)
        rgba[dst == 2] = (200, 85, 61, 255)
        rgba[dst == 3] = (120, 72, 77, 255)
        legend = [{"color": "#0B3C5D", "label": f"Banks {label.split('→')[0].strip()}"},
                  {"color": "#C8553D", "label": f"Banks {label.split('→')[-1].strip()}"}]
    else:
        ok = np.isfinite(dst)
        if vrange is None:
            v = dst[ok]
            vrange = tuple(np.nanpercentile(v, [2, 98])) if v.size else (0, 1)
        lo, hi = float(vrange[0]), float(vrange[1])
        cmap = colormaps[{"freq": "Blues", "elev": "cividis", "sigma": "magma_r"}.get(kind, "viridis")]
        z = np.clip((dst - lo) / max(hi - lo, 1e-9), 0, 1)
        rgba[ok] = (np.asarray(cmap(z[ok])) * 255).astype("uint8")
        rgba[ok, 3] = 225
        stops = [cmap(x) for x in np.linspace(0, 1, 6)]
        legend = {"gradient": ["#%02x%02x%02x" % tuple(int(255 * c) for c in st[:3])
                               for st in stops],
                  "min": round(lo * (100 if kind == "freq" else 1), 1),
                  "max": round(hi * (100 if kind == "freq" else 1), 1),
                  "unit": {"freq": "% of images wet", "elev": "m (gauge datum)",
                           "sigma": "m (1σ)"}.get(kind, "years")}
    Image.fromarray(rgba, "RGBA").save(out_png, optimize=True)
    left, top = tr.c, tr.f
    right, bottom = left + tr.a * w, top + tr.e * h
    b = transform_bounds("EPSG:3857", "EPSG:4326", left, bottom, right, top)
    return {"name": group, "group": group, "label": str(label), "kind": "overlay",
            "png": str(out_png), "bounds": [[b[1], b[0]], [b[3], b[2]]],
            "legend": legend}


def _render_area_png(summary_csv, out_png, season):
    import pandas as pd
    df = pd.read_csv(summary_csv).sort_values("year")
    plt, fig, ax = _fig()
    for col, c, lab in (("km2_intertidal", "#D9A441", "Intertidal"),
                        ("km2_river", "#5F7B86", "River (always wet)")):
        ax.plot(df["year"], df[col], "o-", color=c, label=lab)
    ax.set_xlabel("Dry season ending in year" if season == "dry" else "Year")
    ax.set_ylabel("Area (km²)"); ax.grid(alpha=.3); ax.legend(frameon=False)
    ax.set_title("Intertidal and river area per season", fontsize=11)
    _int_years(ax)
    return _save(plt, fig, out_png)


def _render_lifespan_png(stats_csv, out_png):
    import pandas as pd
    df = pd.read_csv(stats_csv)
    plt, fig, ax = _fig()
    ax.errorbar(df["mid_year"], df["lifespan_yr"],
                xerr=df["gap_yr"] / 2,
                yerr=[df["lifespan_yr"] - df["lifespan_boot_lo"],
                      df["lifespan_boot_hi"] - df["lifespan_yr"]],
                fmt="o", color="#4F772D", capsize=3,
                label="Lifespan, 95% spatial block bootstrap")
    ax.set_yscale("log"); ax.grid(alpha=.3, which="both")
    ax.set_xlabel("Interval (horizontal bar = years compared)")
    ax.set_ylabel("Lifespan 1/(1 − P_II,annual) [years]")
    ax.set_title("Intertidal lifespan between classified seasons", fontsize=11)
    _int_years(ax)
    ax.legend(frameon=False)
    return _save(plt, fig, out_png)


def _render_migration_png(mig_csv, out_png, bank_label):
    import pandas as pd
    df = pd.read_csv(mig_csv)
    plt, fig, ax = _fig()
    mid = (df["year_from"] + df["year_to"]) / 2
    half = (df["year_to"] - df["year_from"]) / 2
    ax.errorbar(mid, df["mean_m_yr"], xerr=half, fmt="o", color="#C8553D",
                capsize=3, label="Mean (trimmed at 99th pct)")
    ax.plot(mid, df["median_m_yr"], "s", color="#5F7B86", label="Median")
    ax.set_xlabel("Interval (horizontal bar = years compared)")
    ax.set_ylabel("Bank migration rate (m/yr)"); ax.grid(alpha=.3)
    ax.set_title(f"Channel migration — {bank_label}", fontsize=11)
    _int_years(ax)
    ax.legend(frameon=False)
    return _save(plt, fig, out_png)


def _render_bank_overlay_png(cls_b, bank_a, bank_b, ref_tif, out_png, label):
    import numpy as np
    from matplotlib.patches import Patch
    rgb = lambda h: [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    canvas = np.ones(cls_b.shape + (3,))
    for val, col in ((LAND, "#efe9dc"), (RIVER, "#d7e2e6"),
                     (INTERTIDAL, "#f3e6c8"), (NODATA, "#ffffff")):
        canvas[cls_b == val] = rgb(col)
    canvas[bank_a.astype(bool)] = rgb("#0B3C5D")
    canvas[bank_b.astype(bool)] = rgb("#C8553D")
    b = _bounds_wgs84(ref_tif)
    plt, fig, ax = _fig(9.5, 7)
    ax.imshow(canvas, extent=_extent(b), origin="upper", interpolation="nearest")
    ax.legend(handles=[Patch(color="#0B3C5D", label=f"Banks {label[0]}"),
                       Patch(color="#C8553D", label=f"Banks {label[1]}")],
              loc="lower right", fontsize=8)
    ax.set_title(f"Bank movement {label[0]} → {label[1]}", fontsize=10)
    return _save(plt, fig, out_png, "map", b)


def _render_tide_range_png(img_df, yr_df, station, out_png):
    """Gauge range per season (grey bar) vs. water level at each image (dots)."""
    plt, fig, ax = _fig(8.5, 4.6)
    yr = yr_df[yr_df["station"] == station]
    ax.bar(yr["year"], yr["gauge_max_m"] - yr["gauge_min_m"], bottom=yr["gauge_min_m"],
           width=0.8, color="#E3E6E8", edgecolor="#B9C0C4",
           label="Gauge range in the season (min–max)")
    im = img_df[(img_df["station"] == station) & img_df["wl_m"].notna()].copy()
    rank = im.groupby("year").cumcount()
    size = im.groupby("year")["year"].transform("size")
    im["year"] = im["year"] + (rank - (size - 1) / 2) * (0.6 / max(int(size.max()), 1))
    unc = im["wl_early_m"].notna()
    if unc.any():
        ax.vlines(im.loc[unc, "year"], im.loc[unc, ["wl_early_m", "wl_late_m"]].min(1),
                  im.loc[unc, ["wl_early_m", "wl_late_m"]].max(1),
                  color="#0B3C5D", lw=1, alpha=.5,
                  label="± timing uncertainty")
    ax.plot(im["year"], im["wl_m"], "o", ms=5, color="#0B3C5D",
            label="Water level at image time")
    ax.set_xlabel("Season (year)"); ax.set_ylabel("Water level (m, gauge datum)")
    ax.set_title(f"Tides seen by the images — {station}", fontsize=11)
    _int_years(ax)
    ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="best")
    return _save(plt, fig, out_png)


def _render_tide_spread_png(yr_df, out_png, min_spread):
    plt, fig, ax = _fig()
    for st, g in yr_df.groupby("station"):
        g = g.sort_values("year")
        ax.plot(g["year"], 100 * g["spread"], "o-", ms=4, label=st)
    ax.axhline(100 * min_spread, ls="--", color="#C8553D", lw=1)
    ax.text(ax.get_xlim()[0], 100 * min_spread + 2, f"{100*min_spread:.0f}% adequacy",
            color="#C8553D", fontsize=8)
    ax.set_ylim(0, 100); ax.set_xlabel("Season (year)")
    ax.set_ylabel("Tidal spread covered by images (%)"); ax.grid(alpha=.3)
    ax.set_title("Share of the gauge tide range seen by the images", fontsize=11)
    _int_years(ax)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    return _save(plt, fig, out_png)


# --------------------------------------------------------------------------- #
# chain step 1 — water masks (Otsu)
# --------------------------------------------------------------------------- #
def _gmm_ashman_d(values, thr, iters=200, n_max=200_000):
    """Bimodality of a scene's index histogram: Ashman's D between the two
    components of a 2-component Gaussian mixture fitted by EM (initialised at
    the Otsu split). D from the two Otsu classes themselves is NOT used: it is
    circular (a single normal split at its mean already gives D = 2.65)."""
    import numpy as np
    x = values[np.isfinite(values)]
    if x.size > n_max:                                   # fixed seed: reproducible
        x = np.random.default_rng(0).choice(x, n_max, replace=False)
    lo, hi = x[x <= thr], x[x > thr]
    if lo.size < 10 or hi.size < 10:
        return float("nan")
    w = np.array([lo.size, hi.size], float) / x.size
    mu = np.array([lo.mean(), hi.mean()])
    var = np.array([lo.var(), hi.var()]) + 1e-9
    for _ in range(iters):
        pdf = w / np.sqrt(2 * np.pi * var) * np.exp(-(x[:, None] - mu) ** 2 / (2 * var))
        r = pdf / np.maximum(pdf.sum(1, keepdims=True), 1e-300)
        n = r.sum(0)
        mu_new = (r * x[:, None]).sum(0) / n
        var = (r * (x[:, None] - mu_new) ** 2).sum(0) / n + 1e-9
        w, done, mu = n / x.size, np.allclose(mu, mu_new, atol=1e-6), mu_new
        if done:
            break
    return float(np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(var[0] + var[1]))


def _scenes_file(ws):
    return ws / "01_water_mask" / "scenes.json"


def _water_mask_step(spec, ws, log, api):
    """Per scene: clip -> common grid -> validity check -> Otsu -> Ashman D.
    Returns the accepted scenes (cached for the rest of the job)."""
    cache = _scenes_file(ws)
    if cache.exists():
        return json.loads(cache.read_text())["accepted"]
    import numpy as np
    import geodata
    from rasterio.warp import reproject, Resampling

    index, season = _p(spec, "index"), _p(spec, "season")
    roi = spec.get("roi")
    y0, y1 = (spec.get("years") or [None, None])[:2]
    # a dry season ending in y0 starts in Nov of y0-1
    fetch_years = [int(y0) - 1 if (y0 and season == "dry") else y0, y1]
    files = geodata.fetch(index, log, years=fetch_years)
    min_valid, min_d = float(_p(spec, "minValidFrac")), float(_p(spec, "minAshmanD"))
    fixed = str(_p(spec, "threshold"))

    ref, inside, rows, accepted = None, None, [], []
    for f in sorted(files, key=lambda p: _date_of(p.name)):
        date = _date_of(f.name)
        sy = _season_year(date, season)
        row = dict(date=date, file=f.name, sensor=_sensor_of(f.name),
                   season_year=sy, accepted=False, reason="", threshold="",
                   ashman_D="", valid_pct="", water_pct="")
        if sy is None or (y0 and sy < int(y0)) or (y1 and sy > int(y1)):
            row["reason"] = "outside season/years"; rows.append(row); continue
        clipped = _maybe_clip(f, ws / "01_index" / f.name, roi)
        a, prof = _read(clipped)
        a = a.astype("float32")
        if prof.get("nodata") is not None and not np.isnan(prof["nodata"]):
            a[a == prof["nodata"]] = np.nan
        if ref is None:                                  # common grid = first scene
            ref = prof; inside = _roi_inside(ref, roi)
        elif (prof["transform"], prof["width"], prof["height"]) != \
                (ref["transform"], ref["width"], ref["height"]):
            dst = np.full((ref["height"], ref["width"]), np.nan, "float32")
            reproject(a, dst, src_transform=prof["transform"], src_crs=prof["crs"],
                      dst_transform=ref["transform"], dst_crs=ref["crs"],
                      src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling.nearest)
            a = dst
        valid = np.isfinite(a) & inside
        vfrac = valid.sum() / max(inside.sum(), 1)
        row["valid_pct"] = round(100 * vfrac, 1)
        if vfrac < min_valid:
            row["reason"] = f"valid pixels {100*vfrac:.0f}% < {100*min_valid:.0f}%"
            rows.append(row); log(f"  {date}: skipped — {row['reason']}"); continue
        thr = float(fixed) if fixed not in ("otsu", "auto", "None") \
            else float(api.threshold_otsu(a[valid], nbins=256))
        water = valid & (a > thr)
        d = _gmm_ashman_d(a[valid], thr)
        row.update(threshold=round(thr, 4), ashman_D=round(float(d), 3),
                   water_pct=round(100 * water.sum() / valid.sum(), 2))
        if not np.isfinite(d) or d < min_d:
            row["reason"] = f"histogram not bimodal (Ashman D={d:.2f} < {min_d:g})"
            rows.append(row); log(f"  {date}: skipped — {row['reason']}"); continue
        mask = np.full(a.shape, NODATA, "uint8")
        mask[valid] = 0
        mask[water] = 1
        _write(ws / "01_water_mask" / f"water_mask_{date}.tif", mask, ref)
        row.update(accepted=True, reason="ok")
        rows.append(row); accepted.append(row)
        log(f"  {date} (season {sy}): thr={thr:.3f}  D={d:.2f}  "
            f"valid={100*vfrac:.0f}%  water={row['water_pct']}%")

    with open(ws / "01_water_mask" / "scene_qc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["date"])
        w.writeheader(); w.writerows(rows)
    if not accepted:
        raise RuntimeError("no scene passed the quality checks for these years "
                           "and season — see scene_qc.csv")
    cache.write_text(json.dumps({"accepted": accepted}))
    log(f"water masks: {len(accepted)} of {len(rows)} scenes accepted")
    return accepted


# --------------------------------------------------------------------------- #
# chain step 2 — river masks (connected components)
# --------------------------------------------------------------------------- #
def _river_mask_step(spec, ws, log, api, scenes):
    import numpy as np
    out = ws / "03_river_mask"
    todo = [s for s in scenes if not (out / f"river_mask_{s['date']}.tif").exists()]
    if not todo:
        return out
    stage, raw = ws / "02_staged", ws / "03_river_raw"
    for s in todo:
        shutil.copy2(ws / "01_water_mask" / f"water_mask_{s['date']}.tif",
                     stage / f"water_mask_{s['date']}.tif")
    api.RiverFromGeotiff(input_dir=str(stage), output_dir=str(raw),
                         min_area_px=int(_p(spec, "minComponentPx")),
                         elongation=float(_p(spec, "elongation")),
                         skip_existing=False).run()
    import tifffile
    for s in todo:
        wm, prof = _read(ws / "01_water_mask" / f"water_mask_{s['date']}.tif")
        rp = raw / f"river_{s['date']}.tif"
        if not rp.exists():
            log(f"  {s['date']}: no river mask produced — scene dropped"); continue
        r = np.squeeze(tifffile.imread(rp))[:wm.shape[0], :wm.shape[1]]
        # RiverFromGeotiff writes no-data as 0 ("not river"); restore it so
        # clouds and pixels outside the ROI are not counted as dry land.
        river = np.where(wm == NODATA, NODATA, ((r == 1) & (wm == 1)).astype("uint8"))
        _write(out / f"river_mask_{s['date']}.tif", river.astype("uint8"), prof)
    return out


# --------------------------------------------------------------------------- #
# chain step 3 — yearly intertidal classification
# --------------------------------------------------------------------------- #
def _classify_step(spec, ws, log, scenes):
    import numpy as np
    out = ws / "04_intertidal"
    summary = out / "intertidal_summary.csv"
    if summary.exists():
        return out
    season = _p(spec, "season")
    lo, hi = float(_p(spec, "freqLow")), float(_p(spec, "freqHigh"))
    min_n = int(_p(spec, "minScenes"))
    by_year = {}
    for s in scenes:
        p = ws / "03_river_mask" / f"river_mask_{s['date']}.tif"
        if p.exists():
            by_year.setdefault(int(s["season_year"]), []).append(p)
    rows = []
    for y in sorted(by_year):
        files = by_year[y]
        if len(files) < min_n:
            log(f"  season {y}: {len(files)} scene(s) < minScenes={min_n} — skipped")
            continue
        n_valid = n_wet = prof = None
        for f in files:
            r, prof = _read(f)
            if n_valid is None:
                n_valid = np.zeros(r.shape, "uint16"); n_wet = np.zeros(r.shape, "uint16")
            n_valid += (r != NODATA); n_wet += (r == 1)
        freq = np.where(n_valid > 0, n_wet / np.maximum(n_valid, 1), np.nan)
        ok = n_valid >= min_n
        cls = np.full(freq.shape, NODATA, "uint8")
        cls[ok & (freq <= lo)] = LAND
        cls[ok & (freq >= hi)] = RIVER
        cls[ok & (freq > lo) & (freq < hi)] = INTERTIDAL
        n_iso = 0
        if str(_p(spec, "connectedOnly")).lower() not in ("false", "0"):
            # Tidal flats fill from a channel: keep intertidal pixels only in
            # wet patches (river ∪ intertidal, 8-connected) that contain at
            # least minComponentPx permanent-river pixels. Isolated patches are
            # seasonal inland water (ponds, paddies) flickering through the
            # per-image shape filter -> counted as land.
            from scipy import ndimage
            lab, n = ndimage.label(np.isin(cls, (RIVER, INTERTIDAL)), np.ones((3, 3)))
            n_riv = ndimage.sum(cls == RIVER, lab, np.arange(1, n + 1))
            keep = np.r_[False, n_riv >= int(_p(spec, "minComponentPx"))]
            iso = (cls == INTERTIDAL) & ~keep[lab]
            n_iso = int(iso.sum()); cls[iso] = LAND
        _write(out / f"intertidal_{y}.tif", cls, prof)
        fr = np.where(ok, freq, np.nan).astype("float32")
        _write(out / f"freq_{y}.tif", fr, prof, nodata=float("nan"))
        _write(out / f"nvalid_{y}.tif", n_valid.astype("uint16"), prof, nodata=0)
        km2 = _pixel_area_m2(prof) / 1e6
        cnt = {k: int((cls == v).sum()) for k, v in
               (("land", LAND), ("river", RIVER), ("intertidal", INTERTIDAL),
                ("nodata", NODATA))}
        n_ok = max(cnt["land"] + cnt["river"] + cnt["intertidal"], 1)
        months = sorted({Path(f).stem[-5:-3] for f in files})
        rows.append(dict(year=y, season=season, n_scenes=len(files),
                         months=" ".join(months),
                         **{f"px_{k}": v for k, v in cnt.items()},
                         **{f"km2_{k}": round(v * km2, 3) for k, v in cnt.items()},
                         pct_intertidal_of_valid=round(100 * cnt["intertidal"] / n_ok, 2),
                         km2_isolated_removed=round(n_iso * km2, 3)))
        log(f"  season {y}: {len(files)} scenes  intertidal "
            f"{rows[-1]['km2_intertidal']} km²  river {rows[-1]['km2_river']} km²")
    if not rows:
        raise RuntimeError(f"no season-year has ≥ {min_n} accepted scenes")
    with open(summary, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return out


def _chain(spec, ws, log, api):
    """Water mask -> river mask -> yearly classes. Returns (dir, years, scenes)."""
    log("step 1/3 water masks (Otsu)")
    scenes = _water_mask_step(spec, ws, log, api)
    log("step 2/3 river masks (connected components)")
    _river_mask_step(spec, ws, log, api, scenes)
    log("step 3/3 yearly land / river / intertidal")
    det = _classify_step(spec, ws, log, scenes)
    years = sorted(int(p.stem.split("_")[-1]) for p in det.glob("intertidal_*.tif"))
    return det, years, scenes


def _mock(out, items):
    layers = []
    for fname, title, kind in items:
        _placeholder_png(out / fname, title)
        layers.append({"name": f"{title} (mock)", "png": str(out / fname), "kind": kind})
    return {"status": "ok (mock)", "files": _collect(out), "layers": layers}


# --------------------------------------------------------------------------- #
# a) intertidal extent
# --------------------------------------------------------------------------- #
def run_intertidal(spec, ws, log, mock):
    out = ws / "out" / "intertidal"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("intertidal_map.png", "Intertidal extent (map)", "map"),
                           ("intertidal_area.png", "Intertidal area (km²)", "graph")])
    api = _api(); log(f"toolkit: {api.source}")
    det, years, _ = _chain(spec, ws, log, api)
    season = _p(spec, "season")
    ov, figs = out / "overlay", out / "figures"
    ov.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    layers = [_overlay(det / f"intertidal_{y}.tif", ov / f"classes_{y}.png", "classes",
                       "Land / river / intertidal", y) for y in years]
    layers += [_overlay(det / f"freq_{y}.tif", ov / f"freq_{y}.png", "freq",
                        "Water frequency", y, vrange=(0, 1)) for y in years]
    for y in years:                                  # report figures (download)
        _render_map_png(det / f"intertidal_{y}.tif", figs / f"intertidal_{y}.png",
                        title=f"Land / river / intertidal — season {y}")
    layers.append(_render_area_png(det / "intertidal_summary.csv",
                                   out / "intertidal_area.png", season))
    shutil.copy2(ws / "01_water_mask" / "scene_qc.csv", out / "scene_qc.csv")
    return {"status": f"ok — {len(years)} season(s): {', '.join(map(str, years))}",
            "files": _collect(figs) + _collect(out, (".csv",)) + _collect(det, (".tif", ".csv")),
            "layers": layers}


# --------------------------------------------------------------------------- #
# b) intertidal lifespan
# --------------------------------------------------------------------------- #
def run_lifespan(spec, ws, log, mock):
    out = ws / "out" / "lifespan"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("lifespan_map.png", "Lifespan (map)", "map"),
                           ("lifespan_series.png", "Lifespan series", "graph")])
    api = _api(); log(f"toolkit: {api.source}")
    det, years, _ = _chain(spec, ws, log, api)
    if len(years) < 2:
        return {"status": f"needs ≥ 2 classified seasons — found {len(years)}. "
                          "Widen the year range.", "files": [], "layers": []}
    ls = ws / "05_lifespan"
    api.lifespan_run(det, ls, years=years,
                     cfg=api.lifespan_Config(glob_pattern="intertidal_{year}.tif"))
    stats = ls / "interval_lifespan_stats.csv"
    if not stats.exists():
        raise RuntimeError("lifespan_v2 produced no statistics (no intertidal pixels?)")
    ov = out / "overlay"; ov.mkdir(exist_ok=True)
    layers = []
    if (ls / "lifespan_win_period_mean.tif").exists():
        layers.append(_overlay(ls / "lifespan_win_period_mean.tif", ov / "lifespan_mean.png",
                               "lifespan", "Intertidal lifespan, period mean",
                               f"{years[0]}–{years[-1]}"))
    for a, b in zip(years, years[1:]):
        t = ls / f"lifespan_win_{a}-{b}.tif"
        if t.exists():
            layers.append(_overlay(t, ov / f"lifespan_{a}-{b}.png", "lifespan",
                                   "Intertidal lifespan by interval", f"{a}–{b}"))
    layers.append(_render_lifespan_png(stats, out / "lifespan_series.png"))
    gaps = [f"{a}–{b}" for a, b in zip(years, years[1:]) if b - a > 1]
    note = (f" Intervals longer than 1 yr ({', '.join(gaps)}) are annualised as "
            "P^(1/Δt); returns to intertidal between unobserved years make these "
            "lifespans upper estimates.") if gaps else ""
    return {"status": f"ok — {len(years) - 1} interval(s) {years[0]}–{years[-1]}.{note}",
            "files": _collect(out, (".png", ".csv")) + _collect(ls, (".tif", ".csv")),
            "layers": layers}


# --------------------------------------------------------------------------- #
# c) channel banks + migration
# --------------------------------------------------------------------------- #
def _banks(cls, kind):
    """Bank pixels: inside-class pixels with a VALID outside 4-neighbour.
    channel: river (always wet) vs land/intertidal -> low-water channel edge.
    shore:   river+intertidal vs land            -> high-water (land) edge.
    Neighbours that are no-data never create a bank (no false cloud edges)."""
    import numpy as np
    inside = (cls == RIVER) if kind == "channel" else np.isin(cls, (RIVER, INTERTIDAL))
    outside = np.isin(cls, (LAND, INTERTIDAL)) if kind == "channel" else (cls == LAND)
    p = np.pad(outside, 1, constant_values=False)
    nb = p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    return inside & nb


def run_migration(spec, ws, log, mock):
    out = ws / "out" / "migration"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("bank_movement.png", "Bank movement (map)", "map"),
                           ("migration_series.png", "Migration rate", "graph")])
    import numpy as np
    api = _api(); log(f"toolkit: {api.source}")
    det, years, _ = _chain(spec, ws, log, api)
    if len(years) < 2:
        return {"status": f"needs ≥ 2 classified seasons — found {len(years)}.",
                "files": [], "layers": []}
    kind = _p(spec, "bankType")
    label = ("channel edge (river vs. land/intertidal)" if kind == "channel"
             else "shore edge (land vs. river/intertidal)")
    ch = ws / "06_channel"
    cls_by, bank_by, prof = {}, {}, None
    for y in years:
        cls_by[y], prof = _read(det / f"intertidal_{y}.tif")
        bank_by[y] = _banks(cls_by[y], kind)
    px_m = math.sqrt(_pixel_area_m2(prof))
    rows = []
    for a, b in zip(years, years[1:]):
        both = (cls_by[a] != NODATA) & (cls_by[b] != NODATA)   # compare like with like
        m = api.compute_migration(bank_by[a] & both, bank_by[b] & both,
                                  pixel_size_m=px_m, dt_years=float(b - a))
        rows.append(dict(year_from=a, year_to=b, dt_yr=b - a, bank_type=kind,
                         mean_m_yr=m["mean_m_yr"], median_m_yr=m["median_m_yr"],
                         p95_m_yr=m["p95_m_yr"], n_bank_px_from=m["n_bank_pixels_a"],
                         n_bank_px_to=m["n_bank_pixels_b"]))
        log(f"  {a}→{b}: mean {m['mean_m_yr']:.1f} m/yr  median {m['median_m_yr']:.1f} m/yr")
    mig_csv = ch / "channel_migration.csv"
    with open(mig_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    import numpy as np
    a, b = years[0], years[-1]
    both = (cls_by[a] != NODATA) & (cls_by[b] != NODATA)
    ov = out / "overlay"; ov.mkdir(exist_ok=True)
    code = (bank_by[a] & both).astype("uint8") + 2 * (bank_by[b] & both).astype("uint8")
    _write(ch / f"banks_{a}_vs_{b}.tif", code, prof, nodata=0)
    layers = [_overlay(ch / f"banks_{a}_vs_{b}.tif", ov / f"banks_{a}_{b}.png", "banks",
                       "Channel banks, first vs last", f"{a} → {b}")]
    for y in years:
        _write(ch / f"bankline_{y}.tif", bank_by[y].astype("uint8"), prof, nodata=0)
        layers.append(_overlay(ch / f"bankline_{y}.tif", ov / f"banks_{y}.png", "banks",
                               "Channel banks by season", f"{y} → {y}"))
    _render_bank_overlay_png(cls_by[b], bank_by[a] & both, bank_by[b] & both,
                             det / f"intertidal_{b}.tif",
                             out / f"bank_movement_{a}-{b}.png", (a, b))
    layers.append(_render_migration_png(mig_csv, out / "migration_series.png", label))
    return {"status": f"ok — {label}, {len(rows)} interval(s) {a}–{b}. Rates are "
                      "nearest-bank distances (EDT) per year: a lower bound of "
                      "true bank displacement.",
            "files": _collect(out, (".png", ".csv")) + _collect(ch, (".tif", ".csv")),
            "layers": [ly for ly in layers if ly]}


# --------------------------------------------------------------------------- #
# d) tide-range coverage: images vs. field tide gauges
# --------------------------------------------------------------------------- #
def _scene_times(spec, log):
    """{date: UTC datetime} from a scene-times CSV (e.g. exported from GEE:
    date or Landsat scene ID + SCENE_CENTER_TIME, or system:time_start in ms)."""
    import geodata
    cands = [spec.get("sceneTimesCsv"), os.getenv("SCENE_TIMES_CSV"),
             str(geodata.CACHE / "scene_times.csv")]
    path = next((Path(c) for c in cands if c and Path(c).exists()), None)
    times = {}
    if path is None:
        return times, None
    for line in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        ms = re.search(r"(?<!\d)(\d{12,13})(?!\d)", line)            # epoch ms
        if ms:
            t = dt.datetime(1970, 1, 1) + dt.timedelta(milliseconds=int(ms.group(1)))
            times[t.strftime("%Y-%m-%d")] = t
            continue
        d = _date_of(line.replace(":", " ").replace("/", "-"))
        hm = re.search(r"(?<![\d.])(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?", line)
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) and hm:
            t = dt.datetime.strptime(d, "%Y-%m-%d") + dt.timedelta(
                hours=int(hm.group(1)), minutes=int(hm.group(2)),
                seconds=float(hm.group(3) or 0))
            times[d] = t
    log(f"tide: {len(times)} scene times (UTC) from {path.name}")
    return times, path.name


def _interp(series, t, max_gap):
    """Gauge level at time t from a local cubic spline through up to 3 readings
    on each side (linear if fewer than 4). Readings must be contiguous (no gap
    > max_gap); returns NaN otherwise — no extrapolation. Cubic, because the
    1990s logs are 2-hourly: a straight line over 2 h of a semi-diurnal tide
    errs by up to ~13 % of the amplitude."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    idx = series.index
    i = idx.searchsorted(t)
    if i < len(idx) and idx[i] == t:
        return float(series.iloc[i])
    if i == 0 or i == len(idx) or (t - idx[i - 1]) > max_gap or (idx[i] - t) > max_gap:
        return float("nan")
    left, right = [i - 1], [i]
    while len(left) < 3 and left[-1] > 0 and idx[left[-1]] - idx[left[-1] - 1] <= max_gap:
        left.append(left[-1] - 1)
    while len(right) < 3 and right[-1] < len(idx) - 1 and \
            idx[right[-1] + 1] - idx[right[-1]] <= max_gap:
        right.append(right[-1] + 1)
    pts = sorted(left + right)
    x = np.array([(idx[k] - t).total_seconds() / 3600 for k in pts])
    y = series.iloc[pts].to_numpy(float)
    if len(pts) >= 4:
        return float(CubicSpline(x, y)(0.0))
    return float(np.interp(0.0, x, y))


def _coverage(times, t0, t1, max_gap):
    """Share of [t0, t1) spanned by gauge readings no more than max_gap apart
    (sampling-rate independent, unlike a count of expected readings)."""
    if len(times) < 2:
        return 0.0
    d = times[1:] - times[:-1]
    return float(d[d <= max_gap].sum() / (t1 - t0))


# --------------------------------------------------------------------------- #
# shared: water level at the image times; along-channel water-surface profile
# --------------------------------------------------------------------------- #
PROFILE_METHODS = ("linear", "nearest", "cubic", "kriging")


def _image_levels(spec, ws, log, scenes):
    """Water level of every gauge near the ROI at every image time (local cubic
    interpolation of the gauge record, no gap > maxGaugeGapMin bridged).
    Columns: date, year, sensor, station, time_utc, time_source, wl_m and, when
    the time is assumed, wl_early_m / wl_late_m at -/+ timeUncertMin."""
    import numpy as np
    import pandas as pd
    import hydro
    off = dt.timedelta(hours=float(_p(spec, "gaugeUtcOffsetH")))
    max_gap = dt.timedelta(minutes=float(_p(spec, "maxGaugeGapMin")))
    unc = dt.timedelta(minutes=float(_p(spec, "timeUncertMin")))
    hh, mm = map(int, str(_p(spec, "overpassUTC")).split(":"))
    known, _ = _scene_times(spec, log)
    box = _roi_bbox(spec.get("roi"))
    if box is None:                                     # whole data region
        b = _bounds_wgs84(ws / "01_water_mask" / f"water_mask_{scenes[0]['date']}.tif")
        box = {"w": b[0][1], "s": b[0][0], "e": b[1][1], "n": b[1][0]}
    wl, coords = hydro.series_near(box, log=log)
    rows = []
    for s in scenes:
        d = s["date"]
        if d in known:
            t_utc, how, du = known[d], "scene-times file", dt.timedelta(0)
        else:
            t_utc = dt.datetime.strptime(d, "%Y-%m-%d").replace(hour=hh, minute=mm)
            how, du = f"nominal {hh:02d}:{mm:02d} UTC", unc
        t_loc = pd.Timestamp(t_utc + off)
        for st, ser in wl.items():
            r = dict(date=d, year=int(s["season_year"]), sensor=s.get("sensor", ""),
                     station=st, time_utc=t_utc.strftime("%Y-%m-%d %H:%M"),
                     time_source=how, wl_m=_interp(ser, t_loc, max_gap),
                     wl_early_m=np.nan, wl_late_m=np.nan)
            if du:
                r["wl_early_m"] = _interp(ser, t_loc - du, max_gap)
                r["wl_late_m"] = _interp(ser, t_loc + du, max_gap)
            rows.append(r)
    return pd.DataFrame(rows), wl, coords, box


def _station_axis(coords, crs):
    """Along-channel distance s (m) of each gauge = projection on the first
    principal axis of the gauge positions (as gbm_delta ChannelAxis); s = 0 at
    the most seaward gauge, increasing upstream (north). Returns ({station: s},
    proj) where proj(xy) maps raster-CRS coordinates to s."""
    import numpy as np
    from rasterio.warp import transform as warp_xy
    x, y = warp_xy("EPSG:4326", crs, coords["lon"].tolist(), coords["lat"].tolist())
    xy = np.c_[x, y]
    c = xy.mean(axis=0)
    v = np.linalg.svd(xy - c, full_matrices=False)[2][0]
    if v[1] < 0:
        v = -v
    raw = (xy - c) @ v
    o = float(raw.min())
    return (dict(zip(coords["station_id"], raw - o)),
            lambda P: (np.asarray(P, float) - c) @ v - o)


def _vgm(h, c0, c1, a):
    """Exponential semivariogram: nugget c0, partial sill c1, practical range a."""
    import numpy as np
    return c0 + c1 * (1.0 - np.exp(-3.0 * h / a))


def _fit_vgm(samples):
    """Fit _vgm to semivariances pooled over all image times (pairs of gauges)."""
    import numpy as np
    from scipy.optimize import curve_fit
    h = np.concatenate([np.abs(s[:, None] - s[None, :])[np.triu_indices(len(s), 1)]
                        for s, _ in samples])
    g = np.concatenate([(0.5 * (z[:, None] - z[None, :]) ** 2)[np.triu_indices(len(z), 1)]
                        for _, z in samples])
    edges = np.unique(np.quantile(h, np.linspace(0, 1, 9)))
    k = np.clip(np.digitize(h, edges[1:-1]), 0, max(len(edges) - 2, 0))
    hb = np.array([h[k == i].mean() for i in np.unique(k)])
    gb = np.array([g[k == i].mean() for i in np.unique(k)])
    p0 = [0.0, max(gb.max(), 1e-6), max(h.max(), 1.0)]
    try:
        p, _ = curve_fit(_vgm, hb, gb, p0=p0, maxfev=20000,
                         bounds=([0, 1e-9, 1.0], [np.inf, np.inf, 20 * p0[2]]))
        return tuple(float(x) for x in p)
    except Exception:
        return tuple(p0)


def _interp1d(s_obs, z_obs, s_new, method, vgm=None):
    """1-D interpolation along the channel. Beyond the outermost gauges the end
    value is held (linear, nearest, cubic); ordinary kriging is used as is."""
    import numpy as np
    s_obs, z_obs = np.asarray(s_obs, float), np.asarray(z_obs, float)
    s_new = np.atleast_1d(np.asarray(s_new, float))
    o = np.argsort(s_obs)                  # gauges < 1 km apart along the axis are
    so, zo = s_obs[o], z_obs[o]            # averaged (keeps the spline well posed)
    k = np.concatenate([[0], np.cumsum(np.diff(so) >= 1000.0)])
    su = np.bincount(k, so) / np.bincount(k)
    zu = np.bincount(k, zo) / np.bincount(k)
    if len(su) == 1:
        return np.full(s_new.shape, zu[0])
    if method == "nearest":
        return zu[np.abs(s_new[:, None] - su[None, :]).argmin(axis=1)]
    if method == "kriging":
        n = len(su)
        A = np.ones((n + 1, n + 1))
        A[:n, :n] = _vgm(np.abs(su[:, None] - su[None, :]), *vgm)
        np.fill_diagonal(A[:n, :n], 0.0)
        A[n, n] = 0.0
        d = np.abs(su[:, None] - s_new[None, :])
        b = np.vstack([np.where(d < 1e-6, 0.0, _vgm(d, *vgm)), np.ones((1, len(s_new)))])
        return np.linalg.lstsq(A, b, rcond=None)[0][:n].T @ zu
    sc = np.clip(s_new, su[0], su[-1])
    if method == "cubic" and len(su) >= 3:
        from scipy.interpolate import CubicSpline
        return CubicSpline(su, zu, bc_type="natural")(sc)
    return np.interp(sc, su, zu)


def _loocv(samples, method, vgm):
    """Leave-one-out errors (predicted - observed) at gauges lying between the
    remaining gauges (interior only: no extrapolation is scored)."""
    import numpy as np
    out = []
    for _, names, s, z in samples:
        for j in range(len(s)):
            m = np.arange(len(s)) != j
            if m.sum() < 2 or not (s[m].min() <= s[j] <= s[m].max()):
                continue
            out.append((names[j], float(_interp1d(s[m], z[m], [s[j]], method, vgm)[0] - z[j])))
    return out


def _profile_model(spec, ws, log, api):
    """Image times, gauge levels, channel axis, variogram and LOOCV accuracy of
    all four interpolation methods (shared by profile and elevation)."""
    import numpy as np
    import pandas as pd
    import rasterio
    scenes = _water_mask_step(spec, ws, log, api)
    img, wl, coords, _ = _image_levels(spec, ws, log, scenes)
    with rasterio.open(ws / "01_water_mask" / f"water_mask_{scenes[0]['date']}.tif") as r:
        crs = r.crs
    has = set(img.dropna(subset=["wl_m"])["station"])          # gauges with data
    coords = coords[coords["station_id"].isin(has)]
    st_s, proj = _station_axis(coords, crs) if len(coords) else ({}, None)
    samples = []
    for d, g in img.dropna(subset=["wl_m"]).groupby("date"):
        g = g[g["station"].isin(list(st_s))]
        if len(g) >= 2:
            samples.append((d, g["station"].to_numpy(),
                            np.array([st_s[n] for n in g["station"]]),
                            g["wl_m"].to_numpy(float)))
    vgm = _fit_vgm([(s, z) for _, _, s, z in samples]) if samples else None
    rows, by_st = [], []
    for m in PROFILE_METHODS:
        e = _loocv(samples, m, vgm)
        err = np.array([x for _, x in e])
        rows.append(dict(method=m, n=len(err),
                         rmse_m=float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan,
                         mae_m=float(np.mean(np.abs(err))) if len(err) else np.nan,
                         bias_m=float(np.mean(err)) if len(err) else np.nan))
        for st in sorted({n for n, _ in e}):
            x = np.array([v for n, v in e if n == st])
            by_st.append(dict(method=m, station=st, n=len(x),
                              rmse_m=float(np.sqrt(np.mean(x ** 2)))))
    method = str(_p(spec, "profileMethod")).lower()
    if method not in PROFILE_METHODS:
        method = "linear"
    return dict(scenes=scenes, img=img, st_s=st_s, proj=proj, samples=samples,
                vgm=vgm, method=method, crs=crs,
                rmse=pd.DataFrame(rows), rmse_station=pd.DataFrame(by_st))


def run_tide(spec, ws, log, mock):
    out = ws / "out" / "tide"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("tide_range.png", "Tides seen by the images", "graph"),
                           ("tide_spread.png", "Tidal spread per season", "graph")])
    import numpy as np
    import pandas as pd
    import hydro
    api = _api(); log(f"toolkit: {api.source}")
    scenes = _water_mask_step(spec, ws, log, api)       # same scenes as the maps
    season = _p(spec, "season")
    off = dt.timedelta(hours=float(_p(spec, "gaugeUtcOffsetH")))
    max_gap = dt.timedelta(minutes=float(_p(spec, "maxGaugeGapMin")))
    unc = dt.timedelta(minutes=float(_p(spec, "timeUncertMin")))
    hh, mm = map(int, str(_p(spec, "overpassUTC")).split(":"))
    known, src_name = _scene_times(spec, log)

    img, wl, coords, box = _image_levels(spec, ws, log, scenes)

    def metrics(h_img, g):
        gmin, gmax = float(g.min()), float(g.max())
        rng = gmax - gmin
        if not len(h_img) or rng <= 0:
            return dict(spread=np.nan, low_offset=np.nan, high_offset=np.nan)
        smin, smax = float(np.min(h_img)), float(np.max(h_img))
        return dict(spread=(smax - smin) / rng, low_offset=(smin - gmin) / rng,
                    high_offset=(gmax - smax) / rng)

    yr_rows, min_spread = [], float(_p(spec, "minSpread"))
    for st, ser in wl.items():
        for y in sorted(img["year"].unique()):
            t0, t1 = _season_window(int(y), season)
            g = ser[(ser.index >= t0) & (ser.index < t1)].dropna()
            sub = img[(img.station == st) & (img.year == y)]
            h = sub["wl_m"].dropna()
            complete = _coverage(g.index, pd.Timestamp(t0), pd.Timestamp(t1), max_gap)
            row = dict(station=st, year=int(y), n_images=len(sub), n_matched=len(h),
                       gauge_completeness=round(complete, 3),
                       gauge_min_m=g.min() if len(g) else np.nan,
                       gauge_max_m=g.max() if len(g) else np.nan,
                       img_min_m=h.min() if len(h) else np.nan,
                       img_max_m=h.max() if len(h) else np.nan)
            row.update(metrics(h.to_numpy(), g) if len(g) else
                       dict(spread=np.nan, low_offset=np.nan, high_offset=np.nan))
            for tag, col in (("early", "wl_early_m"), ("late", "wl_late_m")):
                hs = sub[col].dropna()
                row[f"spread_{tag}"] = (metrics(hs.to_numpy(), g)["spread"]
                                        if len(hs) and len(g) else np.nan)
            row["adequate"] = bool(complete >= 0.75 and len(h) >= 2
                                   and np.nan_to_num(row["spread"]) >= min_spread)
            yr_rows.append(row)
    yr = pd.DataFrame(yr_rows)
    img.to_csv(ws / "07_tide" / "tide_at_image_times.csv", index=False)
    yr.to_csv(ws / "07_tide" / "tide_coverage_by_season.csv", index=False)

    cx, cy = (box["w"] + box["e"]) / 2, (box["s"] + box["n"]) / 2
    near = coords.assign(d=(coords.lon - cx) ** 2 + (coords.lat - cy) ** 2) \
                 .sort_values("d").iloc[0]["station_id"]
    layers = [_render_tide_range_png(img, yr, near, out / "tide_range.png"),
              _render_tide_spread_png(yr.dropna(subset=["spread"]),
                                      out / "tide_spread.png", min_spread)]
    shutil.copy2(ws / "07_tide" / "tide_coverage_by_season.csv", out)
    shutil.copy2(ws / "07_tide" / "tide_at_image_times.csv", out)
    ok = yr[yr.station == near]
    n_ad = int(ok["adequate"].sum())
    timing = (f"acquisition times from {src_name}" if known and
              all(s["date"] in known for s in scenes) else
              f"acquisition times NOT in the data: nominal {hh:02d}:{mm:02d} UTC ± "
              f"{int(unc.total_seconds() // 60)} min assumed — export the scene-centre "
              "times from GEE (scene_times.csv) to remove this assumption")
    def num(v, k=3):
        return None if v is None or not np.isfinite(v) else round(float(v), k)
    stations = []
    for _, c in coords.iterrows():
        g = yr[yr.station == c.station_id].sort_values("year")
        sp = g["spread"].dropna()
        stations.append({"name": c.station_id, "lat": float(c.lat), "lon": float(c.lon),
                         "mean_spread": num(sp.mean()) if len(sp) else None,
                         "seasons": [{"year": int(r.year), "n": int(r.n_matched),
                                      "spread": num(r.spread), "low": num(r.low_offset),
                                      "high": num(r.high_offset),
                                      "complete": num(r.gauge_completeness, 2),
                                      "adequate": bool(r.adequate)}
                                     for r in g.itertuples()]})
    return {"stations": stations,
            "status": f"ok — {len(scenes)} image(s) vs {len(wl)} gauge(s); at {near} "
                      f"{n_ad} of {len(ok)} season(s) reach ≥ {100*min_spread:.0f}% "
                      f"tidal spread. Gauge clock assumed UTC+"
                      f"{float(_p(spec, 'gaugeUtcOffsetH')):g} h; {timing}.",
            "files": _collect(out), "layers": layers}


# --------------------------------------------------------------------------- #
# map click: pixel values at a location (GIS "identify")
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# e) water-surface profile from the tide gauges
# --------------------------------------------------------------------------- #
def run_profile(spec, ws, log, mock):
    out = ws / "out" / "profile"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("water_surface_profiles.png", "Water-surface profiles", "graph"),
                           ("profile_rmse.png", "Interpolation accuracy (LOOCV)", "graph")])
    import numpy as np
    import pandas as pd
    api = _api(); log(f"toolkit: {api.source}")
    M = _profile_model(spec, ws, log, api)
    if not M["samples"]:
        return {"status": "no image time with readings at ≥ 2 gauges near the area — "
                          "widen the area or the years.", "files": [], "layers": []}
    m, st_s, vgm = M["method"], M["st_s"], M["vgm"]
    year_of = {sc["date"]: int(sc["season_year"]) for sc in M["scenes"]}
    grid = np.linspace(min(st_s.values()), max(st_s.values()), 200)
    prof, obs = [], []
    for d, names, s, z in M["samples"]:
        zz = _interp1d(s, z, grid, m, vgm)
        prof += [dict(date=d, season_year=year_of.get(d), s_km=round(g / 1e3, 3),
                      wl_m=round(float(v), 4), method=m) for g, v in zip(grid, zz)]
        obs += [dict(date=d, station=n, s_km=round(a / 1e3, 3), wl_m=b)
                for n, a, b in zip(names, s, z)]
    pd.DataFrame(prof).to_csv(out / "water_surface_profiles.csv", index=False)
    pd.DataFrame(obs).to_csv(out / "gauge_levels_at_images.csv", index=False)
    M["rmse"].to_csv(out / "profile_rmse.csv", index=False)
    M["rmse_station"].to_csv(out / "profile_rmse_by_station.csv", index=False)
    pd.DataFrame([dict(station=k, s_km=round(v / 1e3, 3)) for k, v in st_s.items()]
                 ).sort_values("s_km").to_csv(out / "gauge_chainage.csv", index=False)
    if vgm:
        pd.DataFrame([dict(model="exponential", nugget_m2=vgm[0], partial_sill_m2=vgm[1],
                           practical_range_km=vgm[2] / 1e3)]).to_csv(out / "kriging_variogram.csv",
                                                                       index=False)
    layers = [_render_profiles_png(pd.DataFrame(prof), pd.DataFrame(obs), st_s, m,
                                   out / "water_surface_profiles.png"),
              _render_rmse_png(M["rmse"], m, out / "profile_rmse.png")]
    r = M["rmse"].set_index("method")
    ok = r.dropna(subset=["rmse_m"])
    best = ok["rmse_m"].idxmin() if len(ok) else None
    sel = (f"{m} RMSE {r.loc[m, 'rmse_m']:.3f} m (n = {int(r.loc[m, 'n'])})"
           if np.isfinite(r.loc[m, "rmse_m"]) else
           f"{m}: no interior gauge to score (need ≥ 3 gauges)")
    return {"status": f"ok — {len(M['samples'])} image time(s), {len(st_s)} gauge(s); "
                      f"leave-one-out {sel}" + (f"; lowest RMSE: {best}." if best else "."),
            "files": _collect(out, (".png", ".csv")), "layers": layers}


def _render_profiles_png(prof, obs, st_s, method, out_png):
    import numpy as np
    from matplotlib import colormaps
    plt, fig, ax = _fig(8, 4.6)
    yrs = sorted(prof["season_year"].dropna().unique())
    cmap = colormaps["viridis"]
    for d, g in prof.groupby("date"):
        y = g["season_year"].iloc[0]
        c = cmap(yrs.index(y) / max(len(yrs) - 1, 1)) if y in yrs else "#6B7A89"
        ax.plot(g["s_km"], g["wl_m"], color=c, lw=0.9, alpha=0.75)
    ax.scatter(obs["s_km"], obs["wl_m"], s=14, color="#1F2933", zorder=3, label="Gauge at image time")
    top = ax.get_ylim()[1]
    for n, v in st_s.items():
        ax.axvline(v / 1e3, color="#6B7A89", lw=0.5, ls=":")
        ax.text(v / 1e3, top, n, rotation=90, fontsize=7, va="top", ha="right", color="#55626F")
    if len(yrs) > 1:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(min(yrs), max(yrs)))
        cb = fig.colorbar(sm, ax=ax, pad=0.01)
        cb.set_label("Season")
        tk = yrs if len(yrs) <= 8 else yrs[::max(1, len(yrs) // 6)]
        cb.set_ticks(tk); cb.set_ticklabels([str(int(t)) for t in tk])
    ax.set_xlabel("Along-channel distance from the most seaward gauge (km)")
    ax.set_ylabel("Water level (m, gauge datum)")
    ax.set_title(f"Water-surface profile at each image time ({method})", fontsize=11)
    ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="lower right")
    return _save(plt, fig, out_png)


def _render_rmse_png(rmse, method, out_png):
    plt, fig, ax = _fig(6, 3.6)
    cols = ["#C8553D" if m == method else "#6B7A89" for m in rmse["method"]]
    ax.bar(rmse["method"], rmse["rmse_m"], color=cols)
    for i, r in rmse.reset_index(drop=True).iterrows():
        if r["rmse_m"] == r["rmse_m"]:
            ax.text(i, r["rmse_m"], f"{r['rmse_m']:.3f} m\nn={int(r['n'])}", ha="center",
                    va="bottom", fontsize=8)
    ax.set_ylabel("RMSE (m)"); ax.grid(axis="y", alpha=.3)
    ax.set_ylim(0, 1.25 * max(float(rmse["rmse_m"].max()), 1e-3))
    ax.set_title("Leave-one-out RMSE at the gauges (selected method in red)", fontsize=10)
    return _save(plt, fig, out_png)


# --------------------------------------------------------------------------- #
# f) intertidal elevation (waterline method)
# --------------------------------------------------------------------------- #
def run_elevation(spec, ws, log, mock):
    """Waterline DEM (Khan et al., 2019, pyIntertidalDEM): each waterline is the
    0.5 contour (marching squares) of a scene's river mask inside the season's
    intertidal zone; every waterline point gets the water level of the
    along-channel profile at its position and the image time; the season DEM is
    the linear (Delaunay) interpolation of all its waterline points."""
    out = ws / "out" / "elevation"; out.mkdir(parents=True, exist_ok=True)
    if mock:
        return _mock(out, [("elevation_map.png", "Intertidal elevation (map)", "map"),
                           ("elevation_series.png", "Elevation and volume", "graph")])
    import numpy as np
    import pandas as pd
    from scipy import ndimage
    from scipy.interpolate import griddata
    from skimage.measure import find_contours
    api = _api(); log(f"toolkit: {api.source}")
    det, years, _ = _chain(spec, ws, log, api)
    M = _profile_model(spec, ws, log, api)
    if not M["samples"]:
        return {"status": "needs readings at ≥ 2 gauges at the image times — none near "
                          "the area.", "files": [], "layers": []}
    m, vgm = M["method"], M["vgm"]
    r = M["rmse"].set_index("method")
    sig_eta = float(r.loc[m, "rmse_m"]) if np.isfinite(r.loc[m, "rmse_m"]) else np.nan
    img = M["img"]
    half = (img["wl_late_m"] - img["wl_early_m"]).abs() / 2
    sig_t = {d: (float(np.sqrt(np.nanmean(x ** 2))) if x.notna().any() else 0.0)
             for d, x in half.groupby(img["date"])}
    lev = {d: (s, z) for d, _, s, z in M["samples"]}
    by_year = {}
    for sc in M["scenes"]:
        by_year.setdefault(int(sc["season_year"]), []).append(sc["date"])
    zref = float(_p(spec, "volRefM"))
    el = ws / "08_elevation"; el.mkdir(exist_ok=True)
    rows, done = [], []
    for y in years:
        cls, prof = _read(det / f"intertidal_{y}.tif")
        T = prof["transform"]
        dom = ndimage.binary_dilation(cls == INTERTIDAL, iterations=1)
        P_all, Z_all, St_all, n_wl = [], [], [], 0
        for d in by_year.get(y, []):
            rp = ws / "03_river_mask" / f"river_mask_{d}.tif"
            if d not in lev or not rp.exists():
                continue
            rv, _ = _read(rp)
            cs = find_contours((rv == 1).astype(float), 0.5, mask=rv != NODATA)
            if not cs:
                continue
            P = np.vstack(cs)
            ri = np.clip(np.round(P[:, 0]).astype(int), 0, rv.shape[0] - 1)
            ci = np.clip(np.round(P[:, 1]).astype(int), 0, rv.shape[1] - 1)
            P = P[dom[ri, ci]]
            if len(P) < 10:
                continue
            X = T.c + (P[:, 1] + 0.5) * T.a + (P[:, 0] + 0.5) * T.b
            Y = T.f + (P[:, 1] + 0.5) * T.d + (P[:, 0] + 0.5) * T.e
            s_obs, z_obs = lev[d]
            P_all.append(P)
            Z_all.append(_interp1d(s_obs, z_obs, M["proj"](np.c_[X, Y]), m, vgm))
            St_all.append(np.full(len(P), sig_t.get(d, 0.0)))
            n_wl += 1
        if n_wl < 2:
            log(f"  season {y}: {n_wl} waterline(s) in the intertidal zone — skipped")
            continue
        pts = pd.DataFrame(np.vstack(P_all), columns=["r", "c"]).round(3)
        pts["z"], pts["st"] = np.concatenate(Z_all), np.concatenate(St_all)
        pts = pts.groupby(["r", "c"], as_index=False).min()      # as pyIntertidalDEM
        tgt = np.argwhere(cls == INTERTIDAL).astype(float)
        z = griddata(pts[["r", "c"]].to_numpy(), pts["z"].to_numpy(), tgt, method="linear")
        zt = griddata(pts[["r", "c"]].to_numpy(), pts["st"].to_numpy(), tgt, method="linear")
        E = np.full(cls.shape, np.nan, "float32")
        St = np.full(cls.shape, np.nan, "float32")
        ti = tgt.astype(int)
        E[ti[:, 0], ti[:, 1]], St[ti[:, 0], ti[:, 1]] = z, zt
        px = abs(T.a)
        gy, gx = np.gradient(E.astype("float64"), abs(T.e), abs(T.a))
        slope = np.hypot(gx, gy)
        ok = np.isfinite(E)
        slope[ok & ~np.isfinite(slope)] = np.nanmedian(slope[ok]) if np.isfinite(slope[ok]).any() else 0
        s_pos = 0.5 * px * slope                                   # ±½ pixel waterline position
        s_sys = np.sqrt(np.nan_to_num(sig_eta) ** 2 + np.nan_to_num(St) ** 2)
        S = np.where(ok, np.sqrt(s_sys ** 2 + s_pos ** 2), np.nan).astype("float32")
        _write(el / f"elevation_{y}.tif", E, prof, nodata=float("nan"))
        _write(el / f"elev_sigma_{y}.tif", S, prof, nodata=float("nan"))
        A = _pixel_area_m2(prof)
        up = ok & (E > zref)
        V = A * float(np.sum(E[up] - zref))
        sV = A * float(np.sqrt(np.sum(s_sys[up]) ** 2 + np.sum(s_pos[up] ** 2)))
        n_int = int((cls == INTERTIDAL).sum())
        rows.append(dict(year=y, n_scenes=len(by_year.get(y, [])), n_waterlines=n_wl,
                         n_points=len(pts), dem_cover_pct=round(100 * ok.sum() / max(n_int, 1), 1),
                         z_mean_m=float(np.nanmean(E)), z_median_m=float(np.nanmedian(E)),
                         z_p05_m=float(np.nanpercentile(E[ok], 5)),
                         z_p95_m=float(np.nanpercentile(E[ok], 95)),
                         sigma_wl_interp_m=sig_eta, sigma_time_m=float(np.nanmean(St[ok])),
                         sigma_mean_m=float(np.nanmean(S[ok])), vol_ref_m=zref,
                         volume_Mm3=V / 1e6, sigma_volume_Mm3=sV / 1e6))
        done.append(y)
        log(f"  season {y}: {n_wl} waterlines, {len(pts)} points, mean z "
            f"{rows[-1]['z_mean_m']:.2f} m ± {rows[-1]['sigma_mean_m']:.2f} m")
    if not rows:
        return {"status": "no season had ≥ 2 waterlines in the intertidal zone.",
                "files": [], "layers": []}
    summ = pd.DataFrame(rows)
    summ.to_csv(el / "elevation_summary.csv", index=False)
    shutil.copy2(el / "elevation_summary.csv", out)
    ov = out / "overlay"; ov.mkdir(exist_ok=True)
    vr = (float(summ["z_p05_m"].min()), float(summ["z_p95_m"].max()))
    layers = [_overlay(el / f"elevation_{y}.tif", ov / f"elev_{y}.png", "elev",
                       "Intertidal elevation", y, vrange=vr) for y in done]
    layers += [_overlay(el / f"elev_sigma_{y}.tif", ov / f"sigma_{y}.png", "sigma",
                        "Elevation uncertainty", y) for y in done]
    layers.append(_render_elevation_png(summ, out / "elevation_series.png", zref))
    timing = ("" if img["time_source"].eq("scene-times file").all() else
              " Image times are assumed; their effect is in sigma_time_m.")
    return {"status": f"ok — {len(done)} season(s); profile {m}, σ(water level) "
                      f"{sig_eta:.2f} m (LOOCV).{timing}",
            "files": _collect(out, (".png", ".csv")) + _collect(el, (".tif",)),
            "layers": layers}


def _render_elevation_png(summ, out_png, zref):
    plt, fig, ax = _fig(8, 4.4)
    ax.fill_between(summ["year"], summ["z_p05_m"], summ["z_p95_m"], color="#D9A441",
                    alpha=.25, label="5–95 % of pixels")
    ax.errorbar(summ["year"], summ["z_mean_m"], yerr=summ["sigma_mean_m"], fmt="o-",
                color="#0B3C5D", capsize=3, label="Mean elevation ± mean 1σ")
    ax.set_xlabel("Season"); ax.set_ylabel("Elevation (m, gauge datum)")
    ax2 = ax.twinx()
    ax2.errorbar(summ["year"], summ["volume_Mm3"], yerr=summ["sigma_volume_Mm3"], fmt="s--",
                 color="#C8553D", capsize=3, ms=4, label=f"Volume above {zref:g} m")
    ax2.set_ylabel("Volume (10⁶ m³)", color="#C8553D")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=.3); _int_years(ax)
    ax.set_title("Intertidal elevation and sediment volume per season", fontsize=11)
    return _save(plt, fig, out_png)


def identify(job_id: str, lat: float, lon: float) -> dict:
    """Per-season class, water frequency and image count, and the lifespan,
    at one WGS84 location of a finished job."""
    import numpy as np
    import rasterio
    from rasterio.warp import transform as warp_xy
    ws = WORK_ROOT / job_id
    det = ws / "04_intertidal"
    names = {LAND: "Land", RIVER: "River", INTERTIDAL: "Intertidal", NODATA: "No data"}

    def sample(path):
        if not path.exists():
            return None
        with rasterio.open(path) as src:
            xs, ys = warp_xy("EPSG:4326", src.crs, [lon], [lat])
            r, c = src.index(xs[0], ys[0])
            if not (0 <= r < src.height and 0 <= c < src.width):
                return None
            v = src.read(1, window=((r, r + 1), (c, c + 1)))[0, 0]
            return None if (src.nodata is not None and not np.isnan(src.nodata)
                            and v == src.nodata) else v
    seasons = []
    for p in sorted(det.glob("intertidal_*.tif")):
        y = int(p.stem.split("_")[-1])
        cl = sample(p)
        if cl is None:
            continue
        fr = sample(det / f"freq_{y}.tif")
        nv = sample(det / f"nvalid_{y}.tif")
        ev = sample(ws / "08_elevation" / f"elevation_{y}.tif")
        seasons.append({"year": y, "class": names.get(int(cl), str(cl)),
                        "elev_m": None if ev is None or not np.isfinite(ev) else round(float(ev), 2),
                        "freq": None if fr is None or not np.isfinite(fr) else round(float(fr), 3),
                        "n_images": None if nv is None else int(nv)})
    life = sample(ws / "05_lifespan" / "lifespan_win_period_mean.tif")
    return {"lat": lat, "lon": lon, "inside": bool(seasons), "seasons": seasons,
            "lifespan_yr": None if life is None or not np.isfinite(life) else round(float(life), 2)}


# --------------------------------------------------------------------------- #
# entry point used by the job runner
# --------------------------------------------------------------------------- #
ANALYSES = {"intertidal": run_intertidal, "lifespan": run_lifespan,
            "migration": run_migration, "tide": run_tide,
            "profile": run_profile, "elevation": run_elevation}


def run_job(job_id: str, spec: dict, log) -> dict:
    ws = workspace(job_id)
    mock = resolve_mode(log) == "mock"
    results = {}
    for a in spec.get("analyses", ["intertidal"]):
        fn = ANALYSES.get(a)
        if fn is None:
            continue
        try:
            log(f"▶ {a} starting (mock={mock})")
            results[a] = fn(spec, ws, log, mock)
            log(f"✓ {a} done: {results[a]['status']}")
        except Exception as exc:
            log(f"✗ {a} failed: {exc}")
            results[a] = {"status": f"error: {exc}",
                          "trace": traceback.format_exc(), "files": []}
    return results
