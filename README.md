DeltaSAT User Manual
Sources: DeltaSAT repository · Landsat and tide-gauge database
Nazwa Tahsin, EngD Candidate, Wageningen University and Research (WUR)
1. About DeltaSAT
DeltaSAT is an open-source Python WebGIS toolkit for the Lower Meghna–Tentulia estuary (Bengal delta). From Landsat images (dry seasons 1996–2018) and field tide gauges it maps intertidal land, its elevation and lifespan, channel movement and water levels. It runs in your browser; no GIS or coding is needed.
2. Functionality
Data included: 150 Landsat scenes of the Meghna Estuary region, containing two water index inputs for each scene. They are available at 30 m spatial resolution, with clouds masked, along with field tide-gauge records (2-hourly in the 1990s, 5-min later). Both are stored in NTahsin/Ganges-Brahmaputra-Meghna-Hydro-morpho, which can be downloaded on demand and cached. The scenes were preprocessed once with the Earth Engine Python API. The details of the indexing process can be found under the methods section.
 
Figure: Region of covered by deltasat currently, and type of data availability

 
Analytics included: 
The webGIS platform can process user-selected years and regions, and run the following functions :
Analysis	Question	Main output
Intertidal extent	How much intertidal land is there each season?	Class map; area (km²)
Elevation	How high is the intertidal land?	Elevation map (m) with uncertainty; sediment volume**
Lifespan	How long does intertidal land last?	Lifespan (years) with confidence intervals
Channel migration	How fast do the banks move?	Bank lines; rate (m/yr)
Tide range capture	Do the images see the whole tide?	Share of the tide range imaged per season
Water surface profile	What is the water level along the channel at each image?	Profiles; RMSE of four interpolation methods
** subject to uncertainty of elevation and extent estimates
3. Install and run
Requires Python 3.9+ and internet for the first scene download and the basemaps.
1.	Clone NTahsin/DeltaSAT-; keep demo/ and gbm-delta-toolkit/ side by side.
2.	On command line, run: cd [folder location of demo]/demo
3.	In demo/: python -m venv .venv, then activate it (source .venv/bin/activate; Windows: .venv\Scripts\activate).
4.	pip install -r requirements.txt
5.	python run.py opens http://localhost:8000/toolkit.html.
Optional variables: GITHUB_TOKEN (higher download limit), TOOLKIT_DIR, WORK_DIR (cache and results), SCENE_TIMES_CSV (real image times, section 4.6), MOCK_MODE=1 (placeholder results for demonstrations).
Once it runs, the webGIS page will start up in your default browser. 

3. Quick start
1.	Wait until the dashed data region and the tide gauges appear on the map.
2.	Choose an area: Draw an area (click corners, click the first corner to finish, Esc cancels) or Use whole region.
3.	Choose the years: the dry season “1998” is November 1997 to April 1998. Lifespan and migration need at least two seasons.
4.	Analytical inventory: click Show extent & elevation, Show lifespan, Show movement, Check tides, Show profile or Run all analyses.
5.	Read the results: use the year slider and opacity in Results on the map; click a pixel for its class, water frequency, image count and elevation per season. Graphs and downloads are in the results drawer.
Example: 90.55–90.95° E, 22.55–22.95° N, 1996–1998: extent, elevation and profile finished in about 1 min (12 scenes, already cached).

4. Methods (How it works)
Images give the yearly maps; gauges give the water levels. Each run is clipped to your area.
Step	Functions behind
Water mask	The fused index (MNDWI + AWEI)/2 is split into water / not water per scene with Otsu's threshold. Scenes with < 50% valid area or a weak contrast (Ashman's D < 1) are skipped.
River mask	Connected water bodies of ≥ 56 pixels (≈ 0.05 km²) and channel-like shape (P²/A > 20) are kept.
Yearly map	Water frequency f = wet images / valid images per season. Land f ≤ 0.05, river f ≥ 0.95, intertidal in between and connected to the river.
Extent	Intertidal pixels × 900 m².
Elevation	The water edge (waterline) in each image lies at the gauge water level of that moment; the season map interpolates between all waterlines (Khan et al., 2019).
Lifespan	L = 1 / (1 − p), with p the yearly chance that an intertidal pixel stays intertidal.
Migration	Distance from each new bank pixel to the nearest old bank, divided by the years between seasons.
Tide range capture	Spread = range of water levels at image times ÷ the gauge's range in that season (Bishop-Taylor et al., 2019).
Water surface profile	Gauge levels at each image time are interpolated along the channel (linear, nearest, cubic spline or kriging). Accuracy is the RMSE of predicting each gauge from the others.
Full equations and assumptions are on the method pages (How this is calculated in the toolkit).

5. Settings
The defaults suit most uses (Reset to recommended). Change one at a time.
Setting	Default	Change it when
Water index	MNDWI + AWEI	Testing sensitivity (MNDWI only)
Water / land cut-off	Otsu per image	Testing sensitivity (Fixed at 0)
Season	Dry, Nov–Apr	Rarely: All months mix monsoon and dry-season levels
Min. valid area (%)	50	Small, cloudy areas (expect noisier maps)
Min. separability (D)	1.0	You want stricter scene selection (2)
Min. images per season	2	Scenes are plentiful
Min. channel size (pixels)	56	Small creeks are missing
Elongation	20	Narrow channels are removed
Water-surface interpolation	Linear	Comparing methods (see the profile RMSE)
Volume reference level (m)	0	You need volume above another level
Channel bank used for movement	Channel edge	Tracking the land margin (Shore edge)
Image time (UTC)	04:05	You know the real scene time
± uncertainty (min)	30	Real image times are supplied (0)
Gauge clock (hours ahead of UTC)	6	Gauges use another clock

Fixed in this release: frequency limits 0.05 / 0.95, connection to the river, gauge gaps up to 180 min, adequacy spread 0.5. Programmers can POST a JSON job to /jobs with roi, years, analyses and these settings; see the demo README.
6. Results and downloads
Every map is also saved as a GeoTIFF for QGIS or ArcGIS. Keep the Technical log with your results.
File	Content
intertidal_{year}.tif, freq_{year}.tif, nvalid_{year}.tif	Classes (0 land, 1 river, 2 intertidal, 255 no data), water frequency, valid images
elevation_{year}.tif, elev_sigma_{year}.tif	Elevation and its 1σ uncertainty (m, gauge datum)
intertidal_summary.csv, elevation_summary.csv	Area; mean elevation, waterlines used, volume ± σ per season
lifespan_win_*.tif, interval_lifespan_stats.csv	Lifespan maps; lifespan and intervals per period
bankline_{year}.tif, channel_migration.csv	Bank lines; mean and median m/yr
tide_coverage_by_season.csv	Spread, missed low / high tide, adequacy per gauge and season
water_surface_profiles.csv, profile_rmse.csv	Profiles per image; RMSE per method and per gauge
scene_qc.csv	Each scene: used or skipped, and why

7. Limitations and good practice
•	Intertidal means wet in some dry-season images, not a tidal-datum zone. Run Check tides before comparing seasons.
•	Elevation exists only between the lowest and highest water level imaged in a season. Its uncertainty is mostly the profile RMSE (0.7–0.9 m in our 1996–1998 test).
•	Image times are assumed (04:05 UTC ± 30 min) unless you supply scene_times.csv.
•	Gauges on parallel channels are placed on one axis, and all must share one vertical datum.
•	30 m pixels: features narrower than 60–90 m and bank shifts under 30 m per interval are not resolved.
•	Bias: lifespans across multi-year gaps are upper estimates; migration rates are lower bounds.
•	Landsat rows have different grids: keep your area inside one.
Before reporting, check scene_qc.csv, test other settings, validate with independent data, and state the version, area, years and settings.

8. Troubleshooting
Problem	Fix
“The analysis engine is not running”	Run python run.py in demo/ and reload
“needs ≥ 2 classified seasons”	Widen the years; check scene_qc.csv
Season or pixels missing	Too few valid images: enlarge the area or the years
Elevation skipped for a season	Fewer than 2 waterlines: add seasons with more scenes
Profile has no RMSE	At least 3 gauges are needed
Odd results along one edge	The area crosses two Landsat rows: redraw it
Downloads stop	GitHub rate limit: set GITHUB_TOKEN

9. Citation and references
Tahsin, N., Nienhuis, J., Hoitink, A.J.F. (2026). DeltaSAT: an open-source WebGIS toolkit for intertidal and channel change in the Bengal delta. https://github.com/NTahsin/DeltaSAT-
Landsat data courtesy of the U.S. Geological Survey; credit the tide-gauge providers as stated in the data repository.
•	Ashman, K. M., Bird, C. M. and Zepf, S. E. (1994). Detecting bimodality in astronomical datasets. The Astronomical Journal, 108, 2348–2361.
•	Bishop-Taylor, R., Sagar, S., Lymburner, L. and Beaman, R. J. (2019). Between the tides: modelling the elevation of Australia's exposed intertidal zone at continental scale. Estuarine, Coastal and Shelf Science, 223, 115–128.
•	Cressie, N. (1993). Statistics for Spatial Data (revised ed.). Wiley.
•	Feyisa, G. L., Meilby, H., Fensholt, R. and Proud, S. R. (2014). Automated Water Extraction Index: a new technique for surface water mapping using Landsat imagery. Remote Sensing of Environment, 140, 23–35.
•	Khan, M. J. U. et al. (2019). High-resolution intertidal topography from Sentinel-2 multi-spectral imagery: synergy between remote sensing and numerical modeling. Remote Sensing, 11, 2888. pyIntertidalDEM
•	Le Goff Le Gourrierec, L. et al. (2026). Four decades of morphological changes at a macrotidal bay: high-resolution intertidal sediment stock monitoring and uncertainty quantification. Coastal Engineering, 211.
•	Mason, D. C., Davenport, I. J., Robinson, G. J., Flather, R. A. and McCartney, B. S. (1995). Construction of an inter-tidal digital elevation model by the ‘water-line’ method. Geophysical Research Letters, 22(23), 3187–3190.
•	Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9(1), 62–66.
•	Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. International Journal of Remote Sensing, 27(14), 3025–3033.

