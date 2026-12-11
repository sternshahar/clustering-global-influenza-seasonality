# Clustering Global Influenza Seasonality

Analysis of historical weekly laboratory-confirmed influenza surveillance data, including feature calculation, cluster analysis, climate associations, and generation of figures and tables.

## Running the analysis

Run `python code/run_all.py` from the repository root, or run the notebooks in numerical order (1-8) in `code/`.

The data preparation and clustering analyses use `data/raw_weekly_locations.csv` and `data/location_metadata.csv`. The latter contains previously calculated geographic and climate information. The external spatial inputs below are required to reproduce the geographic figures.

## External Data Sources and Licenses

The following spatial datasets are intentionally excluded from this repository. Obtain them directly from their providers and comply with their licenses.

| Dataset | Citation and download | License | Expected local file |
| --- | --- | --- | --- |
| Köppen-Geiger climate classification | Beck HE et al. (2018). Present and future Köppen-Geiger climate classification maps at 1-km resolution. *Scientific Data*, 5, 180214. [Publication](https://doi.org/10.1038/sdata.2018.214); [data archive](https://doi.org/10.6084/m9.figshare.6396959) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `data/reference/koppen_classes.tif` |
| Global Human Settlement Layer population data (GHS-POP) | Pesaresi M et al. (2024). Advances on the Global Human Settlement Layer by joint assessment of Earth Observation and population survey data. *International Journal of Digital Earth*, 17(1). [Publication](https://doi.org/10.1080/17538947.2024.2390454); [GHS-POP downloads](https://human-settlement.emergency.copernicus.eu/ghs_pop2023.php) | [CC BY 4.0; attribution requirements](https://human-settlement.emergency.copernicus.eu/GHSLhowToCite.php) | `data/reference/population_counts.tif` |
| Natural Earth geographic boundaries, version 5.1.1 | [Natural Earth vector data](https://www.naturalearthdata.com/downloads/) | [Public domain](https://www.naturalearthdata.com/about/terms-of-use/) | `data/reference/world_boundaries.gpkg` and, where applicable, `data/reference/location_boundaries.gpkg` |
| Database of Global Administrative Areas (GADM), version 4.1 | [GADM downloads](https://gadm.org/download.html) | [GADM terms](https://gadm.org/license.html): academic and other non-commercial use; redistribution requires prior permission. | `data/reference/location_boundaries.gpkg` |

### Preparing geographic inputs locally

Prepare the files with the names listed above in `data/reference/`. The climate and population rasters must have identical dimensions, spatial transform and CRS (EPSG:4326). The population raster must contain population counts per grid cell, not population density. Assemble geographic polygons with the identifiers and attributes expected by `code/draw_figures.py`.

The exact original population reference year, product release, raster preprocessing parameters and boundary assembly procedure still need to be documented. Renaming the downloaded files alone is not sufficient to guarantee exact reproduction of the original figures.

Third-party data remain subject to their original licenses. Do not commit the four local spatial inputs to Git.
