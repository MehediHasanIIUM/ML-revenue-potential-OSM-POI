# Predicting Revenue Potential Using Openly Accessible Macroeconomic (DOSM) and OSM Data
### A Machine Learning Case Study of Kuala Lumpur, Malaysia

## Project Overview

This project explores whether openly accessible spatial, urban, and socioeconomic data can be used to estimate **relative revenue potential across locations in Kuala Lumpur, Malaysia**, using machine-learning techniques.

The project combines geospatial data collection, feature engineering, construction of a proxy target variable, and machine-learning modeling. The objective is to investigate how characteristics of an urban area—such as business concentration, built environment, accessibility, population-related indicators, and purchasing-power proxies—may help distinguish locations with relatively higher or lower commercial potential.

Because actual business revenue data is not available for this study, the target is a constructed **Revenue Potential Index (RPI)**. The model therefore estimates the constructed index, not actual revenue earned by businesses.

## Research Objective

To investigate whether openly accessible spatial and socioeconomic indicators can be used to model relative revenue potential across grid-based locations in Kuala Lumpur.

## Project Workflow

The project follows a workflow broadly consisting of:

## Study Area and Spatial Unit

- **Study area:** Kuala Lumpur, Malaysia
- **Spatial unit:** approximately 1 km × 1 km grid cells
- **Grid observations:** 297 grid cells (as used in the project's analysis)

Grid-based analysis allows location characteristics to be represented consistently and compared across areas.

## Data Sources

The project uses or investigates openly accessible data sources, including:

- **OpenStreetMap (OSM):** urban features, road networks, points of interest, buildings, and related spatial information.
- **Open macroeconomic (DOSM) data:** indicators used in the project to represent economic conditions, population-related context, or purchasing-power proxies.

Data availability, geographic coverage, update frequency, and completeness vary by source. Refer to the project scripts/notebooks and data documentation for the sources actually used in each analysis.

## Urban Feature Extraction

One component of the project extracts and visualizes urban features using Python and OpenStreetMap through OSMnx.

The extraction script is configured to:
- Retrieve the Kuala Lumpur boundary.
- Generate a grid of approximately 1 km × 1 km cells.
- Select a grid cell for detailed visualization.
- Retrieve a road network and identify network nodes with three or more connecting streets as intersections.
- Retrieve selected POI categories and filter them to the selected grid cell.
- Create an interactive map of the selected area.
- Export extracted feature records to CSV.

POI categories in the extraction script include:
- Restaurants
- Cafes
- Retail / shops
- Pharmacies
- Parking
- Buildings
- Road intersections

### Interactive Map Output

The script generates an HTML map that may include:
- Selected grid-cell boundary
- Road-network overlay
- POI markers and marker clusters
- Category-based colors
- Layer control
- Legend
- Measurement tool
- Fullscreen control

### CSV Output
The extraction script exports feature records, including fields such as feature type, geometry type, latitude, longitude, and feature name where available.

Example output filenames from the script:

```text
grid_267_poi_visualization.html
grid_267_urban_features.csv
kl_retail_rpi_predictions.csv
kl_retail_top10_map.html
```
The grid ID in the filenames is configurable in the script.

## Revenue Potential Index (RPI)

Actual revenue observations were not available for the grid cells in this study. To enable a supervised machine-learning experiment, a proxy target—**Revenue Potential Index (RPI)**—was constructed from available indicators intended to represent aspects of commercial attractiveness.
The index combines four broad indicator groups with equal weighting (25% each), as defined in the project methodology:
- Commercial attractiveness
- Location accessibility
- Population density / infrastructure context
- Purchasing power
The RPI is a constructed analytical measure. It is not a direct measurement of sales, turnover, profit, or business revenue.

### Interpretation

A higher predicted RPI indicates a higher estimated relative revenue-potential score under the project's chosen index construction method. It should not be interpreted as a forecast of monetary revenue.

The model's performance metrics evaluate how accurately it predicts the constructed RPI, not how accurately it predicts real-world business revenue.

## Machine-Learning Modeling

The project uses **Random Forest Regression** to model the constructed Revenue Potential Index.

### Feature Sets

The project analysis includes a broader feature set and a reduced feature set. The reduced set contains the following urban features:

- Building density
- Parking density
- Restaurant density
- Retail density
- Cafe density

### Reported Model Results

The project analysis reported the following Random Forest results:

| Model | Number of Features | R² | RMSE |
|---|---:|---:|---:|
| Initial Random Forest | 9 | 0.9617 | 0.0208 |
| Reduced-feature Random Forest | 5 | 0.9639 | 0.0201 |

These are results for predicting the project's **constructed RPI target**. They are not validated predictions of actual business revenue.

Results may be dependent on the data, preprocessing, train/test split, and model configuration used in the analysis. For reproducibility, consult the original modeling scripts or notebooks for the exact evaluation procedure and parameter settings.

## Analytical Figures and Results

The figures below are reproduced from the project's midterm paper and are included here to make the analytical workflow and reported results easier to review.

### 1. Kuala Lumpur study grid

The study area is divided into approximately 1 km² grid cells for spatial feature aggregation and comparison.

![Kuala Lumpur 1 km grid](figures/kuala_lumpur_1km_grid.png)

### 2. OpenStreetMap feature collection examples

Examples of raw urban-feature records and the collected points of interest for Grid 174. These illustrate the raw spatial data before aggregation into model features.

**Raw OSM records sample**

![Sample OSM records](figures/sample_osm_raw_data_table.png)

**Grid view of collected POIs**

![OSM POIs in grid view](figures/osm_poi_grid_view.png)

**Street-level view of collected POIs**

![OSM POIs street view](figures/osm_poi_street_view.png)

### 3. Macroeconomic data and feature engineering

The project uses district-level DOSM income and expenditure data as socioeconomic context, then aggregates OSM counts into density features and calculates commercial diversity.

**DOSM data example**

![DOSM income and expenditure data](figures/dosm_income_expenditure_data.png)

### 4. Feature importance and feature selection

SHAP feature-importance visualization and the comparison table show the feature-ranking results reported in the paper. The selected five features were building density, parking density, restaurant density, retail density, and cafe density.

**SHAP feature importance**

![SHAP feature importance](figures/shap_feature_importance.png)

**Feature-importance comparison**

![Feature importance comparison](figures/feature_importance_comparison.png)

### 5. Predicted RPI distribution and spatial results

**Distribution of predicted RPI values**

![Predicted RPI distribution](figures/predicted_rpi_distribution.png)

**Heatmap of higher predicted RPI grid areas**

![High RPI grid heatmap](figures/high_rpi_grid_heatmap.png)

**Predicted RPI table sample**

![Predicted RPI grid table](figures/predicted_rpi_grid_table.png)

### 6. Example grid-level POI maps

The paper presents detailed POI maps for an example of a high-potential grid and a low-potential grid. These are visual examples for exploration; they should not be interpreted as independent validation of the model.

**Highest-potential grid example**

![Highest RPI grid POI map](figures/highest_rpi_grid_poi_map.png)

**Lowest-potential grid example**

![Lowest RPI grid POI map](figures/lowest_rpi_grid_poi_map.png)

> **Figure source:** Images extracted from the project's midterm paper (submitted 26 January 2026). These figures reflect the analysis and data available at that time.

## Prerequisites

```bash
pip install osmnx geopandas pandas numpy shapely folium ipython scikit-learn
```
Run the scripts on desktop

## Important Warnings & Limitations

### 1. Live external services may fail

The feature-extraction script depends on online OpenStreetMap-related services through OSMnx. External services may be unavailable, overloaded, rate-limited, or temporarily reject requests.

Possible errors include:

- HTTP `429` (rate limiting)
- HTTP `502`, `503`, or `504` (server/gateway errors)
- Connection failures
- Timeouts
- Empty or incomplete responses

The script has worked previously, but it may not work consistently on every machine or every run. A failure may be caused by external services rather than by the script itself. If a query fails, wait and retry later; avoid repeated rapid requests.

### 2. Internet connection is required for live data collection

The urban feature-extraction script retrieves data online. It is not fully offline unless adapted to use previously downloaded data.

### 3. OpenStreetMap completeness and accuracy

OSM data is community-maintained. Mapped features may be missing, duplicated, incorrectly tagged, or outdated. POI counts and urban-feature indicators should not automatically be treated as complete ground-truth measurements.

### 4. Data and results can change over time

Online datasets may be updated. The city boundary, road network, and POI data returned at different dates may vary. Results may therefore differ from earlier runs.

For reproducible analysis, save the data used in each analysis and document retrieval dates and software versions.

### 5. Package and API compatibility

Geospatial packages have complex dependencies, and package APIs may change. Different versions of OSMnx, GeoPandas, Shapely, Pandas, NumPy, Folium, or scikit-learn may produce errors or different behavior.

If the code does not run with newly installed package versions, try a compatible environment using tested versions. A version-pinned dependency file is recommended for reproducibility.

### 6. Intersections are not equivalent to walkability

The script identifies network nodes with three or more connecting streets as intersections. Intersection counts alone are not a validated walkability measure. Walkability would require additional information, including pedestrian connectivity, sidewalks, crossings, accessibility, safety, and pedestrian restrictions.

### 7. The target is a constructed index—not actual revenue

The Revenue Potential Index is constructed from proxy indicators because actual revenue ground-truth data was unavailable.
Consequently:
- The model predicts the constructed index, not observed monetary revenue.
- High model performance does not establish that the model can predict actual revenue.

### 8. Sample size and generalization

The spatial analysis uses a limited number of grid cells (297 in the reported analysis). Spatial observations may be related to nearby locations, and ordinary random train/test splitting can potentially produce optimistic evaluation results if spatial dependence is not addressed.

The model should not be assumed to generalize to other cities, time periods, or business categories without additional validation.

## Disclaimer

This is an educational and exploratory research/portfolio project. It is provided as-is. Data availability, software dependencies, and external services may change without notice.
The Revenue Potential Index is a proxy constructed for analysis and should not be interpreted as actual revenue, guaranteed commercial performance, or financial advice.

---
