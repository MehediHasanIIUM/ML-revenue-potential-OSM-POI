import osmnx as ox
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Polygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, train_test_split, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import shap
import folium
import time
import warnings

warnings.filterwarnings("ignore")
ox.settings.timeout = 300
ox.settings.use_cache = True
ox.settings.log_console = False

# CONFIGURATION

CITY_NAME = "Kuala Lumpur, Malaysia"
GRID_SIZE = 1000  # meters
OUTPUT_PREDICTIONS = "kl_retail_rpi_predictions.csv"
OUTPUT_FEATURE_SELECTION = "kl_feature_selection.csv"
OUTPUT_MAP = "kl_retail_top10_map.html"

core_categories = ["restaurant", "cafe", "retail", "pharmacy"]
tag_sets = {
    "restaurant": {"amenity": "restaurant"},
    "cafe": {"amenity": "cafe"},
    "retail": {"shop": ["supermarket", "convenience", "clothes", "electronics", 
                        "fashion", "department_store", "mall", "beauty"]},
    "pharmacy": {"amenity": "pharmacy"},
    "parking": {"amenity": "parking"},
    "building": {"building": True}
}

# 1. FETCH CITY BOUNDARY

gdf_city = ox.geocode_to_gdf(CITY_NAME)
geom = gdf_city.union_all()
if geom.geom_type == "MultiPolygon":
    geom = max(geom.geoms, key=lambda p: p.area)
city_polygon = geom.simplify(tolerance=0.001, preserve_topology=True)
city_gdf = gpd.GeoDataFrame(geometry=[city_polygon], crs="EPSG:4326")
area_km2 = city_gdf.to_crs(epsg=3395).geometry.area.iloc[0] / 1e6
print(f"City area: {area_km2:.2f} km²")

# 2. CREATE GRID

def create_grid(polygon, grid_size_m):
    poly_gdf = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:4326")
    poly_proj = poly_gdf.to_crs(epsg=3395)
    minx, miny, maxx, maxy = poly_proj.total_bounds
    x_coords = np.arange(minx, maxx + grid_size_m, grid_size_m)
    y_coords = np.arange(miny, maxy + grid_size_m, grid_size_m)
    cells = []
    for x in x_coords:
        for y in y_coords:
            cells.append(Polygon([(x, y), (x + grid_size_m, y),
                                  (x + grid_size_m, y + grid_size_m),
                                  (x, y + grid_size_m)]))
    grid_proj = gpd.GeoDataFrame(geometry=cells, crs="EPSG:3395")
    city_union = poly_proj.union_all()
    grid_proj = grid_proj[grid_proj.intersects(city_union)]
    return grid_proj.to_crs(epsg=4326)

grid_gdf = create_grid(city_polygon, GRID_SIZE).reset_index(drop=True)
grid_gdf_proj = grid_gdf.to_crs(epsg=3395)
print(f"Created {len(grid_gdf)} grid cells")


# 3. COLLECT POI & COMPUTE FEATURES

features_list = []

for idx, cell in enumerate(grid_gdf.geometry):
    print(f"Processing grid {idx+1}/{len(grid_gdf)}")
    area_km2 = grid_gdf_proj.iloc[idx].geometry.area / 1e6
    if area_km2 <= 0:
        continue

    counts = {}
    for name, tags in tag_sets.items():
        try:
            gdf = ox.features_from_polygon(cell, tags=tags)
            counts[name] = len(gdf)
        except:
            counts[name] = 0

    # Diversity: fraction of core categories present (0-1)
    non_zero_core = sum(1 for cat in core_categories if counts.get(cat, 0) > 0)
    diversity = non_zero_core / len(core_categories)

    row = {
        "grid_id": idx,
        "restaurant_density": counts["restaurant"] / area_km2,
        "cafe_density": counts["cafe"] / area_km2,
        "retail_density": counts["retail"] / area_km2,
        "pharmacy_density": counts["pharmacy"] / area_km2,
        "parking_density": counts["parking"] / area_km2,
        "building_density": counts["building"] / area_km2,
        "diversity": diversity,
        "income_mean": 13325,
        "expenditure_mean": 7823
    }
    features_list.append(row)

df_features = pd.DataFrame(features_list)
print(f"Total grids processed: {len(df_features)}")


# 4. IMPUTE & STANDARDIZE

feature_cols = ["restaurant_density","cafe_density","retail_density","pharmacy_density",
                "parking_density","building_density","diversity","income_mean","expenditure_mean"]

imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(df_features[feature_cols]), columns=feature_cols)
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)


# 5. CREATE BALANCED TARGET RPI

X_scaled["target_rpi"] = (
    0.25 * X_scaled[["restaurant_density","cafe_density","retail_density"]].mean(axis=1) +
    0.25 * X_scaled[["parking_density"]].mean(axis=1) +
    0.25 * X_scaled["building_density"] +
    0.25 * X_scaled[["income_mean","expenditure_mean"]].mean(axis=1)
)
X_scaled["target_rpi"] += np.random.normal(0, 0.01, size=len(X_scaled))
X_scaled["target_rpi"] = (X_scaled["target_rpi"] - X_scaled["target_rpi"].min()) / \
                         (X_scaled["target_rpi"].max() - X_scaled["target_rpi"].min())

y = X_scaled["target_rpi"].values
print("\nTarget RPI stats:")
print(X_scaled["target_rpi"].describe())


# 6. TRAIN-TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(X_scaled[feature_cols], y, test_size=0.2, random_state=42)


# 7. RANDOM FOREST MODEL

rf_model = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42, n_jobs=1)
rf_model.fit(X_train, y_train)
pred = rf_model.predict(X_test)

print(f"\n Model R²: {r2_score(y_test, pred):.4f}, RMSE: {np.sqrt(mean_squared_error(y_test, pred))
:.4f}")


# 8. FEATURE IMPORTANCE ANALYSIS

# 8a. Permutation Importance (PIMP)
pimp = permutation_importance(rf_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=1)
pimp_df = pd.DataFrame({"feature": feature_cols, "importance_pimp": pimp.importances_mean})

# 8b. RFE
rfe_selector = RFE(rf_model, n_features_to_select=5)
rfe_selector.fit(X_train, y_train)
rfe_df = pd.DataFrame({"feature": feature_cols, "importance_rfe": rfe_selector.ranking_})

# 8c. Mutual Information
mi = mutual_info_regression(X_train, y_train, random_state=42)
mi_df = pd.DataFrame({"feature": feature_cols, "importance_mi": mi})

# 8d. SHAP
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)
shap_mean = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({"feature": feature_cols, "importance_shap": shap_mean})

# 8e. Combine all
feat_df = pimp_df.merge(rfe_df, on="feature").merge(mi_df, on="feature").merge(shap_df, on="feature")
feat_df.to_csv(OUTPUT_FEATURE_SELECTION, index=False)
print(f"\n Feature selection comparison saved: {OUTPUT_FEATURE_SELECTION}")

# 8f. Plot SHAP feature importance
plt.figure(figsize=(10,6))
plt.barh(shap_df["feature"], shap_df["importance_shap"])
plt.xlabel("Mean |SHAP value|")
plt.title("Feature Importance (SHAP)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


# 10. SELECT TOP 5 FEATURES & RETRAIN


# 1. Determine top 5 features from consensus
feat_df['rank_pimp'] = feat_df['importance_pimp'].rank(ascending=False)
feat_df['rank_rfe'] = feat_df['importance_rfe'].rank()  # RFE: lower ranking = better
feat_df['rank_mi'] = feat_df['importance_mi'].rank(ascending=False)
feat_df['rank_shap'] = feat_df['importance_shap'].rank(ascending=False)

# Average rank across methods
feat_df['avg_rank'] = feat_df[['rank_pimp', 'rank_rfe', 'rank_mi', 'rank_shap']].mean(axis=1)

# Select top 5 features
top5_features = feat_df.nsmallest(5, 'avg_rank')['feature'].tolist()
print(f"\n Selected top 5 features: {top5_features}")

# 2. Retrain model with only top 5 features
X_train_top5 = X_train[top5_features]
X_test_top5 = X_test[top5_features]

rf_model_top5 = RandomForestRegressor(n_estimators=300, max_depth=None, random_state=42, n_jobs=1)
rf_model_top5.fit(X_train_top5, y_train)
pred_top5 = rf_model_top5.predict(X_test_top5)

print(f" Top-5 Model R²: {r2_score(y_test, pred_top5):.4f}, RMSE: {np.sqrt(mean_squared_error(y_test, pred_top5)):.4f}")

# 3. Generate final predictions with top-5 model
X_scaled["predicted_rpi_top5"] = rf_model_top5.predict(X_scaled[top5_features])


# 9. SAVE FINAL PREDICTIONS CSV

X_scaled["predicted_rpi"] = rf_model.predict(X_scaled[feature_cols])
final_df = pd.concat([df_features.reset_index(drop=True), X_scaled[["predicted_rpi"]]], axis=1)
final_df.to_csv(OUTPUT_PREDICTIONS, index=False)
print(f"\n Predictions saved: {OUTPUT_PREDICTIONS}")


# 10. FOLIUM HEATMAP OF TOP 10 GRIDS

top10_gdf = final_df.nlargest(10, "predicted_rpi").copy()
grid_vis = grid_gdf.reset_index(drop=True)
grid_vis["grid_id"] = grid_vis.index
top10_gdf = top10_gdf.merge(grid_vis, on="grid_id")
centroid = city_polygon.centroid
m = folium.Map(location=[centroid.y, centroid.x], zoom_start=12, tiles="CartoDB positron")

rpi_min, rpi_max = top10_gdf["predicted_rpi"].min(), top10_gdf["predicted_rpi"].max()
for _, row in top10_gdf.iterrows():
    geojson = row["geometry"].__geo_interface__
    norm_rpi = (row["predicted_rpi"] - rpi_min) / (rpi_max - rpi_min + 1e-6)
    color = "#d73027" if norm_rpi > 0.7 else "#fc8d59"
    popup_html = f"<b>Grid ID:</b> {row['grid_id']}<br><b>RPI:</b> {row['predicted_rpi']:.3f}"
    folium.GeoJson(geojson, style_function=lambda x, color=color: {
        "fillColor": color, "color": "#800000", "weight": 2, "fillOpacity": 0.8
    }, popup=folium.Popup(popup_html, max_width=150)).add_to(m)

m.save(OUTPUT_MAP)
print(f"Heatmap saved: {OUTPUT_MAP}")
