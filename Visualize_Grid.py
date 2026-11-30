import osmnx as ox
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Polygon, Point
import folium
from folium.plugins import MarkerCluster, MeasureControl, Fullscreen
import time


# CONFIGURATION

CITY_NAME = "Kuala Lumpur, Malaysia"
GRID_SIZE = 1000  # meters
SELECTED_GRID_ID = 267  # Change this to any grid ID you want to visualize
OUTPUT_MAP = f"grid_{SELECTED_GRID_ID}_poi_visualization.html"

# POI color scheme (consistent with academic standards)
POI_COLORS = {
    'restaurant': '#e41a1c',  # Red
    'cafe': '#377eb8',        # Blue
    'retail': '#4daf4a',      # Green
    'pharmacy': '#984ea3',    # Purple
    'parking': '#ff7f00',     # Orange
    'building': '#666666',    # Gray
    'intersection': '#a65628' # Brown - Road intersections
}

# Configure OSMnx
ox.settings.timeout = 300
ox.settings.use_cache = True
ox.settings.log_console = False

print(f"City: {CITY_NAME}")
print(f"Selected Grid ID: {SELECTED_GRID_ID}")
print(f"Grid Size: {GRID_SIZE}m × {GRID_SIZE}m")
print()

start_time = time.time()


# 1. FETCH CITY BOUNDARY & CREATE GRID

# Fetch city boundary
gdf_city = ox.geocode_to_gdf(CITY_NAME)
geom = gdf_city.union_all()
if geom.geom_type == "MultiPolygon":
    geom = max(geom.geoms, key=lambda p: p.area)
city_polygon = geom.simplify(tolerance=0.001, preserve_topology=True)

# Create grid function
def create_grid(polygon, grid_size_m):
    poly_gdf = gpd.GeoDataFrame(geometry=[polygon], crs="EPSG:4326")
    poly_proj = poly_gdf.to_crs(epsg=3395)
    minx, miny, maxx, maxy = poly_proj.total_bounds
    
    cells = []
    grid_ids = []
    x_coords = np.arange(minx, maxx, grid_size_m)
    y_coords = np.arange(miny, maxy, grid_size_m)
    
    cell_id = 0
    for x in x_coords:
        for y in y_coords:
            cell = Polygon([
                (x, y), (x + grid_size_m, y),
                (x + grid_size_m, y + grid_size_m),
                (x, y + grid_size_m)
            ])
            cells.append(cell)
            grid_ids.append(cell_id)
            cell_id += 1
    
    grid_proj = gpd.GeoDataFrame({'grid_id': grid_ids, 'geometry': cells}, crs="EPSG:3395")
    city_union = poly_proj.union_all()
    grid_proj = grid_proj[grid_proj.intersects(city_union)]
    
    return grid_proj.to_crs(epsg=4326)


grid_gdf = create_grid(city_polygon, GRID_SIZE)
print(f"Created {len(grid_gdf)} grid cells")


# 2. IDENTIFY SELECTED GRID CELL

if SELECTED_GRID_ID >= len(grid_gdf):
    print(f"Grid ID {SELECTED_GRID_ID} is out of range. Max ID is {len(grid_gdf)-1}")
    exit()

selected_grid = grid_gdf.iloc[SELECTED_GRID_ID]
grid_geometry = selected_grid.geometry
grid_bounds = grid_geometry.bounds  # (minx, miny, maxx, maxy)

print(f"Grid {SELECTED_GRID_ID} bounds: {grid_bounds}")
print(f"Center: ({grid_geometry.centroid.y:.4f}, {grid_geometry.centroid.x:.4f})")


# 3. EXTRACT STREET NETWORK & INTERSECTIONS

try:
    # Get street network for the entire city
    G = ox.graph_from_polygon(city_polygon, network_type="drive", simplify=True)
    
    # Convert graph to GeoDataFrames
    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G)
    
    # Identify intersections (nodes with 3+ connecting edges)
    nodes_gdf['is_intersection'] = nodes_gdf['street_count'] >= 3
    intersections_gdf = nodes_gdf[nodes_gdf['is_intersection']]
    
    # Filter intersections within our selected grid
    intersections_in_grid = intersections_gdf[intersections_gdf.intersects(grid_geometry)]
    
    # Prepare intersections for mapping
    if len(intersections_in_grid) > 0:
        intersections_in_grid = intersections_in_grid.copy()
        intersections_in_grid['poi_type'] = 'intersection'
        intersections_in_grid['color'] = POI_COLORS['intersection']
        intersections_in_grid['centroid'] = intersections_in_grid.geometry  # Points already
        
        print(f"Road Intersections: {len(intersections_in_grid)} features")
    else:
        intersections_in_grid = gpd.GeoDataFrame()
        print("Road Intersections: 0 features (none in this grid)")
    
    # Extract edges within grid for visualization
    edges_in_grid = edges_gdf[edges_gdf.intersects(grid_geometry)]
    print(f"Road Segments: {len(edges_in_grid)} features")
    
except Exception as e:
    print(f"Street network extraction failed: {str(e)[:50]}...")
    intersections_in_grid = gpd.GeoDataFrame()
    edges_in_grid = gpd.GeoDataFrame()


# 4. COLLECT OTHER POIs WITHIN SELECTED GRID

def extract_pois_in_grid(poi_type, tags, grid_polygon):
    """Extract POIs of specific type within the grid cell"""
    try:
        # First get POIs for the broader city area
        gdf = ox.features_from_polygon(city_polygon, tags=tags)
        
        if len(gdf) == 0:
            return gpd.GeoDataFrame()
        
        # Filter to only those within our grid cell
        gdf = gdf[gdf.intersects(grid_polygon)]
        
        # Add POI type column
        gdf['poi_type'] = poi_type
        gdf['color'] = POI_COLORS.get(poi_type, '#000000')
        
        # Calculate centroid for mapping (handles both points and polygons)
        gdf['centroid'] = gdf.geometry.centroid
        
        print(f"  ✓ {poi_type.capitalize()}: {len(gdf)} features")
        return gdf
    
    except Exception as e:
        print(f"  ✗ {poi_type.capitalize()}: {str(e)[:50]}...")
        return gpd.GeoDataFrame()

# Collect all POI types (excluding intersections which we already have)
poi_categories = {
    'restaurant': {"amenity": "restaurant"},
    'cafe': {"amenity": "cafe"},
    'retail': {"shop": True},
    'pharmacy': {"amenity": "pharmacy"},
    'parking': {"amenity": "parking"},
    'building': {"building": True}
}

all_pois = gpd.GeoDataFrame()
poi_counts = {}

# Add intersections first (if any)
if len(intersections_in_grid) > 0:
    intersections_in_grid = intersections_in_grid[['geometry', 'centroid', 'poi_type', 'color']]
    all_pois = pd.concat([all_pois, intersections_in_grid], ignore_index=True)
    poi_counts['intersection'] = len(intersections_in_grid)

# Add other POI types
for poi_type, tags in poi_categories.items():
    pois = extract_pois_in_grid(poi_type, tags, grid_geometry)
    if len(pois) > 0:
        # Keep only essential columns
        cols_to_keep = ['geometry', 'centroid', 'poi_type', 'color']
        
        # Try to get name if available
        if 'name' in pois.columns:
            cols_to_keep.append('name')
        elif 'addr:street' in pois.columns:
            cols_to_keep.append('addr:street')
        
        pois = pois[cols_to_keep]
        all_pois = pd.concat([all_pois, pois], ignore_index=True)
        poi_counts[poi_type] = len(pois)

print(f"\n POI Summary for Grid {SELECTED_GRID_ID}:")
for poi_type, count in poi_counts.items():
    print(f"   • {poi_type.capitalize()}: {count}")


# 5. CREATE INTERACTIVE MAP

# Create base map centered on the grid
center_lat = grid_geometry.centroid.y
center_lon = grid_geometry.centroid.x

m = folium.Map(
    location=[center_lat, center_lon],
    zoom_start=16,  # Higher zoom for detailed view
    tiles="CartoDB positron",
    control_scale=True
)

# Add the selected grid cell
folium.GeoJson(
    selected_grid.geometry,
    name=f"Grid {SELECTED_GRID_ID} Boundary",
    style_function=lambda x: {
        'fillColor': '#ffffcc',
        'color': '#ff9900',
        'weight': 3,
        'fillOpacity': 0.2,
        'dashArray': '5, 5'
    },
    tooltip=f"Grid Cell {SELECTED_GRID_ID}"
).add_to(m)

# Add road network layer (optional, can be toggled)
if len(edges_in_grid) > 0:
    # Simplify edges for better performance
    edges_simplified = edges_in_grid.copy()
    edges_simplified['geometry'] = edges_simplified.geometry.simplify(tolerance=0.0001)
    
    folium.GeoJson(
        edges_simplified,
        name="Road Network",
        style_function=lambda x: {
            'color': '#555555',
            'weight': 1,
            'opacity': 0.5,
            'lineCap': 'round'
        },
        tooltip="Street Segment"
    ).add_to(m)

# Create marker clusters for each POI type
marker_clusters = {}
for poi_type in POI_COLORS.keys():
    marker_clusters[poi_type] = MarkerCluster(
        name=f"{poi_type.capitalize()} ({poi_counts.get(poi_type, 0)})",
        icon_create_function=f"""
        function(cluster) {{
            var count = cluster.getChildCount();
            var color = '{POI_COLORS[poi_type]}';
            return L.divIcon({{
                html: '<div style="background-color:' + color + '"><span>' + count + '</span></div>',
                className: 'marker-cluster',
                iconSize: new L.Point(40, 40)
            }});
        }}
        """
    )

# Add POIs to their respective clusters
if len(all_pois) > 0:
    print(f"  Adding {len(all_pois)} POIs to map...")
    
    for idx, poi in all_pois.iterrows():
        poi_type = poi['poi_type']
        
        # Use centroid for location (works for both points and polygons)
        if hasattr(poi['centroid'], 'y'):
            lat = poi['centroid'].y
            lon = poi['centroid'].x
        else:
            # If centroid is not a proper geometry, skip
            continue
        
        # Get POI name for popup
        popup_text = f"<b>{poi_type.capitalize()}</b>"
        
        # Add geometry type for non-intersections
        if poi_type != 'intersection':
            geom_type = poi.geometry.geom_type
            popup_text += f"<br>Type: {geom_type}"
        else:
            popup_text += "<br>Type: Road Intersection"
            popup_text += "<br>Walkability: High"
        
        # Add name if available
        if 'name' in poi and pd.notna(poi['name']):
            popup_text += f"<br>Name: {poi['name']}"
        elif 'addr:street' in poi and pd.notna(poi['addr:street']):
            popup_text += f"<br>Street: {poi['addr:street']}"
        
        # Create different markers for different POI types
        if poi_type == 'intersection':
            # Use smaller, darker markers for intersections
            marker = folium.CircleMarker(
                location=[lat, lon],
                radius=4,  # Smaller than other POIs
                color=poi['color'],
                fill=True,
                fillColor=poi['color'],
                fillOpacity=0.9,
                weight=1.5,
                popup=folium.Popup(popup_text, max_width=300)
            )
        else:
            # Regular markers for other POIs
            marker = folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                color=poi['color'],
                fill=True,
                fillColor=poi['color'],
                fillOpacity=0.8,
                weight=2,
                popup=folium.Popup(popup_text, max_width=300)
            )
        
        # Add to appropriate cluster
        if poi_type in marker_clusters:
            marker_clusters[poi_type].add_child(marker)
    
    print(f"  ✓ POIs added to map")

# Add all clusters to map
for cluster in marker_clusters.values():
    cluster.add_to(m)

# Add layer control
folium.LayerControl(position='topright', collapsed=False).add_to(m)

# Add legend
legend_html = f'''
<div style="position: fixed; 
            bottom: 50px; right: 50px; width: 240px;
            background-color: white; padding: 15px;
            border-radius: 5px; border: 2px solid grey;
            z-index: 9999; font-family: Arial; font-size: 12px;">
    <h4 style="margin-top: 0; color: #333;">
    Grid {SELECTED_GRID_ID}: Features</h4>
    <p style="margin-bottom: 10px; font-weight: bold;">
    📍 POI Categories:</p>
'''

# Sort POI types for better legend organization
poi_types_sorted = [
    ('restaurant', 'Restaurants'),
    ('cafe', 'Cafes'),
    ('retail', 'Retail'),
    ('pharmacy', 'Pharmacies'),
    ('parking', 'Parking'),
    ('building', 'Buildings'),
    ('intersection', 'Intersections')
]

for poi_type, display_name in poi_types_sorted:
    count = poi_counts.get(poi_type, 0)
    if count > 0:  # Only show categories present in this grid
        color = POI_COLORS.get(poi_type, '#000000')
        marker_size = "6px" if poi_type != 'intersection' else "4px"
        legend_html += f'''
    <div style="margin-bottom: 5px;">
        <span style="display: inline-block; width: {marker_size}; height: {marker_size}; 
              background-color:{color}; margin-right: 8px; border-radius: 50%;"></span>
        {display_name} <span style="float:right;">{count}</span>
    </div>
        '''

legend_html += f'''
    <hr style="margin: 10px 0;">
    <p style="margin-bottom: 5px;">
    <b>Grid Information:</b><br>
    • ID: {SELECTED_GRID_ID}<br>
    • Size: {GRID_SIZE}m × {GRID_SIZE}m<br>
    • Total Features: {len(all_pois)}<br>
    • Center: ({center_lat:.4f}, {center_lon:.4f})
    </p>
    <p style="margin-bottom: 0; font-size: 0.9em; color: #666;">
    </p>
</div>
'''

m.get_root().html.add_child(folium.Element(legend_html))

# Add measurement tools
MeasureControl(
    position='bottomleft',
    primary_length_unit='meters'
).add_to(m)

Fullscreen(position='topright').add_to(m)

# Add grid info title
title_html = f'''
<div style="position: fixed; 
            top: 10px; left: 50px; width: 420px;
            background-color: white; padding: 15px;
            border-radius: 5px; border: 2px solid #ff9900;
            z-index: 9999; font-family: Arial;">
    <h3 style="margin-top: 0; color: #ff9900;">
    Grid {SELECTED_GRID_ID} Analysis</h3>
    <p style="margin-bottom: 5px;">
    <b>Location:</b> {CITY_NAME}<br>
    <b>Grid Cell:</b> {SELECTED_GRID_ID} of {len(grid_gdf)} total cells<br>
    <b>Features:</b> {len(all_pois)} points across {len(poi_counts)} categories
    </p>
    <p style="margin-bottom: 0; font-size: 0.9em; color: #666;">
    <i>📍 Brown dots = Road intersections (walkability proxy)</i><br>
    </p>
</div>
'''

m.get_root().html.add_child(folium.Element(title_html))

# ----------------------------
# 6. SAVE AND DISPLAY
# ----------------------------
m.save(OUTPUT_MAP)
execution_time = time.time() - start_time

print(f"\n Visualization saved: {OUTPUT_MAP}")

# Export feature data as CSV
if len(all_pois) > 0:
    csv_file = f"grid_{SELECTED_GRID_ID}_urban_features.csv"
    
    # Prepare data for CSV
    feature_data = []
    for idx, poi in all_pois.iterrows():
        row = {
            'feature_type': poi['poi_type'],
            'geometry_type': poi.geometry.geom_type
        }
        
        # Add coordinates from centroid
        if hasattr(poi['centroid'], 'y'):
            row['latitude'] = poi['centroid'].y
            row['longitude'] = poi['centroid'].x
        
        # Add name if available
        if 'name' in poi and pd.notna(poi['name']):
            row['name'] = poi['name']
        
        feature_data.append(row)
    
    features_df = pd.DataFrame(feature_data)
    features_df.to_csv(csv_file, index=False)
    print(f"\n Feature data exported to: {csv_file}")

# Display link if in Jupyter
try:
    from IPython.display import display, HTML
    display(HTML(f'<a href="{OUTPUT_MAP}" target="_blank">Open Grid {SELECTED_GRID_ID} Analysis</a>'))
except:
    pass