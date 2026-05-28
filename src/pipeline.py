"""End-to-end pipeline: load raw data → feature matrix → scored intersections.

Run directly:  python -m src.pipeline
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd

from src import features as feat
from src import model as mdl
from src import utils

RAW = Path("data/raw")
PROCESSED = Path("data/processed")

# OSM highway tags → integer road class (arterial=2, collector=1, residential=0)
_ROAD_CLASS = {
    "motorway": 2, "motorway_link": 2,
    "trunk": 2, "trunk_link": 2,
    "primary": 2, "primary_link": 2,
    "secondary": 1, "secondary_link": 1,
    "tertiary": 1, "tertiary_link": 1,
    "residential": 0, "living_street": 0,
    "service": 0, "unclassified": 0,
}


def load_intersections() -> tuple[gpd.GeoDataFrame, object]:
    """Download San Jose street graph from OSM; return (nodes_gdf, graph)."""
    G = ox.graph_from_bbox(
        *utils.SJ_BOUNDS,
        network_type="drive",
        simplify=True,
    )
    nodes, _ = ox.graph_to_gdfs(G)
    degrees = dict(G.degree())
    nodes["degree"] = nodes.index.map(degrees)
    return nodes[nodes["degree"] >= 3].copy(), G


def extract_osm_road_features(G, nodes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Derive speed_limit and road_class_encoded per intersection from OSM edges."""
    records = []
    for node_id in nodes.index:
        edge_data = [
            data
            for _, _, data in G.edges(node_id, data=True)
        ]
        if not edge_data:
            records.append({"osmid": node_id, "speed_limit": 0.0, "road_class_encoded": 0})
            continue

        speeds = [e.get("speed_kph", 0) for e in edge_data]
        # speed_kph may be a list when multiple values exist for one edge
        flat_speeds = []
        for s in speeds:
            if isinstance(s, list):
                flat_speeds.extend(s)
            else:
                flat_speeds.append(s)
        max_speed = float(max(flat_speeds)) if flat_speeds else 0.0

        highway_tags = [e.get("highway", "") for e in edge_data]
        flat_tags = []
        for t in highway_tags:
            if isinstance(t, list):
                flat_tags.extend(t)
            else:
                flat_tags.append(t)
        road_class = max(_ROAD_CLASS.get(t, 0) for t in flat_tags) if flat_tags else 0

        records.append(
            {"osmid": node_id, "speed_limit": max_speed, "road_class_encoded": road_class}
        )

    return pd.DataFrame(records).set_index("osmid")


def load_crashes() -> gpd.GeoDataFrame:
    """Load and minimally clean the San Jose crash CSV."""
    path = RAW / "sj_crashes.csv"
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["latitude", "longitude"])
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=utils.CRS_WGS84,
    )
    # between(20, 6) would always be False — use explicit OR for wrap-around hours
    gdf["is_nighttime"] = (gdf["hour"] >= 20) | (gdf["hour"] < 6)
    gdf = feat.add_severity_weights(gdf)
    return gdf


def run() -> gpd.GeoDataFrame:
    """Execute full pipeline; returns GeoDataFrame of scored intersections."""
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("Loading intersections from OSM...")
    intersections, G = load_intersections()

    print("Extracting OSM road features...")
    road_feats = extract_osm_road_features(G, intersections)
    intersections = intersections.join(road_feats[["speed_limit", "road_class_encoded"]])

    print("Loading crash data...")
    crashes = load_crashes()

    print("Snapping crashes to intersections...")
    snap = utils.snap_crashes_to_intersections(crashes, intersections)

    print("Engineering features...")
    crash_feats = feat.compute_crash_features(snap, crashes)

    signals = gpd.read_file(RAW / "traffic_signals.geojson")
    # Guard: malfunction_count may not be present in all signal datasets
    if "malfunction_count" not in signals.columns:
        signals["malfunction_count"] = 0
    if "signal_id" not in signals.columns:
        signals["signal_id"] = signals.index
    signal_feats = feat.compute_signal_features(intersections, signals)

    feature_matrix = crash_feats.merge(signal_feats, on="intersection_idx", how="left")

    # ADT normalization (optional — skip gracefully if file absent)
    adt_path = RAW / "adt.csv"
    if adt_path.exists():
        adt = pd.read_csv(adt_path)
        feature_matrix = feat.normalize_by_adt(feature_matrix, adt)
    else:
        print("  adt.csv not found — using raw crash_count as crash_rate proxy")
        feature_matrix["crash_rate"] = feature_matrix["crash_count"].astype(float)

    # School proximity features (optional)
    schools_path = RAW / "schools.geojson"
    if schools_path.exists():
        schools = gpd.read_file(schools_path)
        school_feats = feat.compute_school_features(intersections, schools)
        feature_matrix = feature_matrix.merge(
            school_feats, on="intersection_idx", how="left"
        )
    else:
        print("  schools.geojson not found — defaulting school_proximity_m to 9999")
        feature_matrix["school_proximity_m"] = 9999.0
        feature_matrix["near_school"] = False

    # Join OSM road features into feature matrix
    feature_matrix = feature_matrix.merge(
        road_feats[["speed_limit", "road_class_encoded"]].reset_index().rename(
            columns={"osmid": "intersection_idx"}
        ),
        on="intersection_idx",
        how="left",
    )

    # Engineered composite features
    feature_matrix = feat.compute_composite_features(feature_matrix)

    print("Training model...")
    model, _ = mdl.train(feature_matrix)
    feature_matrix["risk_score"] = mdl.compute_risk_scores(model, feature_matrix)

    _, shap_values = mdl.explain(model, feature_matrix)
    feature_matrix["top_risk_factor"] = [
        mdl.FEATURE_COLS[i]
        for i in np.argmax(np.abs(shap_values), axis=1)
    ]

    # Cache SHAP values for figure generation
    np.save(PROCESSED / "shap_values.npy", shap_values)
    (PROCESSED / "shap_feature_names.json").write_text(json.dumps(mdl.FEATURE_COLS))

    result = intersections.join(
        feature_matrix.set_index("intersection_idx"), how="left"
    )
    result.to_file(PROCESSED / "scored_intersections.geojson", driver="GeoJSON")
    print(f"Saved {len(result)} scored intersections → {PROCESSED}/scored_intersections.geojson")
    return result


if __name__ == "__main__":
    run()
