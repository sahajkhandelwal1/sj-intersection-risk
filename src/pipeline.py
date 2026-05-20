"""End-to-end pipeline: load raw data → feature matrix → scored intersections.

Run directly:  python -m src.pipeline
"""

from pathlib import Path
import geopandas as gpd
import osmnx as ox
import pandas as pd

from src import features as feat
from src import model as mdl
from src import utils

RAW = Path("data/raw")
PROCESSED = Path("data/processed")


def load_intersections() -> gpd.GeoDataFrame:
    """Download San Jose intersection graph from OSM and return as GeoDataFrame."""
    G = ox.graph_from_bbox(
        *utils.SJ_BOUNDS,
        network_type="drive",
        simplify=True,
    )
    nodes, _ = ox.graph_to_gdfs(G)
    # Keep only degree-3+ nodes (true intersections)
    degrees = dict(G.degree())
    nodes["degree"] = nodes.index.map(degrees)
    return nodes[nodes["degree"] >= 3].copy()


def load_crashes() -> pd.DataFrame:
    """Load and minimally clean the San Jose crash CSV."""
    path = RAW / "sj_crashes.csv"
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["latitude", "longitude"])
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs=utils.CRS_WGS84,
    )
    gdf["is_nighttime"] = gdf["hour"].between(20, 6, inclusive="neither")
    gdf = feat.add_severity_weights(gdf)
    return gdf


def run() -> gpd.GeoDataFrame:
    """Execute full pipeline; returns GeoDataFrame of scored intersections."""
    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("Loading intersections from OSM...")
    intersections = load_intersections()

    print("Loading crash data...")
    crashes = load_crashes()

    print("Snapping crashes to intersections...")
    snap = utils.snap_crashes_to_intersections(crashes, intersections)

    print("Engineering features...")
    crash_feats = feat.compute_crash_features(snap, crashes)

    signals = gpd.read_file(RAW / "traffic_signals.geojson")
    signal_feats = feat.compute_signal_features(intersections, signals)

    feature_matrix = (
        crash_feats.merge(signal_feats, on="intersection_idx", how="left")
    )

    print("Training model...")
    model, _ = mdl.train(feature_matrix)
    feature_matrix["risk_score"] = mdl.compute_risk_scores(model, feature_matrix)

    _, shap_values = mdl.explain(model, feature_matrix)
    import numpy as np
    feature_matrix["top_risk_factor"] = [
        mdl.FEATURE_COLS[i]
        for i in np.argmax(np.abs(shap_values), axis=1)
    ]

    result = intersections.join(
        feature_matrix.set_index("intersection_idx"), how="left"
    )
    result.to_file(PROCESSED / "scored_intersections.geojson", driver="GeoJSON")
    print(f"Saved {len(result)} scored intersections → {PROCESSED}/scored_intersections.geojson")
    return result


if __name__ == "__main__":
    run()
