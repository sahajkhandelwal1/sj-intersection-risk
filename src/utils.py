"""Shared spatial helpers and constants."""

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

# San Jose bounding box (WGS84)
SJ_BOUNDS = (-122.035, 37.125, -121.585, 37.470)

# Coordinate reference systems
CRS_WGS84 = "EPSG:4326"
CRS_PROJECTED = "EPSG:3310"  # CA Albers — meters, for buffering

# Crash-to-intersection snap radius
SNAP_RADIUS_M = 50


def snap_crashes_to_intersections(
    crashes: gpd.GeoDataFrame,
    intersections: gpd.GeoDataFrame,
    radius_m: float = SNAP_RADIUS_M,
) -> pd.DataFrame:
    """Spatial join: assign each crash to the nearest intersection within radius_m.

    Returns a DataFrame with columns [crash_index, intersection_osmid, distance_m].
    Crashes with no match within radius are dropped.
    """
    crashes_proj = crashes.to_crs(CRS_PROJECTED)
    inters_proj = intersections.to_crs(CRS_PROJECTED)

    buffered = inters_proj.copy()
    buffered["geometry"] = inters_proj.geometry.buffer(radius_m)

    joined = gpd.sjoin(crashes_proj, buffered, how="inner", predicate="within")

    # Keep nearest intersection when a crash falls in multiple buffers
    joined["distance_m"] = joined.apply(
        lambda row: crashes_proj.loc[row.name].geometry.distance(
            inters_proj.loc[row["index_right"]].geometry
        ),
        axis=1,
    )
    nearest = joined.sort_values("distance_m").groupby(level=0).first()
    return nearest[["index_right", "distance_m"]].rename(
        columns={"index_right": "intersection_idx"}
    )


def load_geojson(path: str) -> gpd.GeoDataFrame:
    return gpd.read_file(path)
