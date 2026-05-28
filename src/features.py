"""Feature engineering: build the per-intersection feature matrix."""

import numpy as np
import pandas as pd
import geopandas as gpd

# Injury severity weights (KABCO scale)
SEVERITY_WEIGHTS = {
    "fatal": 5,
    "severe_injury": 4,
    "other_injury": 2,
    "complaint_of_pain": 1,
    "property_damage_only": 0,
}


def compute_crash_features(
    crash_intersection: pd.DataFrame,
    crashes: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate crash-level data to intersection-level features.

    crash_intersection: output of utils.snap_crashes_to_intersections
    crashes: raw crash DataFrame with severity and datetime columns
    """
    merged = crashes.join(crash_intersection, how="inner")

    agg = (
        merged.groupby("intersection_idx")
        .agg(
            crash_count=("crash_id", "count"),
            fatal_count=("severity", lambda x: (x == "fatal").sum()),
            pedestrian_count=("involves_pedestrian", "sum"),
            weighted_severity=("severity_weight", "sum"),
            night_crash_count=("is_nighttime", "sum"),
        )
        .reset_index()
    )
    return agg


def compute_signal_features(
    intersections: gpd.GeoDataFrame,
    signals: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Join traffic signal attributes to intersections."""
    from src.utils import CRS_PROJECTED, SNAP_RADIUS_M

    inters_proj = intersections.to_crs(CRS_PROJECTED)
    signals_proj = signals.to_crs(CRS_PROJECTED)

    buffered = inters_proj.copy()
    buffered["geometry"] = inters_proj.geometry.buffer(SNAP_RADIUS_M)

    joined = gpd.sjoin(signals_proj, buffered, how="right", predicate="within")
    signal_agg = (
        joined.groupby("index_right")
        .agg(
            has_signal=("signal_id", lambda x: int(x.notna().any())),
            signal_malfunction_reports=("malfunction_count", "sum"),
        )
        .reset_index()
        .rename(columns={"index_right": "intersection_idx"})
    )
    return signal_agg


def add_severity_weights(crashes: pd.DataFrame) -> pd.DataFrame:
    """Map severity labels to numeric weights in-place."""
    crashes["severity_weight"] = crashes["severity"].map(SEVERITY_WEIGHTS).fillna(0)
    return crashes


def normalize_by_adt(features: pd.DataFrame, adt: pd.DataFrame) -> pd.DataFrame:
    """Divide crash counts by Annual Daily Traffic to get exposure-adjusted rates."""
    merged = features.merge(adt, on="intersection_idx", how="left")
    adt_safe = merged["adt"].replace(0, np.nan)
    merged["crash_rate"] = merged["crash_count"] / adt_safe
    return merged


def compute_school_features(
    intersections: gpd.GeoDataFrame,
    schools: gpd.GeoDataFrame,
    proximity_threshold_m: float = 300.0,
) -> pd.DataFrame:
    """Compute distance to nearest school for each intersection.

    Returns columns: intersection_idx, school_proximity_m, near_school.
    """
    from src.utils import CRS_PROJECTED

    inters_proj = intersections[["geometry"]].to_crs(CRS_PROJECTED)
    schools_proj = schools[["geometry"]].to_crs(CRS_PROJECTED)

    nearest = gpd.sjoin_nearest(
        inters_proj,
        schools_proj,
        how="left",
        distance_col="school_proximity_m",
    )
    nearest = nearest[~nearest.index.duplicated(keep="first")]

    return pd.DataFrame(
        {
            "intersection_idx": nearest.index,
            "school_proximity_m": nearest["school_proximity_m"].values,
            "near_school": (nearest["school_proximity_m"] <= proximity_threshold_m).values,
        }
    )


def compute_composite_features(features: pd.DataFrame) -> pd.DataFrame:
    """Add engineered composite features derived from existing columns."""
    features = features.copy()

    crash_rate = features.get("crash_rate", pd.Series(0, index=features.index)).fillna(0)
    has_signal = features.get("has_signal", pd.Series(0, index=features.index)).fillna(0)
    weighted_sev = features.get("weighted_severity", pd.Series(0, index=features.index)).fillna(0)
    near_school = features.get("near_school", pd.Series(False, index=features.index)).fillna(False)

    # High traffic volume with no signal → elevated risk
    features["signal_gap"] = crash_rate * (1 - has_signal)
    # Crashes near schools carry a 1.5× severity penalty
    features["school_risk"] = weighted_sev * near_school.map({True: 1.5, False: 1.0})
    return features
