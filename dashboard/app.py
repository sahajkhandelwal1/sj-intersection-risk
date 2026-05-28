"""Streamlit + Folium interactive dashboard.

Run:  streamlit run dashboard/app.py
"""

from pathlib import Path
import geopandas as gpd
import folium
import streamlit as st
from streamlit_folium import st_folium
import pandas as pd

PROCESSED = Path("data/processed")
SCORED_PATH = PROCESSED / "scored_intersections.geojson"

st.set_page_config(
    page_title="San Jose Intersection Risk",
    page_icon="🚦",
    layout="wide",
)


@st.cache_data
def load_scored() -> gpd.GeoDataFrame:
    if not SCORED_PATH.exists():
        return None
    return gpd.read_file(SCORED_PATH).to_crs("EPSG:4326")


def risk_color(score: float) -> str:
    if score >= 75:
        return "#d73027"
    if score >= 50:
        return "#fc8d59"
    if score >= 25:
        return "#fee090"
    return "#91cf60"


def build_map(gdf: gpd.GeoDataFrame) -> folium.Map:
    center = [gdf.geometry.y.mean(), gdf.geometry.x.mean()]
    m = folium.Map(location=center, zoom_start=13, tiles="CartoDB positron")

    for _, row in gdf.iterrows():
        if pd.isna(row.get("risk_score")):
            continue
        score = row["risk_score"]
        popup_html = f"""
        <b>Risk Score: {score:.1f}/100</b><br>
        Crashes: {row.get('crash_count', 'N/A')}<br>
        Fatal: {row.get('fatal_count', 'N/A')}<br>
        Top factor: {row.get('top_risk_factor', 'N/A')}<br>
        Signal: {'Yes' if row.get('has_signal') else 'No'}
        """
        folium.CircleMarker(
            location=[row.geometry.y, row.geometry.x],
            radius=max(4, min(12, score / 10)),
            color=risk_color(score),
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=220),
            tooltip=f"Risk: {score:.0f}",
        ).add_to(m)
    return m


def apply_filters(
    gdf: gpd.GeoDataFrame,
    search: str,
    risk_tiers: list[str],
    signal_filter: str,
) -> gpd.GeoDataFrame:
    filtered = gdf.dropna(subset=["risk_score"])

    # Search by street name substring (uses 'name' column if present, else osmid)
    if search.strip():
        term = search.strip().lower()
        name_col = "name" if "name" in filtered.columns else None
        if name_col:
            mask = filtered[name_col].fillna("").str.lower().str.contains(term)
        else:
            mask = filtered.index.astype(str).str.contains(term)
        filtered = filtered[mask]

    # Risk tier filter
    tier_bounds = {"High (>66)": (66, 100), "Medium (33–66)": (33, 66), "Low (<33)": (0, 33)}
    if risk_tiers:
        lo = min(tier_bounds[t][0] for t in risk_tiers)
        hi = max(tier_bounds[t][1] for t in risk_tiers)
        filtered = filtered[filtered["risk_score"].between(lo, hi)]

    # Signal presence filter
    if signal_filter == "Unsignalized only":
        filtered = filtered[filtered.get("has_signal", pd.Series(0, index=filtered.index)).fillna(0) == 0]
    elif signal_filter == "Signalized only":
        filtered = filtered[filtered.get("has_signal", pd.Series(0, index=filtered.index)).fillna(0) == 1]

    return filtered


def main() -> None:
    st.title("San Jose Pedestrian Intersection Risk")
    st.caption(
        "Click any intersection to see its risk breakdown. "
        "Scores are normalized 0–100; red = highest risk."
    )

    gdf = load_scored()
    if gdf is None:
        st.error(
            "Scored intersections not found. Run `python -m src.pipeline` first."
        )
        return

    # ── Sidebar filters ──────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Filters")

        search = st.text_input(
            "Search intersection",
            placeholder="e.g. Story Road",
            help="Filter markers by street name (partial match).",
        )

        risk_tiers = st.multiselect(
            "Risk tier",
            options=["High (>66)", "Medium (33–66)", "Low (<33)"],
            default=["High (>66)", "Medium (33–66)", "Low (<33)"],
        )

        signal_filter = st.radio(
            "Signal presence",
            options=["All", "Unsignalized only", "Signalized only"],
            index=0,
        )

        st.divider()
        st.subheader("City Summary")
        total = gdf["risk_score"].dropna()
        st.metric("Intersections scored", len(total))
        high = (total > 66).sum()
        med = total.between(33, 66).sum()
        low = (total < 33).sum()
        st.metric("High risk (>66)", high)
        st.metric("Medium risk (33–66)", med)
        st.metric("Low risk (<33)", low)

    # ── Apply filters ────────────────────────────────────────────────────────
    filtered = apply_filters(gdf, search, risk_tiers, signal_filter)

    if len(filtered) > 2000:
        st.warning(
            f"Rendering {len(filtered)} markers — map may load slowly. "
            "Use filters to narrow the view."
        )

    col1, col2 = st.columns([3, 1])

    with col1:
        m = build_map(filtered)
        st_folium(m, width=900, height=620)

    with col2:
        st.subheader("Top 10 Riskiest")
        top10 = (
            filtered[["risk_score", "crash_count", "top_risk_factor"]]
            .dropna(subset=["risk_score"])
            .nlargest(10, "risk_score")
            .reset_index(drop=True)
        )
        top10.index += 1
        st.dataframe(top10, use_container_width=True)

        st.subheader("Risk Distribution")
        st.bar_chart(
            filtered["risk_score"]
            .dropna()
            .pipe(lambda s: pd.cut(s, bins=10).value_counts().sort_index())
        )


if __name__ == "__main__":
    main()
