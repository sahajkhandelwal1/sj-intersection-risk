"""Streamlit + Folium interactive dashboard.

Run:  streamlit run dashboard/app.py
"""

from pathlib import Path
import geopandas as gpd
import folium
from folium.plugins import MarkerCluster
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
            radius=6,
            color=risk_color(score),
            fill=True,
            fill_opacity=0.8,
            popup=folium.Popup(popup_html, max_width=220),
            tooltip=f"Risk: {score:.0f}",
        ).add_to(m)
    return m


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

    col1, col2 = st.columns([3, 1])

    with col1:
        m = build_map(gdf)
        st_folium(m, width=900, height=620)

    with col2:
        st.subheader("Top 10 Riskiest")
        top10 = (
            gdf[["risk_score", "crash_count", "top_risk_factor"]]
            .dropna(subset=["risk_score"])
            .nlargest(10, "risk_score")
            .reset_index(drop=True)
        )
        top10.index += 1
        st.dataframe(top10, use_container_width=True)

        st.subheader("Risk Distribution")
        st.bar_chart(
            gdf["risk_score"]
            .dropna()
            .pipe(lambda s: pd.cut(s, bins=10).value_counts().sort_index())
        )


if __name__ == "__main__":
    main()
