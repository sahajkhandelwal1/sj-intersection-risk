"""Generate all publication-quality static figures for the city council pitch.

Usage:
    python visualizations/generate_figures.py

Outputs PNG files to visualizations/figures/ at 300 DPI.
Requires data/processed/scored_intersections.geojson to exist (run src/pipeline.py first).
"""

from pathlib import Path
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import contextily as ctx
import shap
import numpy as np

FIGURES = Path("visualizations/figures")
PROCESSED = Path("data/processed")
DPI = 300

# Highlight color for the developer's specific intersection
HIGHLIGHT_COLOR = "#FF4500"


def load_data() -> gpd.GeoDataFrame:
    path = PROCESSED / "scored_intersections.geojson"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python -m src.pipeline` first.")
    return gpd.read_file(path)


def load_shap() -> tuple[np.ndarray, list[str]] | None:
    """Load cached SHAP values written by pipeline.py, or return None if absent."""
    import json

    vals_path = PROCESSED / "shap_values.npy"
    names_path = PROCESSED / "shap_feature_names.json"
    if not vals_path.exists() or not names_path.exists():
        return None
    shap_values = np.load(vals_path)
    feature_names = json.loads(names_path.read_text())
    return shap_values, feature_names


def fig_choropleth(gdf: gpd.GeoDataFrame) -> None:
    """City-wide risk choropleth map."""
    gdf_web = gdf.to_crs("EPSG:3857")
    fig, ax = plt.subplots(figsize=(14, 12))
    gdf_web.plot(
        column="risk_score",
        cmap="YlOrRd",
        legend=True,
        legend_kwds={"label": "Pedestrian Risk Score (0–100)", "shrink": 0.6},
        ax=ax,
        markersize=4,
        alpha=0.85,
    )
    ctx.add_basemap(ax, source=ctx.providers.CartoDB.Positron)
    ax.set_title("San Jose Intersection Pedestrian Risk", fontsize=16, fontweight="bold")
    ax.set_axis_off()
    fig.savefig(FIGURES / "01_choropleth.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved 01_choropleth.png")


def fig_top20(gdf: gpd.GeoDataFrame) -> None:
    """Horizontal bar chart of the 20 highest-risk intersections."""
    top20 = gdf.nlargest(20, "risk_score").copy()
    top20["label"] = top20.get("name", top20.index.astype(str))

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [HIGHLIGHT_COLOR if i == 0 else "#E05C2A" for i in range(len(top20))]
    ax.barh(top20["label"][::-1], top20["risk_score"][::-1], color=colors[::-1])
    ax.set_xlabel("Risk Score (0–100)")
    ax.set_title("Top 20 Highest-Risk Intersections — San Jose", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_top20_intersections.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved 02_top20_intersections.png")


def fig_shap_summary(shap_values: np.ndarray, feature_names: list[str]) -> None:
    """SHAP beeswarm summary plot."""
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, feature_names=feature_names, show=False)
    plt.title("Feature Importance (SHAP Values)", fontweight="bold")
    plt.savefig(FIGURES / "03_shap_summary.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved 03_shap_summary.png")


def fig_equity_overlay(gdf: gpd.GeoDataFrame) -> None:
    """Risk score distribution with equity/neighborhood overlay placeholder."""
    fig, ax = plt.subplots(figsize=(10, 6))
    if "neighborhood" in gdf.columns:
        order = (
            gdf.groupby("neighborhood")["risk_score"]
            .median()
            .sort_values(ascending=False)
            .index
        )
        sns.boxplot(data=gdf, x="neighborhood", y="risk_score", order=order, ax=ax)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    else:
        sns.histplot(gdf["risk_score"].dropna(), bins=40, ax=ax, color="#E05C2A")
        ax.set_xlabel("Risk Score (0–100)")
    ax.set_title("Risk Score Distribution by Neighborhood", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "04_equity_overlay.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("Saved 04_equity_overlay.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    gdf = load_data()

    fig_choropleth(gdf)
    fig_top20(gdf)
    fig_equity_overlay(gdf)

    shap_data = load_shap()
    if shap_data is not None:
        fig_shap_summary(*shap_data)
    else:
        print("Skipping SHAP figure — run the pipeline first to cache SHAP values.")

    print("All figures generated.")


if __name__ == "__main__":
    main()
