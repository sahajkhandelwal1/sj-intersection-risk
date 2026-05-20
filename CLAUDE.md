# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

San Jose Intersection Risk Scorer — an ML pipeline that scores every intersection in San Jose, CA by pedestrian danger level. Two deliverables: (1) a Streamlit+Folium interactive dashboard, (2) publication-quality static figures for a Vision Zero city council pitch.

## Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline (OSM fetch → features → model → scored_intersections.geojson)
python -m src.pipeline

# Generate static figures (requires pipeline output)
python visualizations/generate_figures.py

# Launch interactive dashboard
streamlit run dashboard/app.py

# Run a single notebook non-interactively
jupyter nbconvert --to notebook --execute notebooks/01_data_exploration.ipynb
```

## Architecture

Data flows strictly left to right: `data/raw/` → `src/pipeline.py` → `data/processed/` → dashboard and figures.

```
src/utils.py      — spatial constants (SJ_BOUNDS, CRS, 50m snap radius) + crash-to-intersection join
src/features.py   — crash aggregation, signal join, KABCO severity weights, ADT normalization
src/model.py      — XGBoost training (cross-val), [0,100] risk normalization, SHAP explanation
src/pipeline.py   — orchestrates the above; outputs scored_intersections.geojson
dashboard/app.py  — Streamlit app; loads processed GeoJSON, renders Folium map with risk popups
visualizations/generate_figures.py — choropleth, top-20 bar, SHAP summary, equity overlay at 300 DPI
```

## Key Invariants

- `data/raw/` is **never modified** by any script — always write outputs to `data/processed/`
- Crash-to-intersection spatial joins use a **50 m buffer** (`SNAP_RADIUS_M` in `utils.py`); crashes outside this radius are dropped
- Risk scores are min-max normalized to **[0, 100]** — `model.compute_risk_scores()` owns this transform
- All projected geometry uses **EPSG:3310** (CA Albers, meters) for buffering; WGS84 for storage
- SHAP values drive both dashboard popups (`top_risk_factor` column) and figure 03

## Data Sources (place in `data/raw/`)

| File | Source |
|------|--------|
| `sj_crashes.csv` | San Jose Open Data / SWITRS-TIMS |
| `traffic_signals.geojson` | San Jose Traffic Signals dataset |
| `adt.csv` | San Jose Annual Daily Traffic counts |

OSM intersection geometry is fetched live via `osmnx` — no manual download needed.
