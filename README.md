# San Jose Intersection Risk Scorer

Machine learning pipeline that scores every intersection in San Jose, CA by pedestrian danger level, with an interactive web dashboard and publication-quality figures for a Vision Zero city council pitch.

## Setup

```bash
pip install -r requirements.txt
```

## Workflow

1. **Place raw data** in `data/raw/` (see Data Sources below)
2. **Run the pipeline** to produce scored intersections:
   ```bash
   python -m src.pipeline
   ```
3. **Generate static figures** for presentations/PDFs:
   ```bash
   python visualizations/generate_figures.py
   ```
4. **Launch the dashboard**:
   ```bash
   streamlit run dashboard/app.py
   ```

## Data Sources

| File | Source |
|------|--------|
| `data/raw/sj_crashes.csv` | [San Jose Open Data crash dataset](https://data.sanjoseca.gov) |
| `data/raw/traffic_signals.geojson` | San Jose Traffic Signals dataset |
| SWITRS/TIMS records | UC Berkeley SafeTREC TIMS portal |
| `data/raw/adt.csv` | San Jose Annual Daily Traffic counts |

OSM intersection geometry is fetched automatically via `osmnx`.

## Project Structure

```
src/pipeline.py       # End-to-end runner: OSM → features → risk scores
src/features.py       # Crash aggregation, signal join, severity weighting
src/model.py          # XGBoost training, risk score normalization, SHAP
src/utils.py          # Spatial helpers, constants (snap radius, CRS, bounds)
dashboard/app.py      # Streamlit + Folium interactive map
visualizations/       # Static figure generation (choropleth, top-20, SHAP, equity)
notebooks/            # Exploratory analysis (run after pipeline produces processed data)
```

## Key Design Decisions

- Crashes are snapped to the nearest intersection within a **50 m buffer**
- Risk scores are min-max normalized to **[0, 100]** for council-friendly communication
- `data/raw/` is **never modified** by any script
- SHAP values drive both the dashboard popups and the figure 03 summary plot
