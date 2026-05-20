1. Overview
1.1 Project Summary
A civic tech machine learning system that scores every intersection in San Jose by pedestrian danger level, using public open data. The project produces two distinct deliverables: an interactive web dashboard for public exploration, and a suite of publication-quality static visualizations for formally pitching findings to the San Jose City Council and Vision Zero program.
1.2 Motivation
The developer crosses a dangerous intersection daily on the walk to school — one where pedestrian signals frequently malfunction and drivers routinely fail to stop. Rather than accepting this as a personal inconvenience, this project treats it as a data problem: if this intersection is dangerous, how many others like it exist across the city, and which neighborhoods bear the most risk? The goal is to answer that question rigorously and bring the findings to people with the power to act on them.
1.3 Target Audiences
City Council & Vision Zero team — the formal pitch audience, receiving the static research visualizations and written report
General public — explorers of the interactive dashboard, able to look up their own intersections
College admissions / portfolio reviewers — evaluating the project as a demonstration of technical depth and civic engagement

2. Goals & Success Metrics
2.1 Primary Goals
Build a functioning ML model that produces a defensible, interpretable risk score for every scored intersection in San Jose
Validate the model against known high-risk corridors (Vision Zero designated areas) to confirm it is finding real signal
Produce research-quality visualizations suitable for a formal city council presentation
Deploy a publicly accessible interactive dashboard
Formally submit findings to the San Jose Vision Zero program or a city council representative
2.2 Success Metrics
Model covers at minimum 500 intersections in San Jose with sufficient data for scoring
The developer's personal intersection ranks in the top 20% of risk scores (hypothesis validation)
At least one formal submission or response from a city official or Vision Zero contact
Dashboard is publicly hosted and shareable via URL
Static figures are presentation-ready at 300 DPI

3. Scope
3.1 In Scope
Data acquisition, cleaning, and spatial joining from all listed public sources
Feature engineering across crash history, traffic volume, signal presence, school proximity, road classification
ML model training and evaluation
SHAP-based model interpretability
Interactive web dashboard (Folium + Streamlit)
Static research visualization suite (Matplotlib + Contextily)
Written pitch document or presentation deck for city council
Equity analysis overlaying risk scores with neighborhood income data
3.2 Out of Scope
Real-time data ingestion or live crash feeds
Mobile app
Pedestrian or driver behavior modeling beyond what crash records capture
Any data not publicly available (no scraping, no private APIs)
Coverage of intersections outside San Jose city limits

4. Data Sources
4.1 Primary Sources
San Jose Open Data — Crash Locations Dataset The backbone of the project. Approximately 12,987 traffic crash records containing precise lat/lng of the nearest intersection, street names, distance and direction from the nearest intersection, environmental conditions like weather and roadway conditions, time of day, primary collision factor, vehicle types involved, and injury severity. Updated weekly. This dataset provides both the training labels (crash frequency and severity) and several features (weather, time of day, collision type).
San Jose Open Data — Average Daily Traffic (ADT) Contains ADT counts collected for San Jose over the previous 15 years, updated yearly, with traffic volume broken down by direction at specific street segments. Used to normalize crash rates — a high-crash intersection on a high-volume road is different from one on a quiet residential street.
San Jose Open Data — Traffic Signals & Intersections Locations of intersections and road crossings that have traffic signals, flashing beacons, or pedestrian flashing warnings. Also a dataset of all intersections owned by San Jose and boundary intersections owned by other agencies. Used for the signal presence and signal type features.
SWITRS / TIMS (UC Berkeley SafeTREC) Provides free access to California crash data from SWITRS, geocoded so you can query, map, and download collision data filtered to San Jose specifically. Used to supplement and cross-validate the SJ Open Data crash records. Note there is a 12–18 month lag for CHP to input SWITRS data, so this source is better for historical training data than recent events.
San Jose GIS Open Data Portal Provides free, high-quality location-based data including street network geometry, school locations, zoning, and other spatial layers. Used for school proximity features, road classification, and crosswalk presence.
4.2 Supplementary Sources
Vision Zero Crash Map & Safety Corridors The city provides a 2018–2023 Crash Map as an ArcGIS Online application with detailed collision data sourced from the San Jose Police Department. Vision Zero also designates specific corridors as vulnerable areas receiving special attention for safety improvements, updated weekly. Used as ground-truth validation — the model should rank Vision Zero corridors as high risk.
OpenStreetMap via OSMNX Downloaded programmatically for road network geometry, speed limits, number of lanes, and intersection topology. Fills gaps not covered by the city GIS portal.

5. Feature Engineering
Every intersection in the dataset will be represented as a feature vector. Features fall into five categories:
5.1 Crash History Features
Total crash count (all time and rolling 3-year window)
Crash rate normalized by traffic volume (crashes per million vehicles)
Severity-weighted crash score (fatal crashes weighted highest, then severe injury, moderate, minor)
Pedestrian-specific crash count and rate
Most common primary collision factor at this intersection
Crash count by time of day (morning, afternoon, evening, night)
Crash count by season / weather condition
5.2 Traffic & Infrastructure Features
Average Daily Traffic volume (from ADT dataset)
Signal type (full traffic signal, flashing beacon, pedestrian warning, none)
Number of approaches / legs at the intersection
Posted speed limit on each approach
Road classification (arterial, collector, residential)
Presence of marked crosswalk
Presence of pedestrian countdown timer (if available in signal data)
5.3 Proximity Features
Distance to nearest school (meters)
Binary flag: within 300m of a school
Distance to nearest park or recreation area
Distance to nearest transit stop
Distance to nearest hospital or medical facility
5.4 Temporal & Environmental Features
These are crash-level features aggregated to intersection level
Proportion of crashes occurring in dark / dawn / dusk conditions
Proportion of crashes in wet or adverse road conditions
Peak crash hour for this intersection
5.5 Engineered Composite Features
Risk concentration index: how much of the street segment's total risk is concentrated at this single intersection vs spread across the segment
School proximity penalty: severity-weighted crash score multiplied by a school proximity coefficient
Signal adequacy gap: intersections with high traffic volume but low or no signal infrastructure

6. ML Model Design
6.1 Target Variable
A severity-weighted crash score per intersection.
Normalized by traffic volume to produce a rate rather than a raw count. This becomes the regression target. A secondary classification target (high risk / medium risk / low risk) will be derived by bucketing scores into thirds for the dashboard's color coding.
6.2 Model Architecture
Primary model: XGBoost regressor trained on the severity-weighted crash score. Chosen for strong performance on tabular data, built-in feature importance, and interpretability via SHAP.
Evaluation approach: Spatial cross-validation — folds are defined by geographic area rather than random split, to avoid data leakage between nearby intersections. Standard k-fold would be inappropriate here since nearby intersections share environmental conditions.
Baseline: A simple heuristic baseline (rank intersections by raw crash count) will be computed first. The ML model must meaningfully outperform this baseline to justify the added complexity.
6.3 Interpretability
SHAP values will be computed for every intersection's score. This enables:
A global feature importance plot showing which features drive risk across all intersections
A per-intersection breakdown showing why a specific intersection scored high or low
The "what if" analysis: how much would this intersection's score change if a pedestrian signal were added?
This last point is the most powerful for the city council pitch — it lets you say "adding a signal here would reduce this intersection's predicted risk by X%."
6.4 Validation
The model will be validated against Vision Zero's designated high-risk corridors. If the model is working correctly, intersections within those corridors should score significantly higher than the city average. Any major disagreements between the model and Vision Zero designations will be investigated and documented.

7. Deliverable 1 — Interactive Web Dashboard
7.1 Purpose
Public-facing exploration tool. Anyone can open it, search their intersection, and see its risk score and breakdown. Also serves as the portfolio artifact for college applications.
7.2 Tech Stack
Folium for the interactive map layer
Streamlit for the web app wrapper and UI controls
Hosted on Streamlit Community Cloud (free, shareable URL)
7.3 Features
Map View
All scored intersections displayed as colored circle markers: red (high risk), orange (medium), green (low)
Marker size scales with score — higher risk intersections are visually larger
Clicking a marker opens a popup showing: intersection name, overall risk score, top 3 contributing factors, crash count, nearest school distance, signal type
Search
User can type a street name or intersection to jump to it on the map
The developer's personal intersection is bookmarked and accessible as a default view
Filters
Filter by risk tier (show only high-risk, etc.)
Filter by proximity to schools (show only intersections within 300m of a school)
Filter by signal type (show only unsignalized intersections above a risk threshold)
Sidebar Stats
City-wide summary: total intersections scored, breakdown by risk tier
Top 10 most dangerous intersections list
District-level average risk scores
7.4 What It Does Not Do
No real-time data, no live updates
No user accounts or saved views
No mobile-optimized layout (desktop first)

8. Deliverable 2 — Static Research Visualization Suite
8.1 Purpose
Publication and presentation-quality figures for the formal city council pitch. These are the assets that go into a slide deck, PDF report, or research poster. Every figure is self-contained with a title, labeled axes, legend, and caption.
8.2 Tech Stack
Matplotlib + Seaborn for charts and statistical figures
GeoPandas + Contextily for map figures with real basemap tiles
SHAP for model interpretability figures
All exported at 300 DPI as PNG and PDF

9. The City Council Pitch
9.1 Format
A PDF report (8–12 pages) structured as a research brief, plus a presentation deck. Both use the static figures above.
9.2 Report Structure
Executive Summary (1 page) / Abstract
Problem Statement — personal story, city-wide context, Vision Zero goals
Includes past research and how this is groundbreaking
Data & Methodology — non-technical summary of sources and approach
Key Findings — the top figures with written interpretation
Equity Analysis
Policy Recommendations — specific intersections, specific interventions, estimated impact
Appendix — technical methodology, model validation details
Works Cited
9.3 Submission Target
San Jose Vision Zero program contact, plus the council representative for the district containing the developer's intersection. A follow-up email with the dashboard link and PDF report attached.

10. Build Order
Phase 1 — Data Foundation Download all datasets. Clean and standardize. Spatial join crashes to intersections. Validate record counts and geographic coverage.
Phase 2 — Feature Engineering Build the full feature matrix. One row per intersection, one column per feature. Document every feature with its source and computation logic.
Phase 3 — Baseline & Model Compute the heuristic baseline. Train XGBoost model. Run spatial cross-validation. Compute SHAP values. Validate against Vision Zero corridors.
Phase 4 — Static Figures Produce all 10 research figures. Review for clarity, labeling, and accuracy. Export at 300 DPI.
Phase 5 — Pitch Materials Write the PDF report. Build the slide deck. Draft the submission email. Send.
Phase 6 — Dashboard Build Folium map. Wrap in Streamlit. Deploy to Community Cloud. Test search and filter functionality.
Phase 6 potentially done after pitch and official adoption from the city

11. Open Questions
Can pedestrian countdown timer presence be extracted from the traffic signals dataset, or does it require a separate data request to the city?
Is census tract income data available at sufficient resolution to do the equity analysis at the intersection level, or will it need to be approximated by nearest tract centroid?
Does the crash dataset distinguish pedestrian-involved crashes clearly enough to isolate them, or will all crash types need to be used for sufficient sample size?
What is the minimum crash count threshold for an intersection to be included in scoring? Intersections with 1–2 crashes over 5 years may produce unreliable scores.

