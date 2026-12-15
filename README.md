# GreenRoute AI — Smart Campus Mobility Intelligence & Explainable Decision Support Platform

**GreenRoute AI** is a web-based **Smart Campus Mobility Digital Twin** and AI decision-support platform designed for students, faculty, visitors, and campus operations administrators. It operates strictly as a web application with **zero dependency on IoT hardware, Arduino, ESP32, or physical sensors**.

> **Synthetic & Simulation Disclosure:**
> - All campus telemetry, academic timetables, pedestrian demands, safety risk estimates, parking occupancies, and shuttle schedules are generated using deterministic synthetic simulations (`seed=42`, `ml/generate_dataset.py`) on a configurable **Demonstration Campus Network**.
> - Evaluation metrics reflect chronological temporal holdout performance on the simulated dataset, not real-world police accident logs or physical campus sensors.

---

## 1. Ten Core Campus Innovations

1. **Campus Mobility Digital Twin** — Interactive Leaflet.js + OpenStreetMap digital twin with 10 campus buildings, 17 roads/walkways, 5 parking zones, 2 shuttle loops, active disruptions, a time-of-day scrubber (`07:00–21:00`), scenario presets, and animated flow simulation.
2. **Academic Schedule-Aware Mobility Prediction** — `RandomForestRegressor` + `XGBClassifier` trained on class starts/ends, student enrollment movement, event attendance, and path capacity to predict **5-min, 15-min, and 30-min** pedestrian demand and crowd levels.
3. **Accessibility-Aware Student Navigation** — Dijkstra & A\* routing supporting **Fastest**, **Less Crowded**, **Safer**, **Accessible (Step-Free / Ramp-Only)**, and **Balanced** preferences, factoring in stairs, ramps, obstacles, crowd friction, and active disruptions.
4. **Event-Aware Campus Mobility** — Schedule events (College Fest, Examination, Seminar, Placement Drive, Sports, Cultural, Graduation, Workshop) and quantify surge impact on nearby walkways, gates, parking, and shuttles.
5. **Campus Disruption Manager** — Mark pathways as *Blocked*, *Under Maintenance*, *Temporarily Closed*, *Crowded*, or *Unsafe* with expiry times and view instant Before-and-After route recalculation.
6. **Campus Mobility Scenario Lab** — One-click presets (*Main Gate Closure*, *College Fest*, *Exam Crowd*, *Blocked Walkway*, *Parking Full*, *Shuttle Delay*, *Heavy Rain*, *Pedestrian Surge*) running campus-wide ML & routing simulations.
7. **Explainable AI (SHAP)** — Real `shap.TreeExplainer` local contributions and global feature importance across Schedule Crowd, Traffic Congestion, and Safety Risk models.
8. **Pedestrian Conflict Intelligence** — Identifies high-risk campus hotspots (gates, parking exits, crosswalks, shuttle bays, narrow walkways) with ML safety risk scores and mitigations.
9. **Campus Community Reporting** — Privacy-conscious reporting for obstacles, crowding, parking, and shuttle delays with optional photo attachment and admin verification/moderation.
10. **Campus Shuttle Intelligence** — Live shuttle route overlays, stop statuses, scheduled arrivals, and interactive delay simulation.

---

## 2. Thirteen Application Pages

1. **Campus Overview** (`dashboard`)
2. **Campus Mobility Digital Twin** (`digital-twin`)
3. **Student Navigation** (`navigation`)
4. **Predictive Mobility** (`predictions`)
5. **Explainable AI** (`explain`)
6. **Campus Scenario Lab** (`simulator`)
7. **Pedestrian Safety** (`safety`)
8. **Campus Events** (`events`)
9. **Disruption Manager** (`disruptions`)
10. **Shuttle Intelligence** (`shuttles`)
11. **Community Reports** (`reports`)
12. **Analytics & Reports** (`analytics` — Mobility Trends, Smart Parking, Anomaly Detection, Model Evaluation & CSV Export)
13. **Settings** (`settings`)

---

## 3. Machine Learning Stack & Temporal Holdout Metrics

All models use chronological temporal splitting (earliest 80% timestamps train / latest 20% future timestamps test) with `ColumnTransformer` pipelines fitted strictly on training data:

| Model | Algorithm | Holdout Performance |
| :--- | :--- | :--- |
| Schedule Pedestrian Demand | `RandomForestRegressor` (5/15/30m) | MAE **5.302**, RMSE **6.707**, R² **0.9955** |
| Schedule Crowd Level | `XGBClassifier` (`multi:softprob`) | Accuracy **96.49%**, Weighted F1 **0.9647**, ROC-AUC **0.9975** |
| Traffic Congestion Level | `XGBClassifier` (`multi:softprob`) | Accuracy **96.33%**, Weighted F1 **0.9632**, ROC-AUC **0.9974** |
| Congestion Score | `RandomForestRegressor` | MAE **1.825**, RMSE **2.291**, R² **0.9902** |
| Road Safety Risk | `RandomForestClassifier` (balanced) | Accuracy **91.50%**, Weighted F1 **0.9148**, ROC-AUC **0.9898** |
| Anomaly Detector | `IsolationForest` (unsupervised) | ROC-AUC **0.9582** |
| Smart Parking (+1h) | `RandomForestRegressor` | MAE **3.058%**, RMSE **4.147%**, R² **0.9740** |

---

## 4. Setup, Execution & Testing

### Install & Run
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional (datasets, models, and SQLite DB are already pre-built):
.venv/bin/python -m ml.generate_dataset
.venv/bin/python scripts/train_models.py
.venv/bin/python scripts/initialize_database.py

# Launch application:
.venv/bin/python app.py
```

Open **`http://127.0.0.1:5050`** and sign in with:
- **Admin:** `admin` / `greenroute123`
- **Analyst:** `analyst` / `campus2026`

### Run Automated Tests
```bash
.venv/bin/pytest -v
```
