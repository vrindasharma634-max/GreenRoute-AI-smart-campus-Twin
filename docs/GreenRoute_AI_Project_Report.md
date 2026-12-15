<div style="text-align:center; font-family:'Times New Roman', Times, serif; padding:24px 20px 10px; page-break-after:always;">
  <p style="margin:0 0 28px;"><img src="snapshots/christ_university_logo.png" alt="Christ University Delhi-NCR" style="width:320px; border:none; border-radius:0;" /></p>
  <h2 style="font-size:18pt; font-weight:700; color:#000; margin:16px 0 34px; letter-spacing:0.3px;">MACHINE LEARNING (MCA521-4)</h2>
  <h1 style="font-size:26pt; font-weight:700; color:#16365D; margin:10px 0 12px;">GREENROUTE AI</h1>
  <p style="font-size:13.5pt; font-style:italic; color:#111; max-width:680px; margin:0 auto 38px; line-height:1.45;">Explainable AI-Based Smart Campus Mobility Digital Twin, Congestion Risk Prediction &amp; Accessibility-Aware Route Optimization Platform</p>
  <p style="font-size:13pt; font-weight:700; color:#000; margin:12px 0 14px;">BY</p>
  <p style="font-size:13pt; color:#000; margin:6px 0;">DHANYASHREE HR (25225041)</p>
  <p style="font-size:13pt; color:#000; margin:6px 0;">VRINDA SHARMA (25225029)</p>
  <p style="font-size:13pt; color:#000; margin:6px 0 38px;">APURVA ANUPAM (25225030)</p>
  <p style="font-size:13pt; font-weight:700; color:#000; margin:12px 0 14px;">SUBMITTED TO</p>
  <p style="font-size:13pt; color:#000; margin:6px 0 72px;">DR. MANJULA SHANBHOG</p>
  <p style="font-size:13pt; font-weight:700; color:#000; margin:20px 0 6px;">SCHOOL OF SCIENCES</p>
  <p style="font-size:13pt; font-weight:700; color:#000; margin:0;">2026-2027</p>
</div>

**Course:** Machine Learning (MCA521-4) • School of Sciences, Christ (Deemed to be University), Delhi-NCR (2026-2027)  
**Submitted By:** Dhanyashree HR (25225041), Vrinda Sharma (25225029), Apurva Anupam (25225030)  
**Submitted To:** Dr. Manjula Shanbhog  
**UN SDG Focus:** **SDG 11 — Sustainable Cities & Communities (Target 11.2: Safe, Accessible & Sustainable Transport)**  
**Supporting SDGs:** SDG 9 (Industry, Innovation & Infrastructure) • SDG 13 (Climate Action)  
**Project Type:** MCA Academic Project (Strictly Software / Web Application — Zero IoT Hardware Dependency)

---

## 1. Abstract

University campuses represent high-density micro-urban ecosystems where thousands of students commute concurrently inside short 10-minute bell transition windows. Unlike generic city highways, campus corridors suffer from timetable-synchronized pedestrian surges, gate bottlenecks, special events, reduced-visibility hazards, parking spillover, and barriers to step-free wheelchair accessibility. Aligned with **UN SDG 11 (Target 11.2)**, **GreenRoute AI** delivers a complete web-based Campus Mobility Digital Twin and Explainable AI platform with **zero IoT hardware dependency**.

The platform orchestrates seven serialized scikit-learn and XGBoost models evaluated strictly on chronological future holdout splits (`seed=42`): **XGBoost Traffic Classifier** (`96.33%` accuracy, `0.9974` ROC-AUC), **XGBoost Schedule Crowd Classifier** (`96.49%` accuracy, `0.9975` ROC-AUC), **Random Forest Schedule Demand Regressor** (`R² = 0.9955`, `MAE = 5.302` peds), **Random Forest Congestion Regressor** (`R² = 0.9902`, `MAE = 1.825`), **Balanced Random Forest Safety Risk Classifier** (`91.50%` accuracy, `0.9898` ROC-AUC), **Isolation Forest Anomaly Detector** (`0.9582` ROC-AUC), and **Random Forest Parking Forecaster** (`R² = 0.9740`, `MAE = 3.058%`). Every forecast generates real **SHAP TreeExplainer** feature attributions and integrates into a **Dijkstra / A\*** accessibility-aware graph router over Google Maps Live Traffic and OpenStreetMap.

---

## 2. Introduction & UN SDG Alignment

| UN SDG | Target | Contribution in GreenRoute AI |
| :--- | :--- | :--- |
| **SDG 11: Sustainable Cities & Communities** | Target 11.2 (Safe, accessible transport for all) | Step-Free / Ramp-Only accessible routing, pedestrian conflict hotspots, crowd-balanced paths, disruption detours |
| **SDG 9: Industry, Innovation & Infrastructure** | Target 9.1 / 9.c (Resilient digital infrastructure) | Zero-hardware web Digital Twin, temporal ML pipelines, SHAP XAI, modular REST APIs |
| **SDG 13: Climate Action** | Target 13.2 (Emission & congestion reduction) | +1h parking forecasting reduces circling; shuttle delay intelligence & eco-routing cut idling |

> **Synthetic Data Disclosure:** Initial datasets are deterministically simulated (`seed=42` in `ml/generate_dataset.py`: `8,568` traffic rows, `12,240` schedule horizon rows, `2,520` parking rows). Temporal holdout splitting (`80%` train / `20%` test, cutoff `2026-11-17 19:00:00`) prevents leakage.

---

## 3. Objectives, Innovations & Architecture

1. Hardware-free **Campus Mobility Digital Twin** with live geocoding (`/api/campus/geocode`), dynamic relocation (`/api/campus/context`), Google Maps `TrafficLayer`, and Leaflet OSM fallback.
2. Leak-free temporal ML prediction across **5/15/30-min academic schedule demand**, traffic congestion, road safety risk, anomalies, and **+1h parking occupancy**.
3. **Real SHAP TreeExplainer** explanations converting tree SHAP vectors into clear driving & mitigating factors.
4. **Dijkstra & A\*** accessibility routing (**Fastest, Less Crowded, Safer, Step-Free Accessible, Balanced**) respecting active SQLite pathway closures.
5. Interactive Scenario Lab, Events Impact Estimator, Disruption Manager, Shuttle Delays, Moderated Community Reports, and CSV Reports across 14 SQLite tables.

---

## 4. Methodology & Mathematical Formulations

- **Graph Edge Cost:** `Cost(e) = [w_dist*d_norm + w_cong*c_norm + w_risk*r_norm + w_ped*p_norm] * gamma_soft + P_access` (`gamma_soft = 1.45` for Crowded/Unsafe, `P_access = 4.0` when stairs lack ramps in Step-Free mode, hard exclusion for Blocked/Maintenance).
- **A\* Admissible Heuristic:** `h(v) = w_dist * (HaversineMeters(v, t) / max_dist)`.
- **SHAP One-Hot Additivity:** Original input attribution sums child binary indicator SHAP values `phi_orig(j) = sum_{m in G_j} phi(m)`.

---

## 5. Important Implementation Source Code

### Listing 5.1: Campus Weekday & Weekend Bell-Wave Demand Curve
*Source:* `ml/generate_dataset.py`

Models bimodal morning arrival (09:00), lunch class transition (13:00), and evening dispersal (17:00–17:30) demand curves using Gaussian bell peaks rather than flat random noise, reflecting authentic synchronized class schedules.

```python
def _hour_demand_curve(hour: int, is_weekend: int) -> tuple[float, float]:
    """Return (vehicle_demand_factor, pedestrian_demand_factor) for a campus hour."""
    if is_weekend:
        # Lighter campus activity peaking midday/evening
        v = 0.25 + 0.35 * np.exp(-0.5 * ((hour - 14) / 3.5) ** 2)
        p = 0.20 + 0.35 * np.exp(-0.5 * ((hour - 16) / 3.5) ** 2)
        return float(v), float(p)

    # Weekday: morning arrival (8-10), midday class transition (12-14), evening exit (17-19)
    morning = 0.95 * np.exp(-0.5 * ((hour - 9) / 1.4) ** 2)
    midday = 0.68 * np.exp(-0.5 * ((hour - 13) / 1.5) ** 2)
    evening = 0.90 * np.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2)
    base = 0.12 if 6 <= hour <= 22 else 0.04
    v_factor = base + max(morning, midday, evening)

    ped_morning = 0.82 * np.exp(-0.5 * ((hour - 9.2) / 1.3) ** 2)
    ped_lunch = 1.00 * np.exp(-0.5 * ((hour - 13) / 1.3) ** 2)
    ped_eve = 0.78 * np.exp(-0.5 * ((hour - 17) / 1.6) ** 2)
    p_factor = 0.08 + max(ped_morning, ped_lunch, ped_eve)
    return float(v_factor), float(p_factor)

```

### Listing 5.2: Leak-Free Chronological Split, XGBoost Training & Global SHAP
*Source:* `ml/training/train_all.py`

Prevents temporal look-ahead leakage by splitting strictly along sorted timestamps (80% earliest timestamps train, 20% latest timestamps holdout). Preprocessing transformers fit solely on training rows, and shap.TreeExplainer aggregates one-hot SHAP attributions back to human-readable features.

```python
def _temporal_split(df: pd.DataFrame, train_ratio: float = 0.80) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split DataFrame chronologically by unique timestamps to prevent leakage."""
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    unique_ts = df_sorted["timestamp"].unique()
    split_idx = int(len(unique_ts) * train_ratio)
    cutoff_ts = unique_ts[split_idx]
    train_df = df_sorted[df_sorted["timestamp"] < cutoff_ts].copy()
    test_df = df_sorted[df_sorted["timestamp"] >= cutoff_ts].copy()
    return train_df, test_df, str(cutoff_ts)


def _aggregate_global_shap(
    shap_vals: np.ndarray,
    group_map: list[tuple[str, str]],
) -> list[dict]:
    """
    Aggregate mean(|SHAP|) across one-hot encoded groups back to logical input features.
    Handles both 2D (n_samples, n_features) and 3D (n_samples, n_features, n_classes) arrays.
    """
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        # Mean absolute SHAP across samples and classes
        per_col = np.mean(np.abs(arr), axis=(0, 2))
    else:
        per_col = np.mean(np.abs(arr), axis=0)

    grouped: dict[str, float] = {}
    for idx, (_, orig_feat) in enumerate(group_map):
        grouped[orig_feat] = grouped.get(orig_feat, 0.0) + float(per_col[idx])

    total = sum(grouped.values()) or 1.0
    items = [
        {
            "feature": k,
            "label": FEATURE_DISPLAY_NAMES.get(k, k),
            "importance": round(v, 5),
            "share_pct": round((v / total) * 100.0, 2),
        }
        for k, v in grouped.items()
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


    traf_preproc = build_preprocessor(TRAFFIC_NUMERIC_FEATURES, TRAFFIC_CATEGORICAL_FEATURES)
    X_traf_train = traf_preproc.fit_transform(train_df[TRAFFIC_ALL_FEATURES])
    X_traf_test = traf_preproc.transform(test_df[TRAFFIC_ALL_FEATURES])
    traf_feature_names = list(traf_preproc.get_feature_names_out())
    traf_group_map = get_feature_group_map(traf_preproc, TRAFFIC_NUMERIC_FEATURES, TRAFFIC_CATEGORICAL_FEATURES)

    xgb_traffic = XGBClassifier(
        n_estimators=180,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.88,
        colsample_bytree=0.88,
        objective="multi:softprob",
        num_class=len(TRAFFIC_CLASSES),
        eval_metric="mlogloss",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    xgb_traffic.fit(X_traf_train, y_traf_train)

    y_traf_pred = xgb_traffic.predict(X_traf_test)
    y_traf_prob = xgb_traffic.predict_proba(X_traf_test)
    xgb_traf_metrics = _classification_metrics(y_traf_test, y_traf_pred, y_traf_prob, TRAFFIC_CLASSES)

    # Benchmark Random Forest on identical split for comparison
    rf_traffic_bench = RandomForestClassifier(
        n_estimators=160,
        max_depth=14,
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    rf_traffic_bench.fit(X_traf_train, y_traf_train)
    rf_traf_metrics = _classification_metrics(
        y_traf_test,
        rf_traffic_bench.predict(X_traf_test),
        rf_traffic_bench.predict_proba(X_traf_test),
        TRAFFIC_CLASSES,
    )

    # Global SHAP for Traffic Classifier
    sample_n = min(240, X_traf_test.shape[0])
    traf_explainer = shap.TreeExplainer(xgb_traffic)
    traf_shap_sample = traf_explainer.shap_values(X_traf_test[:sample_n])
    traf_global_shap = _aggregate_global_shap(traf_shap_sample, traf_group_map)

```

### Listing 5.3: Real-Time Local SHAP TreeExplainer & Natural-Language Generator
*Source:* `ml/explainability/shap_explainer.py`

Normalizes SHAP TreeExplainer outputs across multiclass XGBoost and scikit-learn Random Forest ensembles and dynamically constructs plain-English driver summaries separating pushing-up factors (positive SHAP) from mitigating factors (negative SHAP).

```python
def _generate_narrative(
    target_label: str,
    predicted_label: str,
    factors: list[dict],
    domain: str = "traffic",
) -> str:
    """
    Construct a natural-language explanation strictly from the actual top
    SHAP positive and negative contributing factors.
    """
    pos = [f for f in factors if f["shap_value"] > 0.001][:3]
    neg = [f for f in factors if f["shap_value"] < -0.001][:2]

    metric_noun = "traffic congestion" if domain == "traffic" else "road safety risk"
    if pos:
        pos_phrases = [f"{f['label'].lower()} ({f['input_value']})" for f in pos]
        if len(pos_phrases) == 1:
            drivers_text = pos_phrases[0]
        elif len(pos_phrases) == 2:
            drivers_text = f"{pos_phrases[0]} and {pos_phrases[1]}"
        else:
            drivers_text = f"{pos_phrases[0]}, {pos_phrases[1]}, and {pos_phrases[2]}"
        sentence = (
            f"The model predicts {predicted_label} {metric_noun} primarily driven by "
            f"{drivers_text}."
        )
    else:
        sentence = (
            f"The model predicts {predicted_label} {metric_noun} with balanced baseline "
            f"inputs showing minimal upward pressure."
        )

    if neg:
        mit_phrases = [f"{f['label'].lower()} ({f['input_value']})" for f in neg]
        mit_text = " and ".join(mit_phrases)
        sentence += f" Mitigating downward influence comes from {mit_text}."

    return sentence


class ShapExplanationEngine:
    """Caches TreeExplainers for loaded joblib model bundles."""

    def __init__(self):
        self._explainers: dict[str, shap.TreeExplainer] = {}

    def _get_explainer(self, key: str, model: Any) -> shap.TreeExplainer:
        if key not in self._explainers:
            self._explainers[key] = shap.TreeExplainer(model)
        return self._explainers[key]

```

### Listing 5.4: Unsupervised Isolation Forest Anomaly Pipeline
*Source:* `ml/training/train_all.py`

Trains an unsupervised IsolationForest (n_estimators=180, contamination=0.026) over median-imputed and Z-standardized traffic/speed features, storing training distribution statistics so the API can report exact Z-score root causes alongside outlier alerts.

```python
    anom_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_anom_train = anom_pipe.fit_transform(train_df[ANOMALY_FEATURES])
    X_anom_test = anom_pipe.transform(test_df[ANOMALY_FEATURES])

    iso_forest = IsolationForest(
        n_estimators=180,
        contamination=0.026,
        max_samples="auto",
        random_state=RANDOM_SEED,
        n_jobs=4,
    )
    iso_forest.fit(X_anom_train)

    # Predict on temporal test split: IsolationForest outputs -1 for anomaly, 1 for normal
    raw_anom_pred = iso_forest.predict(X_anom_test)
    y_anom_pred = (raw_anom_pred == -1).astype(int)
    y_anom_true = test_df["is_anomaly"].to_numpy().astype(int)
    # Higher score = more anomalous
    anom_scores = -iso_forest.decision_function(X_anom_test)

    try:
        anom_roc = float(roc_auc_score(y_anom_true, anom_scores))
    except ValueError:
        anom_roc = None

    anom_metrics = {
        "precision": round(float(precision_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_anom_true, y_anom_pred, zero_division=0)), 4),
        "roc_auc": round(anom_roc, 4) if anom_roc is not None else None,
        "test_true_anomalies": int(y_anom_true.sum()),
        "test_detected_anomalies": int(y_anom_pred.sum()),
        "contamination": 0.026,
    }
```

### Listing 5.5: Accessibility & Disruption-Aware Dijkstra / A* Campus Router
*Source:* `backend/services/route_service.py`

Computes multi-objective edge traversal costs combining normalized distance, live ML congestion, safety risk, pedestrian conflict, soft disruption penalties (Crowded/Unsafe), hard exclusions for Blocked/Maintenance edges, and +4.0 accessibility penalties for stairs/no-ramp segments when Step-Free mode is active.

```python
def _edge_cost(
    edge: dict,
    weights: dict[str, float],
    max_dist: float,
    accessible_only: bool = False,
) -> float:
    d_norm = edge["distance_m"] / max(1.0, max_dist)
    c_norm = edge["ml_congestion_score"] / 100.0
    r_norm = edge["ml_risk_score"] / 100.0
    acc = max(0.45, float(edge["accessibility_score"]))
    p_norm = min(1.0, float(edge["pedestrian_zone"]) * (edge["current_state"]["pedestrian_count"] / 180.0)) / acc

    cost = (
        weights["distance"] * d_norm
        + weights["congestion"] * c_norm
        + weights["risk"] * r_norm
        + weights["pedestrian_conflict"] * p_norm
    )

    # Disruption penalty for soft disruptions (Crowded / Unsafe)
    dis = edge.get("active_disruption")
    if dis and dis.get("disruption_type") in ("Crowded", "Unsafe"):
        cost *= 1.45

    # Heavy penalty for stairs/no-ramp in accessibility mode
    if accessible_only and (edge.get("has_stairs") or not edge.get("has_ramp", True)):
        cost += 4.0

    return max(0.001, float(cost))


def _shortest_path(
    adj: dict[str, list[dict]],
    start_node: str,
    end_node: str,
    weights: dict[str, float],
    max_dist: float,
    algorithm: str = "dijkstra",
    accessible_only: bool = False,
    blocked_ids: set[str] | None = None,
    active_nodes: dict | None = None,
) -> tuple[list[dict], float]:
    nodes_map = active_nodes or NODES
    target = nodes_map[end_node]
    blocked = blocked_ids or set()

    def heuristic(node_id: str) -> float:
        if algorithm != "astar":
            return 0.0
        cur = nodes_map[node_id]
        straight_m = haversine_meters(cur["lat"], cur["lng"], target["lat"], target["lng"])
        return weights["distance"] * (straight_m / max(1.0, max_dist))

    pq: list[tuple[float, float, str, list[dict]]] = [(heuristic(start_node), 0.0, start_node, [])]
    best_g: dict[str, float] = {start_node: 0.0}

    while pq:
        _, g_score, u, path_edges = heapq.heappop(pq)
        if u == end_node:
            return path_edges, g_score
        if g_score > best_g.get(u, float("inf")) + 1e-9:
            continue

        for item in adj.get(u, []):
            edge = item["edge"]
            if edge["road_id"] in blocked:
                continue
            v = item["next_node"]
            step_cost = _edge_cost(edge, weights, max_dist, accessible_only=accessible_only)
            new_g = g_score + step_cost
            if new_g < best_g.get(v, float("inf")):
                best_g[v] = new_g
                f_score = new_g + heuristic(v)
                heapq.heappush(pq, (f_score, new_g, v, path_edges + [item]))

    return [], float("inf")

```

### Listing 5.6: Dual Google Maps + OpenStreetMap Campus Rendering Engine
*Source:* `frontend/static/js/map_engine.js`

Unifies live Google Maps (with google.maps.TrafficLayer and dynamic marker/polyline state preservation) and Leaflet OpenStreetMap fallback behind a shared CampusMapEngine abstraction so basemap switching and auth fallback never break overlays.

```javascript
function isNativeGoogleMapsAvailable() {
  return Boolean(!window.__gmAuthFailed && window.google && window.google.maps && typeof window.google.maps.Map === 'function');
}

class CampusMapEngine {
  constructor(containerId, options = {}) {
    this.containerId = containerId;
    this.el = document.getElementById(containerId);
    this.center = options.center || [28.5455, 77.1925];
    this.zoom = options.zoom || 16;
    this.mode = options.mode || 'traffic';
    this.interactive = options.interactive !== false;

    this.backend = null; // 'google' | 'leaflet'
    this.gmap = null;
    this.gTrafficLayer = null;
    this.gInfoWindow = null;

    this.lmap = null;
    this.lLayerGroups = {};

    // Logical layers store { polylines: [], markers: [], lastDefs: [] }
    this.layers = {};

    if (this.el) {
      this._initBackend(this.mode);
      window.GreenRoute.mapEngines[containerId] = this;
    }
  }

  _initBackend(mode) {
    this.mode = mode;
    const useGoogle = mode !== 'osm' && isNativeGoogleMapsAvailable();

    // Cleanly tear down previous backend if switching between Google <-> Leaflet
    if (useGoogle && this.backend !== 'google') {
      this._destroyLeaflet();
      this._initGoogle();
    } else if (!useGoogle && this.backend !== 'leaflet') {
      this._destroyGoogle();
      this._initLeaflet();
    } else if (useGoogle && this.backend === 'google') {
      this._applyGoogleMode(mode);
    }
  }

  _initGoogle() {
    this.el.innerHTML = '';
    this.backend = 'google';
    this.gmap = new google.maps.Map(this.el, {
      center: { lat: this.center[0], lng: this.center[1] },
      zoom: this.zoom,
      mapTypeId: this.mode === 'hybrid' ? 'hybrid' : 'roadmap',
      disableDefaultUI: !this.interactive,
      zoomControl: this.interactive,
      mapTypeControl: false,
      streetViewControl: false,
      fullscreenControl: this.interactive,
      clickableIcons: true,
    });
    this.gTrafficLayer = new google.maps.TrafficLayer();
    this.gInfoWindow = new google.maps.InfoWindow();
    this._applyGoogleMode(this.mode);
  }

  _applyGoogleMode(mode) {
    if (!this.gmap) return;
    this.gmap.setMapTypeId(mode === 'hybrid' ? 'hybrid' : 'roadmap');
    if (this.gTrafficLayer) {
      this.gTrafficLayer.setMap(mode === 'traffic' ? this.gmap : null);
    }
  }

```

### Listing 5.7: Flask Application Factory & Zero-Stale-Cache Headers
*Source:* `app.py`

Initializes SQLite tables on first launch, pre-loads all seven serialized ML pipelines once at startup via get_predictor(), sets cache-control headers on HTML/JS responses to prevent stale frontend assets, and mounts modular API blueprints.

```python
def create_app(test_config: dict | None = None) -> Flask:
    template_dir = str(Path(__file__).resolve().parent / "frontend" / "templates")
    static_dir = str(Path(__file__).resolve().parent / "frontend" / "static")

    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
    app.config.from_object(Config)
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    if test_config:
        app.config.update(test_config)

    CORS(app, supports_credentials=True)

    @app.after_request
    def _no_stale_frontend_cache(response):
        mimetype = (response.mimetype or "").lower()
        if mimetype in ("text/html", "application/javascript", "text/javascript"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    # Ensure database exists and is seeded
    db_path = Path(app.config["DATABASE_PATH"])
    if not db_path.exists():
        init_and_seed_db(db_path=db_path)

    # Pre-load trained ML models once at app creation
    get_predictor()

    app.teardown_appcontext(close_db)

    # Register blueprints
    app.register_blueprint(auth_pages_bp)
```

---

## 6. Experimental Results, Confusion Matrices & Input/Output Snapshots

### 6.1 Temporal Holdout Metrics (`ml/models/evaluation_report.json`)

| Model | Algorithm | Accuracy / R² | F1 / MAE | ROC-AUC / RMSE |
| :--- | :--- | :--- | :--- | :--- |
| Schedule Crowd | `XGBClassifier` | **96.49%** | F1 **0.9647** | ROC-AUC **0.9975** |
| Traffic Congestion | `XGBClassifier` | **96.33%** | F1 **0.9632** | ROC-AUC **0.9974** |
| Schedule Demand (5/15/30m) | `RandomForestRegressor` | R² **0.9955** | MAE **5.302** | RMSE **6.707** |
| Congestion Score | `RandomForestRegressor` | R² **0.9902** | MAE **1.825** | RMSE **2.291** |
| Road Safety Risk | `RandomForestClassifier` | **91.50%** | F1 **0.9148** | ROC-AUC **0.9898** |
| Anomaly Detector | `IsolationForest` | — | F1 **0.4167** | ROC-AUC **0.9582** |
| Parking +1h Occupancy | `RandomForestRegressor` | R² **0.9740** | MAE **3.058%** | RMSE **4.147%** |

![Model Benchmarks](snapshots/10_model_benchmarks.png)
![Global SHAP Feature Importance](snapshots/11_shap_global_importance.png)

### 6.2 Confusion Matrices (Holdout Split)

**Traffic Congestion Classifier (`XGBClassifier`, n=1,717):**
`Low=[1028,13,0,0]`, `Medium=[25,423,8,0]`, `High=[0,8,110,4]`, `Severe=[0,0,5,93]`

**Road Safety Risk Classifier (`RandomForestClassifier`, n=1,717):**
`Low Risk=[894,33,0,0]`, `Moderate Risk=[36,385,23,0]`, `High Risk=[0,32,252,10]`, `Critical Risk=[0,0,12,40]`

### 6.3 Input & Output UI Snapshots (Captured Live via Chrome)

1. **Login Input (`/login`):** ![Login Screen](snapshots/01_login_input.png)
2. **Campus Overview (Relocated Christ University + Live Google Traffic):** ![Campus Overview](snapshots/02_campus_overview.png)
3. **Campus Mobility Digital Twin:** ![Digital Twin](snapshots/03_digital_twin.png)
4. **Student Navigation Input & Output (Balanced Route Avoiding Blocked R05: 1300.4 m):** ![Student Navigation](snapshots/04_student_navigation.png)
5. **Predictive Mobility Input & Output (Overcrowded 105.7% / 232.4 peds):** ![Predictive Mobility](snapshots/05_predictive_mobility.png)
6. **Explainable AI SHAP Workspace:** ![Explainable AI SHAP](snapshots/06_explainable_ai_shap.png)
7. **Campus Scenario Lab (College Fest Simulation):** ![Scenario Lab](snapshots/07_scenario_lab.png)
8. **Analytics & Model Evaluation Confusion Matrices:** ![Analytics](snapshots/08_analytics_evaluation.png) ![Model Evaluation](snapshots/09_model_evaluation_report.png)

Automated verification: `.venv/bin/pytest -v` -> **14 passed in 18.00s**.

---

## 7. Links of the Post (Submission Section)

- **GitHub Repository URL:** `[INSERT YOUR GITHUB REPOSITORY LINK HERE]`
- **LinkedIn Showcase Post URL:** `[INSERT YOUR LINKEDIN POST LINK HERE]`
- **Local Application Entry:** `http://127.0.0.1:5050` (Demo Admin: `admin` / `greenroute123`)

---

## 8. Conclusion & Future Scope

GreenRoute AI proves that schedule-aware machine learning, SHAP explainability, and multi-objective graph routing can transform university campus movement into an SDG 11-aligned sustainable, step-free mobility network without IoT sensors. Future work includes live institutional timetable API feeds and real GTFS campus shuttle telemetry.
