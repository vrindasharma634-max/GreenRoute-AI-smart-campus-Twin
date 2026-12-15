# GreenRoute AI — GitHub & LinkedIn Post Drafts (Copy & Publish)

## 1. LinkedIn Post Draft (Ready to Publish)

**Post Text:**

> Excited to share my MCA academic project: **GreenRoute AI — Smart Campus Mobility Digital Twin & Explainable AI Platform**, aligned with **UN SDG 11 (Sustainable Cities & Communities — Target 11.2: Safe, Accessible & Sustainable Transport)**!
>
> Campus congestion doesn't behave like city highways — thousands of students move simultaneously between lecture halls within 10-minute bell windows, creating crowd bottlenecks, accessibility hurdles, parking overflow, and pedestrian-vehicle conflict zones.
>
> **What I built (100% Web-Based, Zero IoT Hardware Required):**
> - **Interactive Campus Digital Twin:** Live Google Maps TrafficLayer + OpenStreetMap Leaflet engine with dynamic campus geolocation search.
> - **Schedule-Aware Multi-Horizon ML (5/15/30 min):** XGBoost & Random Forest models (`96.49%` crowd accuracy, `R² = 0.9955` demand forecast, `91.50%` safety risk accuracy, Isolation Forest `0.9582` anomaly ROC-AUC).
> - **Genuine Explainable AI (SHAP TreeExplainer):** Visual local & global feature attributions showing *why* congestion or safety risk spiked.
> - **Accessibility-Aware Student Navigation:** Dijkstra & A* routing supporting Fastest, Safer, Less Crowded, Balanced, and Step-Free / Ramp-Only paths with live blocked-corridor avoidance.
> - **Campus Scenario Lab, Events, Disruptions & Smart Parking:** End-to-end decision support built with Python, Flask, SQLite, Scikit-learn, XGBoost, SHAP & Chart.js.
>
> GitHub Repository: `[PASTE YOUR GITHUB LINK HERE]`
> *(Simulated deterministic dataset disclosed for academic validation; 14/14 automated tests passing.)*
>
> #SDG11 #SmartCampus #ExplainableAI #SHAP #MachineLearning #XGBoost #DigitalTwin #SustainableMobility #Python #Flask #MCAProject

---

## 2. GitHub Repository Setup Commands & Description

**Suggested GitHub Repo Description:**
> UN SDG-11 aligned Smart Campus Mobility Digital Twin & Explainable AI Platform (Flask, XGBoost, Random Forest, Isolation Forest, SHAP, Dijkstra/A*, Google Maps & Leaflet)

**Quick Commands to Push from `/Users/vrindasharma/Desktop/ml 2.o`:**
```bash
git init
git add .
git commit -m "Add GreenRoute AI Smart Campus Digital Twin & SDG-11 Project Report"
# Create a repo on github.com named GreenRoute-AI, then run:
git remote add origin https://github.com/<YOUR-USERNAME>/GreenRoute-AI.git
git branch -M main
git push -u origin main
```

*(Note: `.env`, `.venv/`, `__pycache__/`, and `instance/database/*.db` are already excluded in `.gitignore` so your API key stays safe!)*
