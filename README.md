# 🛰️ AI-Driven Dynamic SATCOM Resource Allocation

A Streamlit simulation of a modern satellite communications network operations
center — combining **AI traffic forecasting** with **dynamic, optimization-based
bandwidth allocation**, plus injectable real-world operational scenarios.

This mirrors how commercial demand-based dynamic resource allocation (DRA) /
beam-hopping systems on modern GEO-HTS and LEO constellations actually work:
predict beam-level demand → re-optimize capacity distribution every
scheduling epoch → keep serving through weather, interference, and handovers.

## Features

- **Multi-beam constellation model** — configurable number of spot beams, each
  with a region, traffic-priority class (Emergency/Govt, Maritime/Aero,
  Enterprise, Consumer Broadband), ITU-R rain climate zone, and realistic
  diurnal + weekly + trend + noise traffic generation.
- **AI Traffic Prediction** — per-beam Gradient Boosted Regression Trees
  (scikit-learn) trained on engineered temporal features (cyclic hour-of-day,
  day-of-week, autoregressive lags, rolling stats), benchmarked against a
  naive seasonal baseline.
- **Dynamic Resource Allocation** — four selectable strategies:
    - Equal Split (naive baseline)
    - Proportional Fair
    - Priority-Weighted
    - **AI-Optimized (LP)** — linear program (SciPy/HiGHS) that maximizes
      priority-weighted served traffic under a total capacity budget with
      minimum per-beam guarantees (no beam is fully starved)
- **Operational scenarios**, each with a real physical/operational model:
    - Rain Fade (Weather) — ITU-R-style rain-zone attenuation
    - Demand Surge (Event/Disaster)
    - Beam Handover (LEO Pass)
    - RF Interference / Jamming
    - Emergency Override
- **Live dashboard** — beam coverage map, demand vs. allocation charts,
  priority mix, KPI trends (utilization, Jain's fairness index, estimated
  latency, estimated packet loss), full simulation log + CSV export.

## Project Structure

```
satcom_project/
├── app.py                       # Streamlit application (UI + simulation loop)
├── satcom_core/
│   ├── traffic_simulator.py     # Beam config, synthetic traffic, scenario models
│   ├── predictor.py             # AI/ML traffic forecasting
│   └── allocator.py             # Allocation algorithms + KPI metrics
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
cd satcom_project
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

## How to use it

1. In the sidebar, optionally rebuild the constellation (change beam count/seed).
2. Set total satellite capacity and pick an allocation algorithm.
3. Pick a scenario (or leave "Normal Operations") and tune its parameters.
4. Click **▶ Step +1h** a few times, or **⏩ Run N steps** to fast-forward.
5. Click **🧠 Train / Retrain AI predictor** once you have a few days of
   history — this trains the forecasting models used by the AI-Optimized
   allocator and unlocks the **AI Traffic Prediction** tab.
6. Explore the tabs: Live Dashboard, AI Traffic Prediction, Resource
   Allocation (compare all 4 methods side-by-side), Scenario Impact, and
   Analytics & History (trend charts + CSV export).

## Notes on realism

This is a simulation for demonstration/education. Traffic, rain attenuation,
latency, and packet-loss models are simplified analytical approximations
(Shannon-derived capacity, ITU-R-style rain zones, M/M/1-style queueing) —
not calibrated to any specific real satellite system. The architecture
(forecast → re-optimize allocation → serve, with a priority-aware LP) is,
however, structurally the same pattern used in real DRA/beam-hopping
resource managers.