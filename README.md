# 6G-WIDS: Physical-Layer Wireless Intrusion Detection System

A modular, simulation-based **6G OFDM Physical-Layer Wireless Intrusion Detection System (WIDS)** built with **NVIDIA Sionna**, **PyTorch**, **scikit-learn**, **SQLite**, and **Streamlit**.

It simulates realistic 6G wireless channels, injects physical-layer jamming attacks, extracts blind power-domain features, detects and classifies intrusions using both **Rule-Based** and **Random Forest** pipelines, logs alerts to SQLite, and visualizes everything in an interactive dashboard.

---

## Features

- **OFDM Signal Simulation (`simulation/`):** GPU-accelerated Sionna backend supporting **AWGN**, **Rayleigh**, and **Rician** fading channels.
- **Physical-Layer Attack Injection:** Generates **CLEAN** traffic alongside **BARRAGE**, **PILOT**, and **NARROWBAND** jamming attacks at configurable JSR (Jammer-to-Signal Ratio).
- **Blind Feature Extraction (`detection/`):** Extracts power-domain metrics without requiring prior channel state information.
- **Dual Detection Engines:**
  - **Rule-Based Detector** using threshold heuristics.
  - **Machine Learning Detector** (`Random Forest`, achieving `90.00%` held-out test accuracy).
- **Benchmarking & Metrics (`evaluation/`):** Reproducible binary/multiclass metrics and JSR sweep evaluations.
- **Event Logging & Workflow (`database/`):** SQLite-backed event store supporting `NEW` / `ACKNOWLEDGED` / `RESOLVED` triage states.
- **Interactive Dashboard (`dashboard/`):** 3-tab Streamlit UI for live simulation, detection monitoring, and event management.
- **Unit Test Suite (`tests/`):** 15 automated `pytest` tests covering simulation, detection, and storage.

---

## Project Structure

```text
6g-wids/
├── dashboard/
│   └── app.py                  # 3-tab Streamlit WIDS dashboard
├── database/
│   └── storage.py              # SQLite event logging & status workflow
├── detection/
│   ├── feature_extractor.py    # Blind power-domain feature extraction
│   ├── ml_detector.py          # Random Forest classifier
│   └── rule_detector.py        # Threshold-based detector
├── evaluation/
│   ├── benchmark.py            # Evaluation pipeline & JSR sweeps
│   └── metrics.py              # Binary & multiclass classification metrics
├── models/
│   └── random_forest_model/
│       └── rf_wids.joblib      # Trained Random Forest model
├── simulation/
│   ├── channel_models.py       # AWGN, Rayleigh, Rician channels
│   ├── device.py               # Compute device configuration
│   ├── jamming_injector.py     # Barrage, Pilot, Narrowband injection
│   └── signal_simulator.py     # Sionna OFDM resource grid generator
├── tests/
│   ├── test_detection.py
│   ├── test_simulation.py
│   └── test_storage.py
├── requirements.txt
└── README.md
