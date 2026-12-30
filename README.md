# 6G-WIDS — Wireless Intrusion Detection System

A simulation-based research prototype for physical-layer RF jamming detection on a single-link OFDM system (`14 × 128` resource grid generated via **NVIDIA Sionna 2.x**).

> **Scope note:** All results are generated from controlled OFDM simulations—not live wireless or SDR captures.

## Key Features
- **Sionna OFDM Simulator (`simulation/`):** Supports `AWGN`, `RAYLEIGH`, and `RICIAN` fading channels with four traffic classes (`CLEAN`, `BARRAGE`, `PILOT`, `NARROWBAND`), deterministic seeding (`torch` + `sionna_config.seed`), and two channel modes:
  - `baseline`: `y(t) = h_s(t)x(t) + n(t) + j(t)`
  - `independent_channel`: `y(t) = h_s(t)x(t) + h_j(t)j(t) + n(t)`
- **CSI-Free Detection (`detection/`):** Extracts 7 power-domain features (no ground truth, SNR, or JSR passed to detectors) and compares:
  - **Rule-Based Baseline (`RULE_BASED`):** Configurable threshold detector (`confidence=None`).
  - **Random Forest (`RANDOM_FOREST`):** Trained with Gini and permutation feature importance plus a reproducibility sidecar (`models/random_forest_model/rf_wids_meta.json`).
- **Evaluation (`evaluation/`):** Per-class precision/recall/F1, unseen-SNR generalisation (`-5 dB`, `+25 dB`), JSR sweep measuring **both TPR and FPR**, and `compare_detectors()`.
- **4-Tab Streamlit Dashboard (`dashboard/app.py`):** **A. Simulation**, **B. Detection**, **C. Performance**, and **D. Event Management** (SQLite persistence).

## Verified Snapshot Results
- **Held-out 80/20 split (`1500` frames, `seed=42`):** `89.00%` accuracy (`pilot_data_ratio` top feature: `0.320` Gini / `0.293 ± 0.016` permutation).
- **Channel benchmark (`seed=123`, `SNR=10 dB`, `JSR=-5..15 dB`):**
  - **AWGN:** Rule `75.0%` (`0.0%` FPR) vs. RF `95.5%` (`0.0%` FPR)
  - **Rayleigh:** Rule `75.0%` (`0.0%` FPR) vs. RF `91.0%` (`14.0%` FPR)
  - **Rician:** Rule `75.0%` (`0.0%` FPR) vs. RF `89.0%` (`16.0%` FPR)

Full tables and analysis are in [`docs/RESULTS.md`](docs/RESULTS.md).

## Documentation & Config
- [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) — Attacker/defender profile, assumptions, and explicit limitations
- [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) — Architecture, signal models, and feature pipeline
- [`docs/RESULTS.md`](docs/RESULTS.md) — Verified benchmarks, feature importances, and JSR/SNR sweeps
- [`configs/default_experiment.json`](configs/default_experiment.json) — Default simulation, training, and rule-threshold parameters
- [`requirements-lock.txt`](requirements-lock.txt) — Exact pinned Python environment versions

## Quickstart
- Install pinned dependencies: `pip install -r requirements-lock.txt`
- Train Random Forest and save model + metadata: `python -m detection.ml_detector`
- Run CLI benchmark (channels, unseen SNR, JSR sweep with FPR): `python -m evaluation.benchmark`
- Run test suite (22/22 passing): `pytest -v`
- Launch 4-tab dashboard: `streamlit run dashboard/app.py`
