# Methodology — 6G-WIDS

## 1. Architecture
6G-WIDS uses a 3-layer pipeline so signal generation, detection, and visualization stay cleanly separated:
1. Simulation (`simulation/`): Generates `14 x 128` OFDM resource grids using NVIDIA Sionna 2.x, applies `AWGN`, `RAYLEIGH`, or `RICIAN` fading, and injects `CLEAN`, `BARRAGE`, `PILOT`, or `NARROWBAND` jamming.
2. Detection (`detection/`): Extracts 7 CSI-free power-domain features in a fixed order (`FEATURE_NAMES`) and runs either `RuleBasedDetector` or `RandomForestDetector`.
3. Evaluation, Storage & UI (`evaluation/`, `database/`, `dashboard/`): Computes binary/multiclass metrics, logs events to SQLite, and presents a 4-section Streamlit dashboard.

## 2. Signal Models
- Baseline mode (`mode="baseline"`): Jamming is added after the legitimate channel: `y(t) = h_s(t) * x(t) + n(t) + j(t)`
- Independent jammer channel mode (`mode="independent_channel"`): The jammer passes through its own independently sampled channel before combining at the receiver (with `snr_db=100.0` on the jammer branch so background noise `n(t)` is not double-counted): `y(t) = h_s(t) * x(t) + h_j(t) * j(t) + n(t)`

## 3. Feature Extraction (CSI-Free)
All 7 inputs are computed solely from the received power grid `|y|^2`. Ground-truth labels, SNR, and JSR are never passed to either detector.

## 4. Detection Methods
- Rule-Based Baseline (`RULE_BASED`): Uses three configurable thresholds (`pilot_thr=2.2`, `global_thr=1.8`, `min_flagged_ratio=0.03`). Reports `confidence=None` instead of fabricating probabilities.
- Random Forest (`RANDOM_FOREST`): Trained with `n_estimators=100`, `max_depth=10`, `random_state=42` on a stratified 80/20 split (`1200` train / `300` test). Confidence is reported as tree vote agreement (`predict_proba`).

## 5. Reproducibility Commands
- Train Random Forest and save `rf_wids.joblib` + `rf_wids_meta.json`: `python -m detection.ml_detector`
- Run full benchmark (channels, unseen SNR, JSR sweep with FPR): `python -m evaluation.benchmark`
- Run automated test suite: `pytest -v`
- Launch dashboard: `streamlit run dashboard/app.py`
