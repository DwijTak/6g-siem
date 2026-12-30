# 6G-WIDS — Simulation-Based OFDM Wireless Intrusion Detection System

An interactive research prototype exploring **OFDM physical-layer RF jamming detection** using **NVIDIA Sionna**, **PyTorch**, **Scikit-learn (Random Forest)**, **SQLite**, and **Streamlit**.

> **Scope note:** This is not a live 6G network or a 6G standard implementation. It simulates a single-link OFDM physical layer across AWGN, Rayleigh, and Rician fading channels to study jamming detection techniques relevant to next-generation wireless security.

## Key Features

- **3-Layer Architecture:** Clean separation between **Simulation** (`simulation/`), **Detection** (`detection/`), and **Frontend / Storage** (`dashboard/app.py`, `database/`).
- **Attack Scenarios:** `CLEAN`, `BARRAGE`, `PILOT` (symbols 2 and 11), and `NARROWBAND` (contiguous subcarrier spike).
- **Channel Models:** `AWGN`, `RAYLEIGH` (non-LoS), and `RICIAN` (LoS + scatter, K = 6 dB).
- **CSI-Free Power-Domain Features:** Extracts 7 observable power features from each 14x128 OFDM resource grid without accessing ground-truth labels, SNR, or JSR.
- **Dual Detectors:**
  - **Rule-Based Baseline** (configurable thresholds, ultra-low latency, no fabricated confidence).
  - **Random Forest Classifier** (trained on `SNR = 0..20 dB`, `JSR = -5..15 dB` across all three channels; confidence reported as tree vote agreement).
- **Honest Streamlit Dashboard:** Single-frame simulation heatmap, subcarrier spike plot, visible separation of ground truth vs. detector output, benchmark runner, and SQLite intrusion event log with status tracking (`NEW` -> `ACKNOWLEDGED` -> `RESOLVED`).

## Verified Benchmark Results

Evaluated via `python -m evaluation.benchmark` on **200 frames per channel** (`SNR = 10 dB`, `JSR = -5..15 dB`, `seed = 123`):

| Channel | Detector | Binary Acc | Binary F1 | FPR | Multiclass Acc | Classifier Latency |
|---|---|---|---|---|---|---|
| **AWGN** | Rule-Based | 75.0% | 80.0% | 0.0% | 75.0% | 0.0003 ms |
| **AWGN** | Random Forest | 96.5% | 97.6% | 0.0% | 95.0% | 45.00 ms |
| **RAYLEIGH** | Rule-Based | 75.0% | 80.0% | 0.0% | 75.0% | 0.0003 ms |
| **RAYLEIGH** | Random Forest | 95.5% | 97.0% | 8.0% | 93.5% | 42.35 ms |
| **RICIAN** | Rule-Based | 75.5% | 80.5% | 0.0% | 75.5% | 0.0004 ms |
| **RICIAN** | Random Forest | 91.0% | 93.8% | 10.0% | 90.5% | 40.69 ms |

### Random Forest Per-Class F1 Breakdown

| Channel | Macro F1 | `CLEAN` | `BARRAGE` | `PILOT` | `NARROWBAND` |
|---|---|---|---|---|---|
| **AWGN** | 95.0% | 93.5% | 94.7% | 100.0% | 91.8% |
| **RAYLEIGH** | 93.5% | 91.1% | 96.9% | 97.0% | 89.1% |
| **RICIAN** | 90.7% | 83.3% | 93.6% | 100.0% | 85.7% |

### Unseen-SNR Generalisation (Rayleigh, outside `0..20 dB` training range)

| SNR | Rule-Based MultiAcc (FPR) | Random Forest MultiAcc (FPR) |
|---|---|---|
| **-5 dB** | 45.0% (100.0% FPR) | 51.9% (100.0% FPR) |
| **+25 dB** | 76.2% (0.0% FPR) | 86.9% (5.0% FPR) |

### JSR Sweep — Weak Jamming Sensitivity (Rayleigh, `SNR = 10 dB`)

| JSR (dB) | Rule-Based TPR | Random Forest TPR |
|---|---|---|
| **-5 dB** | 0.0% | 83.3% |
| **0 dB** | 33.3% | 98.3% |
| **+5 dB** | 100.0% | 100.0% |
| **+10 dB** | 100.0% | 100.0% |
| **+15 dB** | 100.0% | 100.0% |

## Project Structure

- `simulation/` — Sionna OFDM generator, AWGN/Rayleigh/Rician channels, jamming injector
- `detection/` — 7-feature extractor, `RuleBasedDetector`, `RandomForestDetector`
- `evaluation/` — Binary/multiclass metrics and CLI benchmark suite
- `database/` — SQLite event logging and status updates
- `dashboard/` — Streamlit UI (Simulation, Evaluation, Event Management)
- `models/` — Saved Random Forest model (`rf_wids.joblib`)
- `tests/` — 17 unit tests (simulation, detection, storage)

## How to Use

1. **Setup Environment:**
   `git clone https://github.com/DwijTak/6g-wids.git && cd 6g-wids && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. **Train the Random Forest Model (if `rf_wids.joblib` is missing):**
   `python -m detection.ml_detector`
3. **Run the CLI Benchmark:**
   `python -m evaluation.benchmark`
4. **Run All 17 Unit Tests:**
   `pytest -v`
5. **Launch the Streamlit Dashboard:**
   `streamlit run dashboard/app.py`
   - **Simulation & Detection tab:** Pick a channel, attack type, SNR, and JSR, choose `RULE_BASED` or `RANDOM_FOREST`, and click **Simulate & Analyze Frame** to inspect the OFDM power heatmap, subcarrier spike plot, and CSI-free feature inputs.
   - **Performance Evaluation tab:** Run a fresh 200-frame benchmark on any channel to view the confusion matrix and JSR sweep curve.
   - **Event Management tab:** Filter logged intrusions in SQLite and update their status (`NEW` -> `ACKNOWLEDGED` -> `RESOLVED`).

## Known Limitations

- **Low-SNR noise confusion (`-5 dB`):** Both detectors rely solely on power-domain statistics. When background noise power exceeds signal power, noise mimics `BARRAGE` jamming and triggers `100.0%` false positives.
- **Independent fading elements:** Rayleigh and Rician channels apply independent per-element fading rather than correlated multipath delay profiles, which can differ from real outdoor propagation.
- **Single-frame simulation only:** The dashboard processes one simulated frame at a time and does not ingest live SDR/RF streams or real 6G hardware data.
- **Rule-Based blind spot at weak JSR:** At `-5 dB` JSR on Rayleigh, the rule-based baseline detects `0.0%` of attacks (vs. `83.3%` for Random Forest), though it maintains `0.0%` FPR at normal SNR.

## Future Implementation

- **Unseen-channel generalisation:** Train exclusively on `AWGN` and evaluate on `RAYLEIGH` / `RICIAN` to measure true cross-channel robustness.
- **Spectral & phase-aware features:** Add cyclostationary, kurtosis, or phase-domain features (or a lightweight 1D/2D CNN on the raw spectrogram) to eliminate the `-5 dB` SNR noise-jamming confusion.
- **Correlated multipath channels:** Upgrade from independent per-element fading to realistic time-frequency correlated channel models (e.g., Sionna TDL/CDL profiles).
- **Streaming / SDR integration:** Extend the pipeline from single-frame simulation to continuous sliding-window detection on live IQ captures or software-defined radio (SDR) feeds.
- **Automated mitigation hints:** Recommend adaptive responses (e.g., pilot hopping or subcarrier nulling) alongside event logging when sustained jamming is detected.
