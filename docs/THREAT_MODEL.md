# Threat Model — 6G-WIDS

## 1. Scope
6G-WIDS is a **simulation-based research prototype** studying physical-layer RF jamming detection on a single-link OFDM system (`14 × 128` resource grid generated via NVIDIA Sionna 2.x). It is **not** a deployed 6G network or a comprehensive 6G security solution.

## 2. Attacker Profile
- **Who:** A malicious wireless transmitter operating within radio range of the legitimate receiver.
- **Goal:** Disrupt, degrade, or deny legitimate OFDM wireless communication at the physical layer.

### Attacker Capabilities
- Transmitting interfering RF energy across the OFDM time-frequency grid.
- Varying jamming strength (`JSR` tested from `-5 dB` to `+15 dB`).
- Targeting different regions of the resource grid:
  - **Barrage jamming:** Spreading interference across all OFDM symbols and subcarriers.
  - **Pilot jamming:** Targeting known pilot symbol indices (symbols `2` and `11`) to disrupt channel estimation.
  - **Narrowband jamming:** Concentrating interference onto a contiguous block of subcarriers (`nb_start`, `nb_width`).
- Changing attack configurations between frames.

## 3. Defender Profile
- **Who:** The legitimate OFDM receiver monitoring incoming frames.
- **Capabilities:**
  - Receives complex OFDM resource grids (`y = h_s·x + h_j·j + n` in `independent_channel` mode, or `y = h_s·x + n + j` in `baseline` mode).
  - Extracts **7 CSI-free power-domain features** without access to ground-truth labels, SNR, or JSR.
  - Classifies each frame as `CLEAN`, `BARRAGE`, `PILOT`, or `NARROWBAND` using:
    1. A configurable **Rule-Based** threshold detector (`RULE_BASED`).
    2. A **Random Forest** classifier (`RANDOM_FOREST`) trained on simulated frames.
  - Logs detected intrusions, severities, and timestamps to SQLite for analyst review.

## 4. Assumptions
- Pilot symbol indices (`2`, `11`) are fixed and known to both the receiver and the pilot jammer.
- Channel fading elements are independent across time-frequency grid positions.
- Signal power is normalized relative to the configured `SNR` and `JSR`.

## 5. What This Project Protects Against
- Simulated single-link OFDM **barrage**, **pilot**, and **narrowband** jamming within moderate-to-high SNR regimes (`0..25 dB` SNR).

## 6. Explicit Limitations (Out of Scope)
- **No live wireless monitoring:** Does not ingest real-time SDR/IQ streams or hardware RF captures.
- **No guarantee on unseen attacks:** Cannot reliably classify novel jamming waveforms (e.g., reactive, sweeping, or protocol-aware spoofing) outside the 4 modeled classes.
- **No attacker identification:** Detects jamming presence and type, not transmitter location, identity, or hardware fingerprint.
- **Noise vs. jamming confusion at low SNR:** At `-5 dB` SNR, thermal/background noise power exceeds signal power and mimics barrage jamming, causing `100.0%` false positives with power-only features.
- **Legitimate interference vs. malicious jamming:** Cannot distinguish accidental co-channel interference from intentional malicious jamming.
