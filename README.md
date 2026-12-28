# 6g-siem

Physical-layer (L1) jamming detector for 6G OFDM grids. Built with NVIDIA Sionna (PyTorch), SQLite, and Streamlit.

## What it does
- Generates 16-QAM OFDM resource grids (`14 symbols x 128 subcarriers`, `30 kHz` SCS, Kronecker pilots on symbols `2` and `11`) through an AWGN channel using Sionna.
- Injects three jamming types onto the complex tensor:
  - `BARRAGE` — wideband noise across the whole grid
  - `PILOT` — targeted noise on pilot symbols `2` and `11`
  - `NARROWBAND` — noise burst across a slice of subcarriers
- Classifies frames blindly using power-domain rules:
  - Pilot-to-data power ratio (`PILOT`)
  - Per-subcarrier `k * median` spike threshold (`NARROWBAND`)
  - Global mean power threshold (`BARRAGE`)
- Logs detections to a local SQLite database (`siem_events.db`) with CSV export.
- Runs a batched 100-frame benchmark (25 per class) on `cuda:0` or CPU.

## Files
- `siem_pipeline.py` — Sionna OFDM engine, jamming injection, detector, and CLI benchmark
- `storage.py` — SQLite logging and queries
- `app.py` — Streamlit UI with power grid heatmap, subcarrier power plot, and threshold sliders

## Setup

    python3 -m venv .venv
    source .venv/bin/activate
    pip install "sionna>=2.0" pandas streamlit matplotlib

Run the CLI benchmark:

    python siem_pipeline.py

Run the dashboard:

    streamlit run app.py --server.headless true

## Limitations
- AWGN channel only (no multipath fading yet).
- Detection only — no mitigation or channel decoding.
