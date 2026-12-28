import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from siem_pipeline import ATTACK_TYPES, PILOT_INDICES, SionnaSIEMEngine
from storage import clear_events, fetch_events, get_db_summary, init_db, log_event

st.set_page_config(page_title="6G L1 Jamming Detector", layout="wide")
init_db()


@st.cache_resource
def load_engine() -> SionnaSIEMEngine:
    return SionnaSIEMEngine()


engine = load_engine()

st.title("6G Layer-1 Jamming Detector")
st.caption(
    f"NVIDIA Sionna (16-QAM OFDM, 14×128, 30 kHz SCS)  ·  "
    f"Device: {engine.device}  ·  Store: SQLite (siem_events.db)"
)

# --- Sidebar Controls ---
st.sidebar.header("Simulation")
attack_type = st.sidebar.selectbox("Injected Attack", ATTACK_TYPES)
snr_db = st.sidebar.slider("SNR (dB)", 0.0, 20.0, 10.0, 0.5)
jsr_db = st.sidebar.slider("JSR (dB)", 0.0, 20.0, 10.0, 0.5)
nb_width = st.sidebar.slider("Narrowband Width (subcarriers)", 4, 32, 16)
seed = st.sidebar.number_input("Seed", value=42, step=1)

st.sidebar.divider()
st.sidebar.header("Detection Thresholds")
spike_mult = st.sidebar.slider("Narrowband Spike (× Median)", 1.5, 5.0, 3.0, 0.1)
pilot_thr = st.sidebar.slider("Pilot / Data Ratio", 1.2, 4.0, 2.2, 0.1)
global_thr = st.sidebar.slider("Barrage Global Power", 1.2, 3.5, 1.8, 0.1)

# --- Run Real Sionna Forward Pass ---
res = engine.generate_and_detect(
    attack_type=attack_type,
    snr_db=snr_db,
    jsr_db=jsr_db,
    nb_width=nb_width,
    seed=int(seed),
    spike_mult=spike_mult,
    pilot_thr=pilot_thr,
    global_thr=global_thr,
)

# --- Top Metrics ---
is_match = res["ground_truth"] == res["detected"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Injected", res["ground_truth"])
c2.metric("Detected", res["detected"], delta="Match" if is_match else "Mismatch")
c3.metric("Pilot / Data Ratio", f"{res['pilot_data_ratio']:.2f}")
c4.metric("Global Power", f"{res['global_pwr']:.2f}")
c5.metric("Flagged Subcarriers", f"{len(res['flagged_lanes'])} / 128")

# --- Graphs ---
g1, g2 = st.columns(2)

with g1:
    st.subheader("OFDM Power Grid (14 × 128)")
    fig1, ax1 = plt.subplots(figsize=(6.4, 3.6))
    im = ax1.imshow(res["power_grid"], aspect="auto", origin="lower", cmap="inferno")
    for p in PILOT_INDICES:
        ax1.axhline(p, color="#ffffff", linestyle="--", linewidth=0.8, alpha=0.85)
    ax1.set_xlabel("Subcarrier Index (0–127)")
    ax1.set_ylabel("OFDM Symbol (0–13)")
    cbar = plt.colorbar(im, ax=ax1)
    cbar.set_label("Power |y|²")
    fig1.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

with g2:
    st.subheader("Mean Power per Subcarrier")
    fig2, ax2 = plt.subplots(figsize=(6.4, 3.6))
    ax2.plot(res["sc_power"], color="#1f77b4", linewidth=1.2, label="Mean Power")
    ax2.axhline(
        res["threshold"],
        color="#d62728",
        linestyle="--",
        linewidth=1.1,
        label=f"Threshold ({spike_mult:.1f}× median)",
    )
    if res["flagged_lanes"]:
        lanes = res["flagged_lanes"]
        ax2.scatter(
            lanes,
            res["sc_power"][lanes],
            color="#d62728",
            s=18,
            zorder=5,
            label=f"Flagged ({len(lanes)})",
        )
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("Subcarrier Index (0–127)")
    ax2.set_ylabel("Mean Power")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8, frameon=False)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

# --- Actions ---
st.divider()
a1, a2, a3, _ = st.columns([1.2, 1.5, 1.0, 2.3])
with a1:
    if st.button("Log Current Event"):
        log_event(res)
        st.success("Logged to siem_events.db")
with a2:
    if st.button("Run 100-Frame Benchmark"):
        with st.spinner("Running batched Sionna benchmark..."):
            st.session_state["bench"] = engine.run_benchmark(
                frames_per_class=25,
                snr_db=snr_db,
                jsr_db=jsr_db,
                nb_width=nb_width,
                seed=int(seed),
                spike_mult=spike_mult,
                pilot_thr=pilot_thr,
                global_thr=global_thr,
            )
with a3:
    if st.button("Clear Logs"):
        clear_events()
        st.rerun()

if "bench" in st.session_state:
    b = st.session_state["bench"]
    st.subheader("100-Frame Benchmark (25 per class)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{b['accuracy']:.1f}%")
    m2.metric("Detection Rate (TPR)", f"{b['tpr']:.1f}%")
    m3.metric("False-Positive Rate", f"{b['fpr']:.1f}%")
    m4.metric("TP / FP / TN / FN", f"{b['tp']} / {b['fp']} / {b['tn']} / {b['fn']}")

# --- SQLite Event Log ---
st.subheader("Logged Events (SQLite)")
summary = get_db_summary()
if summary["total"] > 0:
    st.caption(
        f"Total logged: {summary['total']}  ·  "
        f"Matches: {summary['matches']}  ·  "
        f"Logged accuracy: {summary['accuracy']:.1f}%"
    )
    events = fetch_events(limit=100)
    df = pd.DataFrame(events)
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button(
        "Download CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="6g_siem_events.csv",
        mime="text/csv",
    )
else:
    st.info("No events logged yet. Click **Log Current Event** to save detections to SQLite.")
