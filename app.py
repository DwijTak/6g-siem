import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="6G_L1_SIEM // CONSOLE", layout="wide")

st.markdown(
    """
    <style>
    /* Global razor-sharp edges, zero curves, zero shadows, zero color */
    *, *::before, *::after {
        border-radius: 0px !important;
        box-shadow: none !important;
        outline: none !important;
        font-family: "JetBrains Mono", "Fira Code", "Courier New", monospace !important;
    }
    html, body, .stApp {
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #000000 !important;
        border-right: 1px solid #444444 !important;
    }
    /* Metric boxes */
    div[data-testid="stMetric"] {
        background-color: #000000 !important;
        border: 1px solid #444444 !important;
        padding: 10px 14px !important;
    }
    div[data-testid="stMetric"] label {
        color: #888888 !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.08em !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.15rem !important;
    }
    /* Inputs, dropdowns, buttons */
    .stButton > button,
    .stSelectbox > div > div,
    .stNumberInput input,
    div[data-baseweb="select"] > div,
    div[data-baseweb="popover"] *,
    ul[role="listbox"] {
        border: 1px solid #666666 !important;
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    /* Kill Streamlit red slider track, fill, value text, and thumb */
    div[data-baseweb="slider"] > div > div > div {
        background-color: #333333 !important;
        height: 2px !important;
    }
    div[data-baseweb="slider"] > div > div > div > div {
        background-color: #ffffff !important;
        height: 2px !important;
    }
    div[data-baseweb="slider"] [role="slider"] {
        background-color: #ffffff !important;
        border: 1px solid #000000 !important;
        width: 10px !important;
        height: 16px !important;
    }
    div[data-testid="stTickBarMin"],
    div[data-testid="stTickBarMax"],
    div[data-testid="stThumbValue"] {
        color: #ffffff !important;
    }
    /* Tight border on plots & code blocks */
    div[data-testid="stImage"],
    div[data-testid="stPyplot"],
    pre, code {
        border: 1px solid #444444 !important;
        background-color: #000000 !important;
        color: #ffffff !important;
    }
    hr {
        border: none;
        border-top: 1px solid #444444;
        margin: 0.75rem 0;
    }
    #MainMenu, footer, header { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Header ---
st.markdown("**`6G_L1_SIEM :: OFDM_DETECTOR_V1.0`** &nbsp; | &nbsp; `GRID: 14x128` &nbsp; | &nbsp; `MOD: 16-QAM` &nbsp; | &nbsp; `SCS: 30kHz`")
st.markdown("---")

# --- Sidebar Controls ---
st.sidebar.markdown("**`[ TX / CHANNEL PARAMS ]`**")
attack_type = st.sidebar.selectbox(
    "ATTACK_VECTOR",
    ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"],
)
snr_db = st.sidebar.slider("SNR (Eb/N0 dB)", 0, 16, 10)
jsr_db = st.sidebar.slider("JSR (dB)", 0, 18, 10)
nb_width = st.sidebar.slider("NB_WIDTH (subcarriers)", 4, 32, 16)
seed = st.sidebar.number_input("RNG_SEED", value=42, step=1)

# --- Simulate 14x128 OFDM Power Grid ---
rng = np.random.default_rng(int(seed))
n_sym, n_sc = 14, 128
pilot_syms = [2, 11]

noise_var = 10 ** (-snr_db / 10.0)
jam_power = 10 ** (jsr_db / 10.0)
grid = 1.0 + rng.normal(0, np.sqrt(noise_var), size=(n_sym, n_sc))
grid = np.clip(grid, 0.05, None)

nb_start = None
if attack_type == "BARRAGE":
    grid += rng.exponential(scale=jam_power * 0.4, size=(n_sym, n_sc))
elif attack_type == "PILOT":
    grid[pilot_syms, :] += rng.exponential(scale=jam_power * 0.8, size=(len(pilot_syms), n_sc))
elif attack_type == "NARROWBAND":
    nb_start = int(rng.integers(10, n_sc - nb_width - 10))
    grid[:, nb_start : nb_start + nb_width] += rng.exponential(
        scale=jam_power, size=(n_sym, nb_width)
    )

# --- Blind SIEM Detector ---
sc_power = grid.mean(axis=0)
median_sc = float(np.median(sc_power))
threshold = 3.0 * median_sc
jammed_lanes = np.where(sc_power > threshold)[0]

data_mask = np.ones(n_sym, dtype=bool)
data_mask[pilot_syms] = False
pilot_power = float(grid[pilot_syms, :].mean())
data_power = float(grid[data_mask, :].mean())
global_mean = float(grid.mean())
p_d_ratio = pilot_power / data_power

if p_d_ratio > 2.2:
    detected = "PILOT"
    action = "FLAG_CHANNEL_EST"
elif len(jammed_lanes) >= 3:
    detected = "NARROWBAND"
    action = f"NARROWBAND_ALERT ({len(jammed_lanes)} sc)"
elif global_mean > 1.8:
    detected = "BARRAGE"
    action = "WIDEBAND_ALERT"
else:
    detected = "CLEAN"
    action = "PASS"

match_status = "MATCH" if detected == attack_type else "MISS"

# --- Raw Telemetry Strip ---
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("TX_INJECT", attack_type)
c2.metric("RX_DETECT", detected)
c3.metric("ACTION", action)
c4.metric("PILOT/DATA", f"{p_d_ratio:.2f}x")
c5.metric("GLOBAL_PWR", f"{global_mean:.2f}")

# --- Black & White Matplotlib Plots ---
plt.rcParams.update({
    "font.family": "monospace",
    "text.color": "#ffffff",
    "axes.labelcolor": "#cccccc",
    "axes.edgecolor": "#666666",
    "xtick.color": "#aaaaaa",
    "ytick.color": "#aaaaaa",
    "figure.facecolor": "#000000",
    "axes.facecolor": "#000000",
})

col_left, col_right = st.columns(2)

with col_left:
    st.markdown("**`[ 01 ] RESOURCE_GRID_PWR (14 x 128)`**")
    fig1, ax1 = plt.subplots(figsize=(6.4, 3.8))
    im = ax1.imshow(grid, aspect="auto", origin="lower", cmap="gray")
    ax1.set_xlabel("SUBCARRIER_IDX [0..127]")
    ax1.set_ylabel("OFDM_SYM [0..13]")
    for p in pilot_syms:
        ax1.axhline(p, color="#ffffff", linestyle=":", linewidth=0.8, alpha=0.85)
    cbar = plt.colorbar(im, ax=ax1)
    cbar.outline.set_edgecolor("#666666")
    cbar.set_label("NORM_PWR", color="#cccccc")
    cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#aaaaaa")
    fig1.tight_layout()
    st.pyplot(fig1)

with col_right:
    st.markdown("**`[ 02 ] SUBCARRIER_PWR vs 3x_MEDIAN`**")
    fig2, ax2 = plt.subplots(figsize=(6.4, 3.8))
    ax2.plot(sc_power, color="#ffffff", linewidth=1.0, label="SC_MEAN_PWR")
    ax2.axhline(threshold, color="#888888", linestyle="--", linewidth=1.0, label=f"THR={threshold:.2f}")
    if len(jammed_lanes) > 0:
        ax2.scatter(
            jammed_lanes,
            sc_power[jammed_lanes],
            color="#ffffff",
            facecolor="none",
            marker="s",
            s=28,
            linewidths=1.0,
            zorder=5,
            label=f"FLAGGED ({len(jammed_lanes)})",
        )
    ax2.grid(color="#222222", linewidth=0.6)
    ax2.set_xlabel("SUBCARRIER_IDX [0..127]")
    ax2.set_ylabel("MEAN_PWR")
    ax2.legend(facecolor="#000000", edgecolor="#666666", fontsize=7.5)
    fig2.tight_layout()
    st.pyplot(fig2)

# --- Raw SIEM Event Log ---
st.markdown("**`[ 03 ] EVENT_LOG`**")
lanes_str = str(jammed_lanes.tolist()[:12]) + ("..." if len(jammed_lanes) > 12 else "")
st.code(
    f"SEED={int(seed):04d} | TX={attack_type:<10} | RX={detected:<10} | VERDICT={match_status}\n"
    f"SNR={snr_db:02d}dB | JSR={jsr_db:02d}dB | GLOBAL={global_mean:.3f} | MEDIAN={median_sc:.3f} | THR={threshold:.3f}\n"
    f"PILOT_PWR={pilot_power:.3f} | DATA_PWR={data_power:.3f} | P/D_RATIO={p_d_ratio:.3f}x\n"
    f"ACTION={action} | FLAGGED_SC_COUNT={len(jammed_lanes)} | FLAGGED_IDX={lanes_str}",
    language="text",
)
