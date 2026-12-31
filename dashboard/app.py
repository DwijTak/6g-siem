import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from database.storage import fetch_events, init_db, log_event, update_event_status
from detection.feature_extractor import extract_features
from detection.ml_detector import CLASSES, CHANNELS, DEFAULT_META_PATH, RandomForestDetector
from detection.rule_detector import RuleBasedDetector
from evaluation.benchmark import (
    ATTACK_CLASSES,
    compare_detectors,
    evaluate_detector,
    generate_eval_samples,
    jsr_sweep,
)
from simulation.jamming_injector import PILOT_SYMBOLS
from simulation.signal_simulator import OFDMSimulator

st.set_page_config(page_title="OFDM-WIDS | Wireless Intrusion Detection", layout="wide")

# ---------------------------------------------------------------------------
# Cisco Packet Tracer Desktop Theme (CSS Only — Preserves Streamlit Icons)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      /* Apply Tahoma ONLY to text elements — DO NOT use * so icon fonts stay intact */
      .stApp, h1, h2, h3, h4, p, label, input, button, select, textarea,
      div[data-testid="stMetric"], div[data-testid="stDataFrame"],
      button[data-baseweb="tab"] span {
        font-family: "Tahoma", "Verdana", "Arial", sans-serif;
      }

      .stApp {
        background-color: #F0F0F0;
        color: #1F2937;
      }

      /* Cisco Blue top header bar */
      header[data-testid="stHeader"] {
        background-color: #049FD9;
        border-bottom: 2px solid #0279A6;
      }

      .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
      }

      /* Classic menu bar strip */
      .pt-menubar {
        background-color: #E8E8E8;
        border: 1px solid #B8B8B8;
        padding: 4px 10px;
        font-size: 12px;
        color: #111827;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
      }
      .pt-menubar-left span {
        margin-right: 16px;
        cursor: default;
        color: #111827;
      }
      .pt-menubar-title {
        color: #049FD9 !important;
        font-weight: 700;
        margin-right: 18px !important;
      }

      /* Crisp white metric cards */
      div[data-testid="stMetric"],
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #B8B8B8;
        border-radius: 2px;
        padding: 10px 12px;
      }
      div[data-testid="stMetric"] label,
      div[data-testid="stMetric"] div {
        color: #111827 !important;
      }

      /* Fix st.info / st.warning alert box contrast */
      div[data-testid="stAlert"] {
        background-color: #E9F6FC !important;
        border: 1px solid #049FD9 !important;
        border-radius: 2px !important;
        color: #0F172A !important;
      }
      div[data-testid="stAlert"] p,
      div[data-testid="stAlert"] strong {
        color: #0F172A !important;
      }

      /* Classic rectangular Packet Tracer buttons */
      div.stButton > button {
        background: linear-gradient(180deg, #FFFFFF 0%, #E6E6E6 100%);
        color: #111827;
        border: 1px solid #A6A6A6;
        border-radius: 2px;
        font-size: 12px;
        font-weight: 600;
      }
      div.stButton > button:hover {
        border-color: #049FD9;
        background: #E9F6FC;
        color: #0279A6;
      }
      div.stButton > button[kind="primary"] {
        background: #049FD9;
        border: 1px solid #0279A6;
        color: #FFFFFF;
      }
      div.stButton > button[kind="primary"]:hover {
        background: #038CC0;
        color: #FFFFFF;
      }

      /* Inspector-style tabs */
      button[data-baseweb="tab"] {
        background-color: #DCDCDC;
        border: 1px solid #B8B8B8;
        border-bottom: none;
        border-radius: 2px 2px 0 0;
        padding: 6px 14px;
        margin-right: 2px;
        color: #111827;
        font-size: 12px;
        font-weight: 600;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #FFFFFF;
        border-top: 2px solid #049FD9;
        color: #049FD9;
      }

      /* Clean bordered tables & expanders */
      div[data-testid="stDataFrame"],
      div[data-testid="stExpander"] {
        background-color: #FFFFFF;
        border: 1px solid #B8B8B8;
        border-radius: 2px;
      }

      /* Headings */
      h1 {
        color: #0F172A;
        font-size: 1.45rem;
        font-weight: 700;
        margin-bottom: 0.15rem;
      }
      h2, h3, h4 {
        color: #0369A1;
      }
    </style>
    <div class="pt-menubar">
      <div class="pt-menubar-left">
        <span class="pt-menubar-title">■ Cisco Packet Tracer — OFDM-WIDS</span>
        <span>File</span>
        <span>Edit</span>
        <span>Options</span>
        <span>Simulation</span>
        <span>Help</span>
      </div>
      <div>Logical Workspace · <b>OFDM_WIDS.pkt</b></div>
    </div>
    """,
    unsafe_allow_html=True,
)

init_db()


@st.cache_resource
def load_simulator() -> OFDMSimulator:
    return OFDMSimulator()


@st.cache_resource
def load_rf_detector() -> RandomForestDetector | None:
    det = RandomForestDetector()
    try:
        det.load()
        return det
    except FileNotFoundError:
        return None


def load_rf_metadata() -> dict | None:
    if DEFAULT_META_PATH.exists():
        try:
            return json.loads(DEFAULT_META_PATH.read_text())
        except json.JSONDecodeError:
            return None
    return None


sim = load_simulator()
rule_det = RuleBasedDetector()
rf_det = load_rf_detector()
rf_meta = load_rf_metadata()

st.title("OFDM-WIDS — Wireless Intrusion Detection System")
st.caption(
    "Simulation-based single-link OFDM physical-layer jamming detection prototype "
    "(NVIDIA Sionna · Random Forest · Rule-Based Baseline · SQLite). "
    "All results shown here are simulated, not live wireless captures."
)

if rf_det is None:
    st.warning(
        "Random Forest model not found at `models/random_forest_model/rf_wids.joblib`. "
        "Run `python -m detection.ml_detector` to train it. Only `RULE_BASED` is available right now."
    )

tab_sim, tab_det, tab_perf, tab_events = st.tabs([
    "A. Simulation",
    "B. Detection",
    "C. Performance",
    "D. Event Management",
])

# ---------------------------------------------------------------------------
# TAB A: Simulation
# ---------------------------------------------------------------------------
with tab_sim:
    col_cfg, col_vis = st.columns([1, 2.2])

    with col_cfg:
        st.subheader("Simulation Controls")
        st.caption("Configure the wireless environment and attack. Ground truth is hidden from detectors.")
        channel_type = st.selectbox("Channel Model", CHANNELS, index=0)
        sim_mode = st.selectbox(
            "Channel Mode",
            ["baseline", "independent_channel"],
            index=0,
            help="baseline: jamming added after channel. independent_channel: y = h_s*x + h_j*j + n.",
        )
        attack_type = st.selectbox("Injected Attack (Ground Truth)", CLASSES, index=0)
        snr_db = st.slider("SNR (dB)", -5.0, 25.0, 10.0, 1.0)
        jsr_db = st.slider(
            "JSR (dB)",
            -5.0,
            20.0,
            10.0,
            1.0,
            disabled=(attack_type == "CLEAN"),
        )
        auto_log = st.checkbox("Auto-log detected intrusions to SQLite", value=True)
        btn_col1, btn_col2 = st.columns(2)
        run_btn = btn_col1.button("Simulate Frame", type="primary", use_container_width=True)
        reset_btn = btn_col2.button("Reset", use_container_width=True)

        if reset_btn:
            st.session_state.pop("last_frame", None)
            st.rerun()

    if run_btn:
        grid = sim.generate_batch(
            batch_size=1,
            snr_db=snr_db,
            jsr_db=jsr_db,
            channel_type=channel_type,
            attack_type=attack_type,
            mode=sim_mode,
        )[0]
        feats = extract_features(grid)
        r_res = rule_det.predict(feats)
        m_res = rf_det.predict(feats) if rf_det is not None else None

        primary_res = m_res if m_res is not None else r_res
        if auto_log and primary_res["binary_result"] == "INTRUSION DETECTED":
            log_event(primary_res, feats, channel_model=channel_type, ground_truth=attack_type)

        st.session_state["last_frame"] = {
            "grid": grid.detach().cpu().numpy(),
            "feats": feats,
            "channel_type": channel_type,
            "sim_mode": sim_mode,
            "attack_type": attack_type,
            "snr_db": snr_db,
            "jsr_db": jsr_db,
            "rule_res": r_res,
            "rf_res": m_res,
        }

    with col_vis:
        frame = st.session_state.get("last_frame")
        if frame is not None:
            power = np.abs(frame["grid"]) ** 2
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
            fig.patch.set_facecolor("#FFFFFF")

            im = ax1.imshow(power, aspect="auto", origin="lower", cmap="inferno")
            for sym in PILOT_SYMBOLS:
                ax1.axhline(sym, color="white", linestyle="--", linewidth=0.9, alpha=0.8)
            ax1.set_title(
                f"OFDM Power Grid (14x128) — {frame['channel_type']} / {frame['attack_type']} ({frame['sim_mode']})"
            )
            ax1.set_xlabel("Subcarrier Index (Frequency)")
            ax1.set_ylabel("OFDM Symbol (Time)")
            fig.colorbar(im, ax=ax1, label="Power |y|^2")

            sc_mean = power.mean(axis=0)
            median_val = float(np.median(sc_mean))
            thr = 3.0 * (median_val + 1e-9)
            ax2.plot(sc_mean, color="#049FD9", linewidth=1.2, label="Mean Subcarrier Power")
            ax2.axhline(thr, color="crimson", linestyle="--", linewidth=1.0, label=f"3x Median ({thr:.2f})")
            flagged = np.where(sc_mean > thr)[0]
            if len(flagged) > 0:
                ax2.scatter(flagged, sc_mean[flagged], color="crimson", s=16, zorder=4, label="Flagged")
            ax2.set_title("Mean Power per Subcarrier")
            ax2.set_xlabel("Subcarrier Index")
            ax2.set_ylabel("Mean Power")
            ax2.grid(alpha=0.3)
            ax2.legend(fontsize=8)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "**Left:** White dashed lines mark pilot symbols (2 and 11). Bright horizontal bands indicate "
                "`PILOT` jamming; bright vertical bands indicate `NARROWBAND` jamming. "
                "**Right:** Subcarriers exceeding 3x the median power are flagged as potential narrowband spikes."
            )

            with st.expander("Extracted CSI-Free Power-Domain Features (7 Inputs)"):
                st.json({k: round(v, 4) for k, v in frame["feats"].items()})
                st.caption("Ground truth, SNR, and JSR are never passed into either detector.")
        else:
            st.info("Configure parameters on the left and click **Simulate Frame**.")

# ---------------------------------------------------------------------------
# TAB B: Detection
# ---------------------------------------------------------------------------
with tab_det:
    st.subheader("Single-Frame Detection Results")
    frame = st.session_state.get("last_frame")
    if frame is None:
        st.info("Generate a frame in **A. Simulation** first to inspect detection outputs.")
    else:
        st.caption(
            f"Simulated Ground Truth (evaluation only): `{frame['attack_type']}` | "
            f"Channel: `{frame['channel_type']}` (`{frame['sim_mode']}`) | "
            f"SNR: `{frame['snr_db']:.1f} dB` | JSR: `{frame['jsr_db']:.1f} dB`"
        )

        col_r, col_m = st.columns(2)
        r_res = frame["rule_res"]
        with col_r:
            st.markdown("#### Rule-Based Baseline")
            st.metric("Detection Status", r_res["binary_result"])
            st.metric("Predicted Class", r_res["attack_type"])
            st.metric("Heuristic Severity", r_res["severity"])
            st.metric("Confidence", "N/A (Rule-Based)")
            st.caption(f"Classifier Latency: `{r_res['latency_ms']:.4f} ms`")

        with col_m:
            st.markdown("#### Random Forest Classifier")
            m_res = frame["rf_res"]
            if m_res is None:
                st.warning("Random Forest model is not loaded.")
            else:
                st.metric("Detection Status", m_res["binary_result"])
                st.metric("Predicted Class", m_res["attack_type"])
                st.metric("Heuristic Severity", m_res["severity"])
                st.metric("Tree Vote Agreement", f"{m_res['confidence']*100:.1f}%")
                st.caption(
                    f"Classifier Latency: `{m_res['latency_ms']:.3f} ms` "
                    "(confidence reflects tree vote share, not calibrated probability)"
                )

# ---------------------------------------------------------------------------
# TAB C: Performance
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("Rule-Based vs. Random Forest Performance")
    st.caption(
        "Evaluates both detectors on newly generated frames (`seed=123`). "
        "Latency measures classifier prediction time only."
    )
    eval_ch = st.selectbox("Evaluation Channel", CHANNELS, index=1, key="eval_ch")
    if st.button("Run Benchmark (200 frames + JSR sweep)", type="primary"):
        with st.spinner("Running benchmark..."):
            samples = generate_eval_samples(sim, channel_type=eval_ch, frames_per_class=50, seed=123)
            if rf_det is not None:
                comp = compare_detectors(rule_det, rf_det, samples)
            else:
                r_only = evaluate_detector(rule_det, samples)
                b, m = r_only["binary"], r_only["multiclass"]
                comp = [{
                    "detector": "RULE_BASED",
                    "binary_accuracy": b["accuracy"],
                    "precision": b["precision"],
                    "recall": b["recall"],
                    "f1": b["f1"],
                    "fpr": b["fpr"],
                    "multiclass_accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "avg_latency_ms": b["avg_latency_ms"],
                    "confusion_matrix": m["confusion_matrix"],
                    "labels": m["labels"],
                }]

            table_rows = [
                {
                    "Detector": row["detector"],
                    "Binary Acc": f"{row['binary_accuracy']*100:.1f}%",
                    "Precision": f"{row['precision']*100:.1f}%",
                    "Recall": f"{row['recall']*100:.1f}%",
                    "Binary F1": f"{row['f1']*100:.1f}%",
                    "FPR": f"{row['fpr']*100:.1f}%",
                    "Multiclass Acc": f"{row['multiclass_accuracy']*100:.1f}%",
                    "Macro F1": f"{row['macro_f1']*100:.1f}%",
                    "Latency (ms)": f"{row['avg_latency_ms']:.4f}",
                }
                for row in comp
            ]
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # Row 1: Confusion Matrix + JSR Sweep (TPR & FPR)
            fig_perf, (ax_cm, ax_jsr) = plt.subplots(1, 2, figsize=(11, 4))
            fig_perf.patch.set_facecolor("#FFFFFF")
            target_row = comp[-1]
            cm_data = np.array(target_row["confusion_matrix"])
            ax_cm.imshow(cm_data, cmap="Blues")
            ax_cm.set_xticks(range(len(CLASSES)))
            ax_cm.set_yticks(range(len(CLASSES)))
            ax_cm.set_xticklabels(CLASSES, rotation=20, fontsize=8)
            ax_cm.set_yticklabels(CLASSES, fontsize=8)
            ax_cm.set_xlabel("Predicted Class")
            ax_cm.set_ylabel("Actual Class")
            ax_cm.set_title(f"{target_row['detector']} Confusion Matrix ({eval_ch})")
            for i in range(len(CLASSES)):
                for j in range(len(CLASSES)):
                    ax_cm.text(j, i, str(cm_data[i, j]), ha="center", va="center", fontsize=10)

            r_sw = jsr_sweep(sim, rule_det, channel_type=eval_ch, frames_per_attack=15, clean_frames=20)
            jsrs = [x["jsr_db"] for x in r_sw]
            ax_jsr.plot(jsrs, [x["detection_rate"] * 100 for x in r_sw], "o-", label="Rule TPR")
            ax_jsr.plot(jsrs, [x["fpr"] * 100 for x in r_sw], "o--", alpha=0.7, label="Rule FPR")
            if rf_det is not None:
                m_sw = jsr_sweep(sim, rf_det, channel_type=eval_ch, frames_per_attack=15, clean_frames=20)
                ax_jsr.plot(jsrs, [x["detection_rate"] * 100 for x in m_sw], "s-", color="#049FD9", label="RF TPR")
                ax_jsr.plot(jsrs, [x["fpr"] * 100 for x in m_sw], "s--", color="#049FD9", alpha=0.7, label="RF FPR")
            ax_jsr.set_title(f"TPR & FPR vs. JSR ({eval_ch}, SNR=10 dB)")
            ax_jsr.set_xlabel("JSR (dB)")
            ax_jsr.set_ylabel("Rate (%)")
            ax_jsr.set_ylim(-5, 105)
            ax_jsr.grid(alpha=0.3)
            ax_jsr.legend(fontsize=8)

            plt.tight_layout()
            st.pyplot(fig_perf)
            plt.close(fig_perf)

            # Row 2: Per-attack TPR vs JSR (RF if loaded, else Rule)
            if rf_det is not None:
                fig_atk, ax_atk = plt.subplots(figsize=(7, 3.3))
                fig_atk.patch.set_facecolor("#FFFFFF")
                for atk in ATTACK_CLASSES:
                    ax_atk.plot(
                        jsrs,
                        [x["per_attack_tpr"][atk] * 100 for x in m_sw],
                        "o-",
                        label=atk,
                    )
                ax_atk.set_title(f"Random Forest Detection Rate by Attack Type ({eval_ch})")
                ax_atk.set_xlabel("JSR (dB)")
                ax_atk.set_ylabel("TPR (%)")
                ax_atk.set_ylim(-5, 105)
                ax_atk.grid(alpha=0.3)
                ax_atk.legend()
                plt.tight_layout()
                st.pyplot(fig_atk)
                plt.close(fig_atk)

    st.divider()
    st.markdown("#### Random Forest Feature Importance")
    if rf_meta and "gini_importance" in rf_meta:
        col_g, col_p = st.columns(2)
        with col_g:
            g_rows = list(reversed(rf_meta["gini_importance"]))
            fig_g, ax_g = plt.subplots(figsize=(5.5, 3.2))
            fig_g.patch.set_facecolor("#FFFFFF")
            ax_g.barh([r["feature"] for r in g_rows], [r["importance"] for r in g_rows], color="#049FD9")
            ax_g.set_title("Gini Impurity Importance")
            ax_g.set_xlabel("Importance")
            plt.tight_layout()
            st.pyplot(fig_g)
            plt.close(fig_g)
        with col_p:
            if "permutation_importance" in rf_meta:
                p_rows = list(reversed(rf_meta["permutation_importance"]))
                fig_p, ax_p = plt.subplots(figsize=(5.5, 3.2))
                fig_p.patch.set_facecolor("#FFFFFF")
                ax_p.barh(
                    [r["feature"] for r in p_rows],
                    [r["importance_mean"] for r in p_rows],
                    xerr=[r["importance_std"] for r in p_rows],
                    color="darkorange",
                )
                ax_p.set_title("Permutation Importance (Held-Out 20%)")
                ax_p.set_xlabel("Accuracy Drop When Shuffled")
                plt.tight_layout()
                st.pyplot(fig_p)
                plt.close(fig_p)
        st.caption(
            "Feature importance measures how strongly the Random Forest relies on each feature "
            "for classification—it does **not** independently prove physical causation."
        )
    else:
        st.info("Run `python -m detection.ml_detector` to generate `rf_wids_meta.json` and view feature importances.")

    st.divider()
    st.markdown("#### Multi-Seed Validation & Feature Ablation (Phase 3)")
    val_path = Path("docs/validation_results.json")
    if val_path.exists():
        import json as _json
        val_data = _json.loads(val_path.read_text())

        ms = val_data.get("multi_seed", {})
        if ms and "summary" in ms:
            st.caption(
                f"5-seed stability on `mode={ms.get('mode', 'baseline')}` "
                f"(seeds: `{ms.get('seeds', [])}`)"
            )
            s = ms["summary"]
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{s['accuracy']['mean']*100:.2f}%", f"±{s['accuracy']['std']*100:.2f}%")
            c2.metric("Precision", f"{s['precision']['mean']*100:.2f}%", f"±{s['precision']['std']*100:.2f}%")
            c3.metric("Recall", f"{s['recall']['mean']*100:.2f}%", f"±{s['recall']['std']*100:.2f}%")
            c4.metric("Macro F1", f"{s['macro_f1']['mean']*100:.2f}%", f"±{s['macro_f1']['std']*100:.2f}%")
            c5.metric("FPR", f"{s['fpr']['mean']*100:.2f}%", f"±{s['fpr']['std']*100:.2f}%")

            if "runs" in ms:
                st.dataframe(
                    [
                        {
                            "Seed": r["seed"],
                            "Accuracy (%)": round(r["accuracy"] * 100, 2),
                            "Precision (%)": round(r["precision"] * 100, 2),
                            "Recall (%)": round(r["recall"] * 100, 2),
                            "Macro F1 (%)": round(r["macro_f1"] * 100, 2),
                            "FPR (%)": round(r["fpr"] * 100, 2),
                        }
                        for r in ms["runs"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        abl = val_data.get("feature_ablation", [])
        if abl:
            st.markdown("##### Leave-One-Feature-Out Ablation (`seed=42`)")
            st.caption("Accuracy change (percentage points) when each feature is removed and the model is retrained.")
            rows_no_base = [r for r in abl if r["removed"] != "NONE (all 7)"]
            labels_a = [r["removed"] for r in rows_no_base]
            deltas_a = [r["delta_acc"] * 100 for r in rows_no_base]
            colors_a = ["#d9534f" if d < 0 else "#5cb85c" for d in deltas_a]

            fig_a, ax_a = plt.subplots(figsize=(7.0, 3.0))
            fig_a.patch.set_facecolor("#FFFFFF")
            ax_a.barh(labels_a[::-1], deltas_a[::-1], color=colors_a[::-1])
            ax_a.axvline(0.0, color="gray", linewidth=0.9, linestyle="--")
            ax_a.set_xlabel("Accuracy Change vs. All 7 Features (pp)")
            ax_a.set_title("Feature Ablation Impact")
            plt.tight_layout()
            st.pyplot(fig_a)
            plt.close(fig_a)

            st.dataframe(
                [
                    {
                        "Removed Feature": r["removed"],
                        "Accuracy (%)": round(r["accuracy"] * 100, 2),
                        "Delta Acc (pp)": round(r["delta_acc"] * 100, 2),
                        "Macro F1 (%)": round(r["macro_f1"] * 100, 2),
                        "FPR (%)": round(r["fpr"] * 100, 2),
                    }
                    for r in abl
                ],
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Run `python -m evaluation.validation` to generate `docs/validation_results.json`.")

# ---------------------------------------------------------------------------
# TAB D: Event Management
# ---------------------------------------------------------------------------
with tab_events:
    st.subheader("Stored Intrusion Events (SQLite)")
    f1, f2, f3 = st.columns(3)
    atk_f = f1.selectbox("Filter Attack", ["ALL"] + CLASSES)
    sev_f = f2.selectbox("Filter Severity", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
    sts_f = f3.selectbox("Filter Status", ["ALL", "NEW", "ACKNOWLEDGED", "RESOLVED"])

    events = fetch_events(attack_filter=atk_f, severity_filter=sev_f, status_filter=sts_f)
    if events:
        df = pd.DataFrame(events)
        st.dataframe(
            df[["id", "timestamp", "attack_type", "severity", "channel_model", "detection_method", "status"]],
            use_container_width=True,
            hide_index=True,
        )
        col_a, col_b, col_c = st.columns([1, 1, 1])
        target_id = col_a.number_input("Event ID", min_value=1, step=1, value=int(events[0]["id"]))
        if col_b.button("Mark ACKNOWLEDGED"):
            update_event_status(int(target_id), "ACKNOWLEDGED")
            st.success(f"Event {target_id} marked ACKNOWLEDGED.")
            st.rerun()
        if col_c.button("Mark RESOLVED"):
            update_event_status(int(target_id), "RESOLVED")
            st.success(f"Event {target_id} marked RESOLVED.")
            st.rerun()
    else:
        st.info("No events match the current filters yet. Run a simulation in **A. Simulation** with auto-log enabled.")
