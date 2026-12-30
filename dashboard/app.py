import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from database.storage import fetch_events, init_db, log_event, update_event_status
from detection.feature_extractor import extract_features
from detection.ml_detector import CLASSES, CHANNELS, RandomForestDetector
from detection.rule_detector import RuleBasedDetector
from evaluation.benchmark import evaluate_detector, generate_eval_samples, jsr_sweep
from simulation.jamming_injector import PILOT_SYMBOLS
from simulation.signal_simulator import OFDMSimulator

st.set_page_config(page_title="6G-WIDS | Wireless Intrusion Detection", layout="wide")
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


sim = load_simulator()
rule_det = RuleBasedDetector()
rf_det = load_rf_detector()

st.title("6G-WIDS — Wireless Intrusion Detection System")
st.caption(
    "Interactive single-frame simulation of OFDM physical-layer jamming detection "
    "(NVIDIA Sionna · Random Forest · Rule-Based Baseline · SQLite)."
)

if rf_det is None:
    st.warning(
        "Random Forest model not found at `models/random_forest_model/rf_wids.joblib`. "
        "Run `python -m detection.ml_detector` to train it. Only `RULE_BASED` is available right now."
    )

tab_sim, tab_eval, tab_events = st.tabs([
    "Simulation & Detection",
    "Performance Evaluation",
    "Event Management",
])

# ---------------------------------------------------------------------------
# TAB 1: Simulation & Detection
# ---------------------------------------------------------------------------
with tab_sim:
    col_cfg, col_vis = st.columns([1, 2.2])

    with col_cfg:
        st.subheader("Simulation Controls")
        st.caption("Configure the simulated wireless environment and attack (ground truth is hidden from the detector).")
        channel_type = st.selectbox("Channel Model", CHANNELS, index=0)
        attack_type = st.selectbox("Injected Attack (Ground Truth)", CLASSES, index=0)
        snr_db = st.slider("SNR (dB)", 0.0, 25.0, 10.0, 1.0)
        jsr_db = st.slider(
            "JSR (dB)",
            -5.0,
            20.0,
            10.0,
            1.0,
            disabled=(attack_type == "CLEAN"),
        )

        available_methods = ["RULE_BASED", "RANDOM_FOREST"] if rf_det is not None else ["RULE_BASED"]
        method = st.radio(
            "Detection Method",
            available_methods,
            index=len(available_methods) - 1,
        )
        auto_log = st.checkbox("Auto-log detected intrusions to SQLite", value=True)
        run_btn = st.button("Simulate & Analyze Frame", type="primary", use_container_width=True)

    with col_vis:
        if run_btn:
            grid = sim.generate_batch(
                batch_size=1,
                snr_db=snr_db,
                jsr_db=jsr_db,
                channel_type=channel_type,
                attack_type=attack_type,
            )[0]
            feats = extract_features(grid)

            if method == "RANDOM_FOREST":
                if rf_det is None:
                    st.error("Random Forest model is not loaded. Cannot run ML detection.")
                    st.stop()
                res = rf_det.predict(feats)
            else:
                res = rule_det.predict(feats)

            if auto_log and res["binary_result"] == "INTRUSION DETECTED":
                log_event(res, feats, channel_model=channel_type, ground_truth=attack_type)

            # Clear visual separation: Detector Output vs. Simulation Ground Truth
            st.markdown("#### Detector Output")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Binary Status", res["binary_result"])
            m2.metric("Predicted Class", res["attack_type"])
            m3.metric("Heuristic Severity", res["severity"])
            conf_str = f"{res['confidence']*100:.1f}%" if res["confidence"] is not None else "N/A (Rule)"
            m4.metric("Tree Vote Share", conf_str)

            match_label = "CORRECT" if res["attack_type"] == attack_type else "MISMATCH"
            st.caption(
                f"Method: `{res['detection_method']}` | Classifier Latency: `{res['latency_ms']:.3f} ms` | "
                f"Evaluation Only — Ground Truth: `{attack_type}` ({match_label})"
            )

            # Heatmap + Subcarrier Power Plot
            power = (grid.abs() ** 2).detach().cpu().numpy()
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))

            im = ax1.imshow(power, aspect="auto", origin="lower", cmap="inferno")
            for sym in PILOT_SYMBOLS:
                ax1.axhline(sym, color="white", linestyle="--", linewidth=0.9, alpha=0.8)
            ax1.set_title(f"OFDM Power Grid (14x128) — {channel_type} / {attack_type}")
            ax1.set_xlabel("Subcarrier Index (Frequency)")
            ax1.set_ylabel("OFDM Symbol (Time)")
            fig.colorbar(im, ax=ax1, label="Power |y|^2")

            sc_mean = power.mean(axis=0)
            median_val = float(np.median(sc_mean))
            thr = 3.0 * (median_val + 1e-9)
            ax2.plot(sc_mean, color="steelblue", linewidth=1.2, label="Mean Subcarrier Power")
            ax2.axhline(thr, color="crimson", linestyle="--", linewidth=1.0, label=f"3x Median ({thr:.2f})")
            flagged = np.where(sc_mean > thr)[0]
            if len(flagged) > 0:
                ax2.scatter(flagged, sc_mean[flagged], color="crimson", s=16, zorder=4, label="Flagged")
            ax2.set_title("Mean Power per Subcarrier")
            ax2.set_xlabel("Subcarrier Index")
            ax2.set_ylabel("Mean Power")
            ax2.legend(fontsize=8)

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "**Left:** White dashed lines mark pilot symbols (2 and 11). Bright horizontal bands indicate "
                "`PILOT` jamming; bright vertical bands indicate `NARROWBAND` jamming. "
                "**Right:** Subcarriers exceeding 3× the median power are flagged as potential narrowband spikes."
            )

            with st.expander("CSI-Free Power-Domain Features (Detector Inputs)"):
                st.json({k: round(v, 4) for k, v in feats.items()})
                st.caption("Ground truth, SNR, and JSR are never passed into the detector.")
        else:
            st.info("Configure parameters on the left and click **Simulate & Analyze Frame**.")

# ---------------------------------------------------------------------------
# TAB 2: Performance Evaluation
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Rule-Based vs. Random Forest Benchmark")
    st.caption(
        "Evaluates both detectors on newly generated frames (`seed=123`) using the same SNR/JSR ranges "
        "used during training. Latency reflects classifier prediction time only."
    )
    eval_ch = st.selectbox("Evaluation Channel", CHANNELS, index=1, key="eval_ch")
    if st.button("Run Benchmark (200 frames + JSR sweep)", type="primary"):
        with st.spinner("Running benchmark..."):
            samples = generate_eval_samples(sim, channel_type=eval_ch, frames_per_class=50, seed=123)
            r_res = evaluate_detector(rule_det, samples)
            m_res = evaluate_detector(rf_det, samples) if rf_det else None

            rows = [{
                "Method": "RULE_BASED",
                "Binary Acc": f"{r_res['binary']['accuracy']*100:.1f}%",
                "F1": f"{r_res['binary']['f1']*100:.1f}%",
                "FPR": f"{r_res['binary']['fpr']*100:.1f}%",
                "Multiclass Acc": f"{r_res['multiclass']['accuracy']*100:.1f}%",
                "Classifier Latency (ms)": f"{r_res['binary']['avg_latency_ms']:.4f}",
            }]
            if m_res:
                rows.append({
                    "Method": "RANDOM_FOREST",
                    "Binary Acc": f"{m_res['binary']['accuracy']*100:.1f}%",
                    "F1": f"{m_res['binary']['f1']*100:.1f}%",
                    "FPR": f"{m_res['binary']['fpr']*100:.1f}%",
                    "Multiclass Acc": f"{m_res['multiclass']['accuracy']*100:.1f}%",
                    "Classifier Latency (ms)": f"{m_res['binary']['avg_latency_ms']:.2f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Confusion Matrix + JSR Sweep
            fig2, (ax_cm, ax_jsr) = plt.subplots(1, 2, figsize=(11, 4))
            cm_data = np.array((m_res or r_res)["multiclass"]["confusion_matrix"])
            label_title = "Random Forest" if m_res else "Rule-Based"
            ax_cm.imshow(cm_data, cmap="Blues")
            ax_cm.set_xticks(range(len(CLASSES)))
            ax_cm.set_yticks(range(len(CLASSES)))
            ax_cm.set_xticklabels(CLASSES, rotation=20, fontsize=8)
            ax_cm.set_yticklabels(CLASSES, fontsize=8)
            ax_cm.set_xlabel("Predicted Class")
            ax_cm.set_ylabel("Actual Class")
            ax_cm.set_title(f"{label_title} Confusion Matrix ({eval_ch})")
            for i in range(len(CLASSES)):
                for j in range(len(CLASSES)):
                    ax_cm.text(j, i, str(cm_data[i, j]), ha="center", va="center", fontsize=10)

            r_sw = jsr_sweep(sim, rule_det, channel_type=eval_ch, frames_per_attack=15)
            ax_jsr.plot([x["jsr_db"] for x in r_sw], [x["detection_rate"] * 100 for x in r_sw], "o-", label="Rule-Based")
            if rf_det:
                m_sw = jsr_sweep(sim, rf_det, channel_type=eval_ch, frames_per_attack=15)
                ax_jsr.plot([x["jsr_db"] for x in m_sw], [x["detection_rate"] * 100 for x in m_sw], "s-", label="Random Forest")
            ax_jsr.set_title(f"Detection Rate (TPR) vs. JSR ({eval_ch})")
            ax_jsr.set_xlabel("JSR (dB)")
            ax_jsr.set_ylabel("Detection Rate (%)")
            ax_jsr.set_ylim(-5, 105)
            ax_jsr.grid(alpha=0.3)
            ax_jsr.legend()

            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

            st.caption(
                "**Left:** Diagonal entries are correct predictions; off-diagonal entries show misclassifications. "
                "**Right:** Higher JSR (stronger jamming relative to signal) generally increases detection rate."
            )

# ---------------------------------------------------------------------------
# TAB 3: Event Management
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
        st.info("No events match the current filters yet. Run a simulation with auto-log enabled.")
