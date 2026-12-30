import numpy as np

from detection.feature_extractor import extract_features
from detection.ml_detector import CLASSES, CHANNELS, RandomForestDetector
from detection.rule_detector import RuleBasedDetector
from evaluation.metrics import compute_binary_metrics, compute_multiclass_metrics
from simulation.signal_simulator import OFDMSimulator


ATTACK_CLASSES = ["BARRAGE", "PILOT", "NARROWBAND"]


def evaluate_detector(
    detector,
    samples: list[tuple[dict[str, float], str]],
) -> dict:
    """Run a detector on pre-extracted (features, ground_truth) pairs."""
    y_true, y_pred, latencies = [], [], []
    for feats, label in samples:
        res = detector.predict(feats)
        y_true.append(label)
        y_pred.append(res["attack_type"])
        latencies.append(res["latency_ms"])

    return {
        "binary": compute_binary_metrics(y_true, y_pred, latencies),
        "multiclass": compute_multiclass_metrics(y_true, y_pred, labels=CLASSES),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def compare_detectors(
    rule_detector,
    ml_detector,
    samples: list[tuple[dict[str, float], str]],
) -> list[dict]:
    """Compare Rule-Based and Random Forest detectors on the exact same frames."""
    rows = []
    for name, det in [("RULE_BASED", rule_detector), ("RANDOM_FOREST", ml_detector)]:
        res = evaluate_detector(det, samples)
        b = res["binary"]
        m = res["multiclass"]
        rows.append(
            {
                "detector": name,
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
            }
        )
    return rows


def generate_eval_samples(
    sim: OFDMSimulator,
    channel_type: str,
    snr_db: float = 10.0,
    jsr_values: tuple = (-5.0, 0.0, 5.0, 10.0, 15.0),
    frames_per_class: int = 50,
    seed: int = 123,
    mode: str = "baseline",
) -> list[tuple[dict[str, float], str]]:
    """Generate balanced evaluation frames for a given channel and SNR."""
    rng = np.random.default_rng(seed)
    samples = []

    for attack in CLASSES:
        if attack == "CLEAN":
            batch = sim.generate_batch(
                batch_size=frames_per_class,
                snr_db=snr_db,
                jsr_db=0.0,
                channel_type=channel_type,
                attack_type=attack,
                mode=mode,
                seed=int(rng.integers(0, 1_000_000)),
            )
            for i in range(frames_per_class):
                samples.append((extract_features(batch[i]), attack))
        else:
            per_jsr = max(1, frames_per_class // len(jsr_values))
            for jsr in jsr_values:
                batch = sim.generate_batch(
                    batch_size=per_jsr,
                    snr_db=snr_db,
                    jsr_db=jsr,
                    channel_type=channel_type,
                    attack_type=attack,
                    mode=mode,
                    seed=int(rng.integers(0, 1_000_000)),
                )
                for i in range(per_jsr):
                    samples.append((extract_features(batch[i]), attack))

    return samples


def jsr_sweep(
    sim: OFDMSimulator,
    detector,
    channel_type: str = "AWGN",
    snr_db: float = 10.0,
    jsr_values: tuple = (-5.0, 0.0, 5.0, 10.0, 15.0),
    frames_per_attack: int = 20,
    clean_frames: int = 20,
    seed: int = 321,
    mode: str = "baseline",
) -> list[dict]:
    """Measure TPR, FPR (using CLEAN frames), and per-attack TPR across JSR values."""
    rng = np.random.default_rng(seed)
    results = []

    # Generate CLEAN frames once for fair FPR measurement at this channel/SNR
    clean_batch = sim.generate_batch(
        batch_size=clean_frames,
        snr_db=snr_db,
        jsr_db=0.0,
        channel_type=channel_type,
        attack_type="CLEAN",
        mode=mode,
        seed=int(rng.integers(0, 1_000_000)),
    )
    false_positives = 0
    for i in range(clean_frames):
        res = detector.predict(extract_features(clean_batch[i]))
        if res["binary_result"] == "INTRUSION DETECTED":
            false_positives += 1
    fpr = false_positives / clean_frames if clean_frames > 0 else 0.0

    for jsr in jsr_values:
        detected = 0
        total = 0
        per_attack_tpr = {}
        for attack in ATTACK_CLASSES:
            batch = sim.generate_batch(
                batch_size=frames_per_attack,
                snr_db=snr_db,
                jsr_db=jsr,
                channel_type=channel_type,
                attack_type=attack,
                mode=mode,
                seed=int(rng.integers(0, 1_000_000)),
            )
            attack_detected = 0
            for i in range(frames_per_attack):
                res = detector.predict(extract_features(batch[i]))
                if res["binary_result"] == "INTRUSION DETECTED":
                    detected += 1
                    attack_detected += 1
                total += 1
            per_attack_tpr[attack] = attack_detected / frames_per_attack
        results.append(
            {
                "jsr_db": jsr,
                "detection_rate": detected / total,
                "fpr": fpr,
                "per_attack_tpr": per_attack_tpr,
            }
        )
    return results


def _print_per_class(title: str, multiclass_res: dict) -> None:
    print(f"  {title} Per-Class Breakdown (macro F1={multiclass_res['macro_f1']*100:.1f}%):")
    report = multiclass_res.get("report", {})
    for cls in CLASSES:
        if cls in report:
            c = report[cls]
            print(
                f"    {cls:10s} | P={c['precision']*100:5.1f}% | "
                f"R={c['recall']*100:5.1f}% | F1={c['f1-score']*100:5.1f}%"
            )


def run_cli_benchmark() -> None:
    sim = OFDMSimulator()
    rule_det = RuleBasedDetector()
    rf_det = RandomForestDetector()
    rf_det.load()

    print("=== 1. CHANNEL COMPARISON (Seed=123, SNR=10 dB, JSR=-5..15 dB) ===")
    for ch in CHANNELS:
        samples = generate_eval_samples(sim, channel_type=ch, frames_per_class=50, seed=123)
        r_res = evaluate_detector(rule_det, samples)
        m_res = evaluate_detector(rf_det, samples)
        print(f"\n[{ch}] ({len(samples)} frames)")
        print(
            f"  RULE_BASED    | BinAcc={r_res['binary']['accuracy']*100:5.1f}% "
            f"| F1={r_res['binary']['f1']*100:5.1f}% | FPR={r_res['binary']['fpr']*100:5.1f}% "
            f"| MultiAcc={r_res['multiclass']['accuracy']*100:5.1f}% | {r_res['binary']['avg_latency_ms']:.4f} ms"
        )
        print(
            f"  RANDOM_FOREST | BinAcc={m_res['binary']['accuracy']*100:5.1f}% "
            f"| F1={m_res['binary']['f1']*100:5.1f}% | FPR={m_res['binary']['fpr']*100:5.1f}% "
            f"| MultiAcc={m_res['multiclass']['accuracy']*100:5.1f}% | {m_res['binary']['avg_latency_ms']:.4f} ms"
        )
        _print_per_class("RF", m_res["multiclass"])

    print("\n=== 2. UNSEEN SNR GENERALISATION (RAYLEIGH, outside 0..20 dB training range) ===")
    for snr in (-5.0, 25.0):
        samples = generate_eval_samples(sim, channel_type="RAYLEIGH", snr_db=snr, frames_per_class=40, seed=999)
        r_res = evaluate_detector(rule_det, samples)
        m_res = evaluate_detector(rf_det, samples)
        print(
            f"  SNR={snr:+4.0f} dB | Rule MultiAcc={r_res['multiclass']['accuracy']*100:5.1f}% "
            f"(FPR={r_res['binary']['fpr']*100:4.1f}%) | "
            f"RF MultiAcc={m_res['multiclass']['accuracy']*100:5.1f}% "
            f"(FPR={m_res['binary']['fpr']*100:4.1f}%)"
        )

    print("\n=== 3. JSR SWEEP WITH FPR & PER-ATTACK TPR (RAYLEIGH, SNR=10 dB) ===")
    r_sweep = jsr_sweep(sim, rule_det, channel_type="RAYLEIGH")
    m_sweep = jsr_sweep(sim, rf_det, channel_type="RAYLEIGH")
    for rs, ms in zip(r_sweep, m_sweep):
        print(
            f"  JSR={rs['jsr_db']:+4.0f} dB | "
            f"Rule TPR={rs['detection_rate']*100:5.1f}% (FPR={rs['fpr']*100:4.1f}%) | "
            f"RF TPR={ms['detection_rate']*100:5.1f}% (FPR={ms['fpr']*100:4.1f}%) | "
            f"RF [B={ms['per_attack_tpr']['BARRAGE']*100:4.0f}% "
            f"P={ms['per_attack_tpr']['PILOT']*100:4.0f}% "
            f"N={ms['per_attack_tpr']['NARROWBAND']*100:4.0f}%]"
        )


if __name__ == "__main__":
    run_cli_benchmark()
