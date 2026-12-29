import time
from typing import Any


def compute_severity(attack_type: str, features: dict[str, float]) -> str:
    """Assign a documented severity level based on observed power anomalies."""
    if attack_type == "CLEAN":
        return "LOW"

    if attack_type == "BARRAGE":
        pwr = features["global_mean_power"]
        if pwr >= 8.0:
            return "CRITICAL"
        if pwr >= 4.0:
            return "HIGH"
        return "MEDIUM"

    if attack_type == "PILOT":
        ratio = features["pilot_data_ratio"]
        if ratio >= 6.0:
            return "CRITICAL"
        if ratio >= 3.5:
            return "HIGH"
        return "MEDIUM"

    if attack_type == "NARROWBAND":
        flagged = features["flagged_sc_ratio"]
        if flagged >= 0.25 or features["max_to_median_ratio"] >= 8.0:
            return "CRITICAL"
        if flagged >= 0.10:
            return "HIGH"
        return "MEDIUM"

    return "MEDIUM"


class RuleBasedDetector:
    """Configurable threshold-based WIDS baseline detector."""

    def __init__(
        self,
        pilot_thr: float = 2.2,
        global_thr: float = 1.8,
        min_flagged_ratio: float = 0.03,
    ):
        self.pilot_thr = pilot_thr
        self.global_thr = global_thr
        self.min_flagged_ratio = min_flagged_ratio

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """Classify a single frame from its extracted features dict."""
        t0 = time.perf_counter()

        if features["pilot_data_ratio"] > self.pilot_thr:
            attack_type = "PILOT"
        elif features["flagged_sc_ratio"] >= self.min_flagged_ratio:
            attack_type = "NARROWBAND"
        elif features["global_mean_power"] > self.global_thr:
            attack_type = "BARRAGE"
        else:
            attack_type = "CLEAN"

        binary_result = "NORMAL" if attack_type == "CLEAN" else "INTRUSION DETECTED"
        severity = compute_severity(attack_type, features)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "binary_result": binary_result,
            "attack_type": attack_type,
            "severity": severity,
            "detection_method": "RULE_BASED",
            "confidence": None,  # Do not fabricate confidence for rule-based detection
            "latency_ms": latency_ms,
        }
