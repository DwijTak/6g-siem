import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from detection.feature_extractor import FEATURE_NAMES, extract_features, features_to_vector
from detection.rule_detector import compute_severity
from simulation.signal_simulator import OFDMSimulator

CLASSES = ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"]
CHANNELS = ["AWGN", "RAYLEIGH", "RICIAN"]
DEFAULT_MODEL_PATH = Path("models/random_forest_model/rf_wids.joblib")
DEFAULT_META_PATH = Path("models/random_forest_model/rf_wids_meta.json")


def build_dataset(
    sim: OFDMSimulator,
    samples_per_combo: int = 20,
    snr_values: tuple = (0.0, 5.0, 10.0, 15.0, 20.0),
    jsr_values: tuple = (-5.0, 0.0, 5.0, 10.0, 15.0),
    seed: int = 42,
    mode: str = "baseline",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a labelled feature dataset across channels, SNR, and JSR values.

    Ground-truth labels are stored separately in `y` and never included in `X`.
    """
    rng = np.random.default_rng(seed)
    X_rows: list[np.ndarray] = []
    y_rows: list[str] = []

    for channel in CHANNELS:
        for attack in CLASSES:
            for snr in snr_values:
                jsr_list = [0.0] if attack == "CLEAN" else jsr_values
                per_jsr = samples_per_combo if attack == "CLEAN" else max(1, samples_per_combo // len(jsr_list))
                for jsr in jsr_list:
                    batch = sim.generate_batch(
                        batch_size=per_jsr,
                        snr_db=snr,
                        jsr_db=jsr,
                        channel_type=channel,
                        attack_type=attack,
                        mode=mode,
                        seed=int(rng.integers(0, 1_000_000)),
                    )
                    for i in range(per_jsr):
                        feats = extract_features(batch[i])
                        X_rows.append(features_to_vector(feats))
                        y_rows.append(attack)

    return np.vstack(X_rows), np.array(y_rows)


class RandomForestDetector:
    """Random Forest WIDS detector trained on observable power-domain features."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 10,
        random_state: int = 42,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ):
        self.model_path = Path(model_path)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained = False

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self.model.fit(X_train, y_train)
        self.is_trained = True

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, self.model_path)

    def load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Trained model not found at {self.model_path}. Run training first.")
        self.model = joblib.load(self.model_path)
        self.is_trained = True

    def get_feature_importance(self) -> list[dict[str, Any]]:
        """Return sorted Gini impurity feature importances (reliance, not causation)."""
        if not self.is_trained:
            raise RuntimeError("RandomForestDetector is not trained or loaded yet.")
        rows = [
            {"feature": name, "importance": float(imp)}
            for name, imp in zip(FEATURE_NAMES, self.model.feature_importances_)
        ]
        return sorted(rows, key=lambda r: -r["importance"])

    def get_permutation_importance(
        self,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_repeats: int = 10,
        random_state: int = 42,
    ) -> list[dict[str, Any]]:
        """Return sorted permutation importances measured on held-out validation data."""
        if not self.is_trained:
            raise RuntimeError("RandomForestDetector is not trained or loaded yet.")
        result = permutation_importance(
            self.model,
            X_val,
            y_val,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )
        rows = [
            {
                "feature": name,
                "importance_mean": float(mean),
                "importance_std": float(std),
            }
            for name, mean, std in zip(
                FEATURE_NAMES, result.importances_mean, result.importances_std
            )
        ]
        return sorted(rows, key=lambda r: -r["importance_mean"])

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """Classify a single frame from its extracted features dict."""
        if not self.is_trained:
            raise RuntimeError("RandomForestDetector is not trained or loaded yet.")

        t0 = time.perf_counter()
        vec = features_to_vector(features).reshape(1, -1)
        probs = self.model.predict_proba(vec)[0]
        idx = int(np.argmax(probs))
        attack_type = str(self.model.classes_[idx])
        confidence = float(probs[idx])  # Tree vote agreement, not calibrated probability

        binary_result = "NORMAL" if attack_type == "CLEAN" else "INTRUSION DETECTED"
        severity = compute_severity(attack_type, features)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "binary_result": binary_result,
            "attack_type": attack_type,
            "severity": severity,
            "detection_method": "RANDOM_FOREST",
            "confidence": confidence,
            "latency_ms": latency_ms,
        }


def train_and_save_model(
    mode: str = "baseline",
    model_path: str | Path = DEFAULT_MODEL_PATH,
    meta_path: str | Path = DEFAULT_META_PATH,
    seed: int = 42,
    samples_per_combo: int = 25,
    snr_values: tuple = (0.0, 5.0, 10.0, 15.0, 20.0),
    jsr_values: tuple = (-5.0, 0.0, 5.0, 10.0, 15.0),
) -> dict[str, Any]:
    """Train Random Forest for a specific simulation mode and save model + metadata."""
    model_path = Path(model_path)
    meta_path = Path(meta_path)

    sim = OFDMSimulator()
    print(f"Generating simulated dataset (mode={mode}, seed={seed})...")
    X, y = build_dataset(
        sim,
        samples_per_combo=samples_per_combo,
        snr_values=snr_values,
        jsr_values=jsr_values,
        seed=seed,
        mode=mode,
    )
    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    detector = RandomForestDetector(random_state=seed, model_path=model_path)
    print(f"Training Random Forest (mode={mode})...")
    detector.train(X_train, y_train)
    detector.save()

    acc = float((detector.model.predict(X_test) == y_test).mean())
    gini_imp = detector.get_feature_importance()
    perm_imp = detector.get_permutation_importance(X_test, y_test)

    meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sim_mode": mode,
        "seed": seed,
        "samples_per_combo": samples_per_combo,
        "channels": CHANNELS,
        "classes": CLASSES,
        "snr_values_db": list(snr_values),
        "jsr_values_db": list(jsr_values),
        "feature_names": list(FEATURE_NAMES),
        "n_estimators": detector.model.n_estimators,
        "max_depth": detector.model.max_depth,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "held_out_accuracy": acc,
        "gini_importance": gini_imp,
        "permutation_importance": perm_imp,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Saved model to: {detector.model_path}")
    print(f"Saved metadata to: {meta_path}")
    print(f"Held-out test accuracy (unseen 20%): {acc * 100:.2f}%")
    print("\nGini feature importances (model reliance, not causation):")
    for row in gini_imp:
        print(f"  {row['feature']:22s}: {row['importance']:.3f}")
    print("\nPermutation importances (accuracy drop when shuffled on held-out 20%):")
    for row in perm_imp:
        print(f"  {row['feature']:22s}: {row['importance_mean']:.3f} +/- {row['importance_std']:.3f}")
    return meta


def train_and_save_default_model() -> None:
    """Train the baseline Random Forest model (preserves existing default paths)."""
    train_and_save_model(
        mode="baseline",
        model_path=DEFAULT_MODEL_PATH,
        meta_path=DEFAULT_META_PATH,
    )


if __name__ == "__main__":
    train_and_save_default_model()
