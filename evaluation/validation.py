import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from detection.feature_extractor import FEATURE_NAMES
from detection.ml_detector import CLASSES, build_dataset
from evaluation.metrics import compute_binary_metrics, compute_multiclass_metrics
from simulation.signal_simulator import OFDMSimulator

SEEDS = [7, 21, 42, 99, 123]
RESULTS_PATH = Path("docs/validation_results.json")


def run_multi_seed(mode: str = "baseline", seeds: list[int] = SEEDS, samples_per_combo: int = 20) -> dict:
    sim = OFDMSimulator()
    runs = []

    print(f"=== 1. MULTI-SEED VALIDATION (mode={mode}, seeds={seeds}) ===")
    for seed in seeds:
        X, y = build_dataset(sim, samples_per_combo=samples_per_combo, seed=seed, mode=mode)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y
        )
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        b = compute_binary_metrics(y_test, y_pred)
        m = compute_multiclass_metrics(y_test, y_pred, labels=CLASSES)
        row = {
            "seed": seed,
            "accuracy": float(m["accuracy"]),
            "precision": float(b["precision"]),
            "recall": float(b["recall"]),
            "macro_f1": float(m["macro_f1"]),
            "fpr": float(b["fpr"]),
        }
        runs.append(row)
        print(
            f"  seed={seed:3d} | Acc={row['accuracy']*100:5.2f}% | P={row['precision']*100:5.2f}% "
            f"| R={row['recall']*100:5.2f}% | MacroF1={row['macro_f1']*100:5.2f}% | FPR={row['fpr']*100:5.2f}%"
        )

    summary = {}
    for metric in ("accuracy", "precision", "recall", "macro_f1", "fpr"):
        vals = [r[metric] for r in runs]
        summary[metric] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print("\n  SUMMARY (Mean +/- Std across 5 seeds):")
    for metric, stats in summary.items():
        print(f"    {metric:10s}: {stats['mean']*100:5.2f}% +/- {stats['std']*100:4.2f}%")

    return {"mode": mode, "seeds": seeds, "runs": runs, "summary": summary}


def run_feature_ablation(mode: str = "baseline", seed: int = 42, samples_per_combo: int = 25) -> list[dict]:
    sim = OFDMSimulator()
    X, y = build_dataset(sim, samples_per_combo=samples_per_combo, seed=seed, mode=mode)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    def _eval_cols(cols: list[int], removed: str) -> dict:
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1)
        clf.fit(X_train[:, cols], y_train)
        y_pred = clf.predict(X_test[:, cols])
        b = compute_binary_metrics(y_test, y_pred)
        m = compute_multiclass_metrics(y_test, y_pred, labels=CLASSES)
        report = m.get("report", {})
        per_class_f1 = {c: float(report[c]["f1-score"]) for c in CLASSES if c in report}
        return {
            "removed": removed,
            "accuracy": float(m["accuracy"]),
            "macro_f1": float(m["macro_f1"]),
            "fpr": float(b["fpr"]),
            "per_class_f1": per_class_f1,
        }

    print(f"\n=== 2. FEATURE ABLATION (mode={mode}, seed={seed}) ===")
    all_cols = list(range(len(FEATURE_NAMES)))
    baseline = _eval_cols(all_cols, "NONE (all 7)")
    baseline["delta_acc"] = 0.0
    baseline["delta_macro_f1"] = 0.0
    results = [baseline]

    print(
        f"  {'NONE (all 7)':22s} | Acc={baseline['accuracy']*100:5.2f}% | "
        f"MacroF1={baseline['macro_f1']*100:5.2f}% | FPR={baseline['fpr']*100:5.2f}%"
    )

    for idx, feat_name in enumerate(FEATURE_NAMES):
        cols = [c for c in all_cols if c != idx]
        row = _eval_cols(cols, feat_name)
        row["delta_acc"] = row["accuracy"] - baseline["accuracy"]
        row["delta_macro_f1"] = row["macro_f1"] - baseline["macro_f1"]
        results.append(row)
        pc = row["per_class_f1"]
        print(
            f"  - {feat_name:20s} | Acc={row['accuracy']*100:5.2f}% ({row['delta_acc']*100:+5.2f}%) "
            f"| MacroF1={row['macro_f1']*100:5.2f}% ({row['delta_macro_f1']*100:+5.2f}%) "
            f"| FPR={row['fpr']*100:5.2f}% "
            f"| F1 [C={pc['CLEAN']*100:4.0f} B={pc['BARRAGE']*100:4.0f} P={pc['PILOT']*100:4.0f} N={pc['NARROWBAND']*100:4.0f}]"
        )

    return results


def main() -> None:
    multi_seed = run_multi_seed(mode="baseline")
    ablation = run_feature_ablation(mode="baseline")
    payload = {"multi_seed": multi_seed, "feature_ablation": ablation}
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved validation results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
