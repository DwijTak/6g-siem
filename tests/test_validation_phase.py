import json
import numpy as np
import pytest

from detection.feature_extractor import FEATURE_NAMES, extract_features
from detection.ml_detector import CLASSES, RandomForestDetector, build_dataset, train_and_save_model
from detection.rule_detector import RuleBasedDetector
from evaluation.benchmark import evaluate_detector, generate_eval_samples, jsr_sweep
from evaluation.metrics import compute_binary_metrics, compute_multiclass_metrics
from simulation.signal_simulator import OFDMSimulator


def test_build_dataset_both_modes():
    sim = OFDMSimulator()
    for mode in ("baseline", "independent_channel"):
        X, y = build_dataset(
            sim,
            samples_per_combo=2,
            snr_values=(10.0,),
            jsr_values=(5.0,),
            seed=7,
            mode=mode,
        )
        assert X.ndim == 2 and X.shape[1] == len(FEATURE_NAMES)
        assert set(y).issubset(set(CLASSES))
        assert np.isfinite(X).all()


def test_train_and_save_model_records_sim_mode(tmp_path):
    model_path = tmp_path / "rf_ind.joblib"
    meta_path = tmp_path / "rf_ind_meta.json"
    meta = train_and_save_model(
        mode="independent_channel",
        model_path=model_path,
        meta_path=meta_path,
        seed=11,
        samples_per_combo=2,
        snr_values=(10.0,),
        jsr_values=(5.0,),
    )
    assert model_path.exists()
    assert meta_path.exists()
    saved_meta = json.loads(meta_path.read_text())
    assert saved_meta["sim_mode"] == "independent_channel"
    assert meta["held_out_accuracy"] == saved_meta["held_out_accuracy"]

    loaded = RandomForestDetector(model_path=model_path)
    loaded.load()
    assert loaded.is_trained


def test_extract_features_invalid_shape_raises():
    with pytest.raises(ValueError):
        extract_features(np.zeros((10,)))
    with pytest.raises(ValueError):
        extract_features(np.zeros((2, 14, 128)))


def test_known_metrics_calculation():
    y_true = ["CLEAN", "CLEAN", "BARRAGE", "PILOT"]
    y_pred = ["CLEAN", "BARRAGE", "BARRAGE", "PILOT"]
    b = compute_binary_metrics(y_true, y_pred)
    m = compute_multiclass_metrics(y_true, y_pred, labels=CLASSES)
    assert b["fpr"] == pytest.approx(0.5)
    assert b["recall"] == pytest.approx(1.0)
    assert b["precision"] == pytest.approx(2.0 / 3.0)
    assert m["accuracy"] == pytest.approx(0.75)


def test_eval_and_jsr_sweep_independent_channel():
    sim = OFDMSimulator()
    rule_det = RuleBasedDetector()
    samples = generate_eval_samples(
        sim, channel_type="RAYLEIGH", frames_per_class=4, seed=21, mode="independent_channel"
    )
    res = evaluate_detector(rule_det, samples)
    assert 0.0 <= res["binary"]["fpr"] <= 1.0
    assert 0.0 <= res["multiclass"]["macro_f1"] <= 1.0

    sweep = jsr_sweep(
        sim, rule_det, channel_type="RAYLEIGH", jsr_values=(0.0, 5.0),
        frames_per_attack=2, clean_frames=4, mode="independent_channel"
    )
    assert len(sweep) == 2
    for row in sweep:
        assert 0.0 <= row["detection_rate"] <= 1.0
        assert 0.0 <= row["fpr"] <= 1.0


def test_low_snr_clean_power_exceeds_high_snr():
    sim = OFDMSimulator()
    low_snr = sim.generate_batch(batch_size=5, snr_db=-5.0, attack_type="CLEAN", seed=42)
    high_snr = sim.generate_batch(batch_size=5, snr_db=25.0, attack_type="CLEAN", seed=42)
    low_mean = np.mean([extract_features(low_snr[i])["global_mean_power"] for i in range(5)])
    high_mean = np.mean([extract_features(high_snr[i])["global_mean_power"] for i in range(5)])
    assert low_mean > high_mean
