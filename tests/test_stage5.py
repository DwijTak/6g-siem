import numpy as np
import pytest
import torch

from detection.feature_extractor import FEATURE_NAMES, extract_features
from detection.ml_detector import CLASSES, RandomForestDetector
from detection.rule_detector import RuleBasedDetector
from evaluation.benchmark import compare_detectors, generate_eval_samples, jsr_sweep
from simulation.signal_simulator import OFDMSimulator


def test_extracted_features_are_finite():
    sim = OFDMSimulator()
    grid = sim.generate_batch(batch_size=1, attack_type="BARRAGE", seed=7)[0]
    feats = extract_features(grid)
    assert set(feats.keys()) == set(FEATURE_NAMES)
    for name, value in feats.items():
        assert np.isfinite(value), f"Feature {name} is not finite: {value}"


def test_simulator_reproducible_and_independent_mode():
    sim = OFDMSimulator()
    g1 = sim.generate_batch(batch_size=1, attack_type="NARROWBAND", mode="baseline", seed=99)
    g2 = sim.generate_batch(batch_size=1, attack_type="NARROWBAND", mode="baseline", seed=99)
    assert torch.allclose(g1, g2)

    g_ind = sim.generate_batch(batch_size=1, attack_type="PILOT", mode="independent_channel", seed=99)
    assert g_ind.shape == (1, 14, 128)
    assert torch.isfinite(g_ind.abs()).all()


def test_simulator_invalid_mode_raises():
    sim = OFDMSimulator()
    with pytest.raises(ValueError):
        sim.generate_batch(batch_size=1, mode="invalid_mode")


def test_rf_save_load_and_valid_labels(tmp_path):
    sim = OFDMSimulator()
    X_rows = []
    y_rows = []
    for atk in CLASSES:
        batch = sim.generate_batch(batch_size=4, attack_type=atk, seed=11)
        for i in range(4):
            feats = extract_features(batch[i])
            X_rows.append([feats[k] for k in FEATURE_NAMES])
            y_rows.append(atk)

    model_path = tmp_path / "rf_test.joblib"
    det = RandomForestDetector(n_estimators=10, max_depth=4, random_state=42, model_path=model_path)
    det.train(np.array(X_rows), np.array(y_rows))
    det.save()

    loaded = RandomForestDetector(model_path=model_path)
    loaded.load()
    sample_feats = extract_features(sim.generate_batch(batch_size=1, attack_type="CLEAN", seed=5)[0])
    pred = loaded.predict(sample_feats)
    assert pred["attack_type"] in CLASSES


def test_evaluation_pipeline_smoke():
    sim = OFDMSimulator()
    rule_det = RuleBasedDetector()
    samples = generate_eval_samples(sim, channel_type="AWGN", frames_per_class=4, seed=123)
    comp = compare_detectors(rule_det, rule_det, samples)
    assert len(comp) == 2
    assert 0.0 <= comp[0]["fpr"] <= 1.0

    sweep = jsr_sweep(sim, rule_det, channel_type="AWGN", jsr_values=(0.0, 5.0), frames_per_attack=2, clean_frames=4)
    assert len(sweep) == 2
    for row in sweep:
        assert 0.0 <= row["detection_rate"] <= 1.0
        assert 0.0 <= row["fpr"] <= 1.0
