import pytest
from simulation.signal_simulator import OFDMSimulator
from detection.feature_extractor import FEATURE_NAMES, extract_features
from detection.rule_detector import RuleBasedDetector
from evaluation.metrics import compute_binary_metrics, compute_multiclass_metrics


def test_feature_extractor_keys():
    sim = OFDMSimulator()
    grid = sim.generate_batch(batch_size=1, channel_type="AWGN", attack_type="CLEAN", seed=42)[0]
    feats = extract_features(grid)
    assert set(feats.keys()) == set(FEATURE_NAMES)


@pytest.mark.parametrize("attack", ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"])
def test_rule_detector_awgn(attack):
    sim = OFDMSimulator()
    det = RuleBasedDetector()
    grid = sim.generate_batch(batch_size=1, channel_type="AWGN", attack_type=attack, jsr_db=10.0, seed=42)[0]
    res = det.predict(extract_features(grid))
    assert res["attack_type"] == attack
    if attack == "CLEAN":
        assert res["binary_result"] == "NORMAL"
    else:
        assert res["binary_result"] == "INTRUSION DETECTED"


def test_binary_and_multiclass_metrics():
    y_true = ["CLEAN", "BARRAGE", "PILOT", "NARROWBAND"]
    y_pred = ["CLEAN", "BARRAGE", "BARRAGE", "NARROWBAND"]
    b = compute_binary_metrics(y_true, y_pred, [0.1, 0.1, 0.1, 0.1])
    assert b["tp"] == 3 and b["tn"] == 1 and b["fp"] == 0 and b["fn"] == 0
    m = compute_multiclass_metrics(y_true, y_pred)
    assert abs(m["accuracy"] - 0.75) < 1e-6


def test_missing_ml_model_raises(tmp_path):
    from detection.ml_detector import RandomForestDetector
    det = RandomForestDetector(model_path=tmp_path / "does_not_exist.joblib")
    try:
        det.load()
        assert False, "Expected FileNotFoundError when model file is missing"
    except FileNotFoundError:
        pass


def test_feature_vector_ordering():
    from detection.feature_extractor import FEATURE_NAMES, features_to_vector
    sample = {name: float(i) for i, name in enumerate(FEATURE_NAMES)}
    shuffled = dict(reversed(list(sample.items())))
    vec = features_to_vector(shuffled)
    assert list(vec) == [float(i) for i in range(len(FEATURE_NAMES))]
