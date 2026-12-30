cat << 'EOF' >> ~/6g-wids/tests/test_detection.py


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
EOF
