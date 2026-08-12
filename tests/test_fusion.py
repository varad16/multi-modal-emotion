import numpy as np

from src.fusion.late_fusion import MetaClassifierFusion, WeightedLateFusion


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def test_weighted_late_fusion_normalizes_weights():
    fusion = WeightedLateFusion(audio_weight=2.0, text_weight=2.0)
    assert abs(fusion.audio_weight - 0.5) < 1e-9
    assert abs(fusion.text_weight - 0.5) < 1e-9


def test_weighted_late_fusion_combines_probabilities():
    fusion = WeightedLateFusion(audio_weight=0.5, text_weight=0.5)
    audio_proba = np.array([[0.8, 0.1, 0.1]])
    text_proba = np.array([[0.2, 0.7, 0.1]])
    result = fusion.fuse(audio_proba, text_proba)
    expected = 0.5 * audio_proba + 0.5 * text_proba
    assert np.allclose(result.probabilities, expected)


def test_weighted_late_fusion_handles_missing_modality():
    fusion = WeightedLateFusion()
    audio_proba = np.array([[0.9, 0.05, 0.05]])
    result = fusion.fuse(audio_proba, None)
    assert np.array_equal(result.probabilities, audio_proba)
    assert result.predictions[0] == 0


def test_weighted_late_fusion_tune_weights_improves_or_matches_default():
    rng = np.random.default_rng(0)
    n, classes = 200, 4
    labels = rng.integers(0, classes, size=n)
    # Make text proba a noisy-but-informative signal correlated with the label.
    text_logits = np.eye(classes)[labels] * 3 + rng.normal(scale=0.5, size=(n, classes))
    audio_logits = rng.normal(scale=1.0, size=(n, classes))  # uninformative
    text_proba = _softmax(text_logits)
    audio_proba = _softmax(audio_logits)

    fusion = WeightedLateFusion(audio_weight=0.5, text_weight=0.5)
    fusion.tune_weights(audio_proba, text_proba, labels, step=0.1)
    # Given text is informative and audio is noise, tuning should favor text.
    assert fusion.text_weight >= fusion.audio_weight


def test_meta_classifier_fusion_fit_and_predict():
    rng = np.random.default_rng(1)
    n, classes = 100, 3
    labels = rng.integers(0, classes, size=n)
    audio_proba = _softmax(np.eye(classes)[labels] * 2 + rng.normal(scale=0.3, size=(n, classes)))
    text_proba = _softmax(np.eye(classes)[labels] * 2 + rng.normal(scale=0.3, size=(n, classes)))

    fusion = MetaClassifierFusion()
    fusion.fit(audio_proba, text_proba, labels)
    result = fusion.fuse(audio_proba, text_proba)
    assert result.predictions.shape == (n,)
    # Since both modalities are strongly correlated with the label, in-sample accuracy should be high.
    accuracy = (result.predictions == labels).mean()
    assert accuracy > 0.7


def test_meta_classifier_fusion_raises_before_fit():
    fusion = MetaClassifierFusion()
    audio_proba = np.array([[0.5, 0.5]])
    text_proba = np.array([[0.5, 0.5]])
    try:
        fusion.fuse(audio_proba, text_proba)
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass
