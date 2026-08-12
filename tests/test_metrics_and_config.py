import numpy as np

from src.utils.metrics import compute_metrics, get_confusion_matrix
from src.utils.config_loader import load_config
from src.config import NUM_CLASSES


def test_compute_metrics_perfect_predictions():
    y_true = np.array([0, 1, 2, 3, 4, 5, 6])
    y_pred = y_true.copy()
    metrics = compute_metrics(y_true, y_pred)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0


def test_compute_metrics_imperfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = compute_metrics(y_true, y_pred)
    assert 0.0 < metrics["accuracy"] < 1.0


def test_confusion_matrix_shape():
    y_true = np.random.randint(0, NUM_CLASSES, 50)
    y_pred = np.random.randint(0, NUM_CLASSES, 50)
    cm = get_confusion_matrix(y_true, y_pred)
    assert cm.shape == (NUM_CLASSES, NUM_CLASSES)


def test_load_default_config():
    cfg = load_config("configs/default.yaml")
    assert cfg.audio.sample_rate == 16000
    assert cfg.text.model_name == "distilroberta-base"
    assert cfg.fusion.audio_weight + cfg.fusion.text_weight == 1.0
    assert cfg.train.batch_size == 32
