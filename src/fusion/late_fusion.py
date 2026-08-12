"""Late fusion of the audio and text emotion-recognition pipelines.

Two strategies are implemented:

1. ``WeightedLateFusion`` -- a fixed (or tunable) convex combination of the
   two modalities' class probabilities: p_fused = w_a * p_audio + w_t * p_text.
   Simple, has no extra trainable parameters, and is robust when one
   modality is occasionally missing (e.g. no transcript available yet) --
   fall back to unimodal prediction by renormalizing weights.

2. ``MetaClassifierFusion`` -- trains a scikit-learn classifier (logistic
   regression by default) on the concatenation of [p_audio, p_text] (and
   optionally the two modalities' pooled hidden representations) as
   features, learning fusion weights per-class from data rather than a
   single global scalar. Typically outperforms fixed-weight fusion when
   enough labeled multimodal pairs are available for calibration.

Both operate purely on already-computed probabilities / logits, decoupling
fusion from the individual model architectures.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
import joblib


@dataclass
class FusionResult:
    probabilities: np.ndarray  # (N, num_classes)
    predictions: np.ndarray  # (N,)


class WeightedLateFusion:
    def __init__(self, audio_weight: float = 0.4, text_weight: float = 0.6):
        total = audio_weight + text_weight
        self.audio_weight = audio_weight / total
        self.text_weight = text_weight / total

    def fuse(
        self,
        audio_proba: Optional[np.ndarray],
        text_proba: Optional[np.ndarray],
    ) -> FusionResult:
        if audio_proba is None and text_proba is None:
            raise ValueError("At least one modality's probabilities must be provided")
        if audio_proba is None:
            fused = text_proba
        elif text_proba is None:
            fused = audio_proba
        else:
            fused = self.audio_weight * audio_proba + self.text_weight * text_proba
        preds = np.argmax(fused, axis=-1)
        return FusionResult(probabilities=fused, predictions=preds)

    def tune_weights(
        self,
        audio_proba: np.ndarray,
        text_proba: np.ndarray,
        labels: np.ndarray,
        step: float = 0.05,
    ) -> "WeightedLateFusion":
        """Grid-searches audio_weight in [0, 1] (text_weight = 1 - audio_weight)
        to maximize macro-F1 on a held-out validation split. Mutates and
        returns self with the best weights applied.
        """
        best_f1, best_w = -1.0, self.audio_weight
        w = 0.0
        while w <= 1.0 + 1e-9:
            fused = w * audio_proba + (1 - w) * text_proba
            preds = np.argmax(fused, axis=-1)
            f1 = f1_score(labels, preds, average="macro")
            if f1 > best_f1:
                best_f1, best_w = f1, w
            w += step
        self.audio_weight = best_w
        self.text_weight = 1 - best_w
        return self


class MetaClassifierFusion:
    """Trains a small scikit-learn meta-classifier over [p_audio || p_text]."""

    def __init__(self, classifier: str = "logistic_regression", **classifier_kwargs):
        if classifier != "logistic_regression":
            raise NotImplementedError(f"Unsupported meta classifier: {classifier}")
        self.model = LogisticRegression(max_iter=1000, class_weight="balanced", **classifier_kwargs)
        self._fitted = False

    @staticmethod
    def _build_features(audio_proba: np.ndarray, text_proba: np.ndarray) -> np.ndarray:
        # Concatenated probabilities + elementwise product/difference give the
        # meta-classifier a richer signal about modality agreement/disagreement.
        return np.concatenate(
            [audio_proba, text_proba, audio_proba * text_proba, np.abs(audio_proba - text_proba)],
            axis=-1,
        )

    def fit(
        self, audio_proba: np.ndarray, text_proba: np.ndarray, labels: np.ndarray
    ) -> "MetaClassifierFusion":
        features = self._build_features(audio_proba, text_proba)
        self.model.fit(features, labels)
        self._fitted = True
        return self

    def fuse(self, audio_proba: np.ndarray, text_proba: np.ndarray) -> FusionResult:
        if not self._fitted:
            raise RuntimeError("MetaClassifierFusion.fit() must be called before fuse()")
        features = self._build_features(audio_proba, text_proba)
        proba = self.model.predict_proba(features)
        preds = self.model.predict(features)
        return FusionResult(probabilities=proba, predictions=preds)

    def evaluate(self, audio_proba: np.ndarray, text_proba: np.ndarray, labels: np.ndarray) -> dict:
        result = self.fuse(audio_proba, text_proba)
        return {
            "accuracy": accuracy_score(labels, result.predictions),
            "macro_f1": f1_score(labels, result.predictions, average="macro"),
        }

    def save(self, path: str) -> None:
        joblib.dump(self.model, path)

    def load(self, path: str) -> "MetaClassifierFusion":
        self.model = joblib.load(path)
        self._fitted = True
        return self


def train_val_split_for_fusion(
    audio_proba: np.ndarray, text_proba: np.ndarray, labels: np.ndarray, val_size: float = 0.2, seed: int = 42
):
    """Convenience splitter so fusion calibration never leaks into the
    unimodal models' own held-out test sets.
    """
    idx = np.arange(len(labels))
    train_idx, val_idx = train_test_split(idx, test_size=val_size, random_state=seed, stratify=labels)
    return (
        (audio_proba[train_idx], text_proba[train_idx], labels[train_idx]),
        (audio_proba[val_idx], text_proba[val_idx], labels[val_idx]),
    )
