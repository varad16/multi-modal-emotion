"""Central configuration for the multimodal emotion recognition pipeline.

Values here mirror configs/default.yaml; the YAML is the source of truth for
experiment runs (see src/utils/config_loader.py), this module just gives
IDE-friendly typed defaults and is what quick scripts/tests import directly.
"""

from dataclasses import dataclass, field
from typing import List

# Canonical emotion label set (based on the union of classes used across
# IEMOCAP / MELD / CREMA-D style conversational emotion datasets). Emergency
# call triage in particular cares about distinguishing "fear"/"sad" (elevated
# risk) from "neutral"/"happy" (baseline), so the label set is kept small and
# behaviorally distinct rather than using a large fine-grained taxonomy.
EMOTION_LABELS: List[str] = [
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "disgust",
    "surprise",
]

LABEL2IDX = {label: i for i, label in enumerate(EMOTION_LABELS)}
IDX2LABEL = {i: label for label, i in LABEL2IDX.items()}
NUM_CLASSES = len(EMOTION_LABELS)


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    max_duration_sec: float = 6.0
    n_mfcc: int = 40
    n_mels: int = 128
    wav2vec2_model_name: str = "facebook/wav2vec2-base-960h"
    use_wav2vec2: bool = True
    acoustic_feature_dim: int = 65  # 40 MFCC + 12 chroma + 7 spectral contrast + 6 stats -> see features.py
    cnn_channels: List[int] = field(default_factory=lambda: [64, 128, 256])
    lstm_hidden_dim: int = 128
    lstm_layers: int = 2
    attention_dim: int = 128
    dropout: float = 0.3


@dataclass
class TextConfig:
    model_name: str = "distilroberta-base"
    max_seq_length: int = 128
    hidden_dim: int = 768
    classifier_hidden_dim: int = 256
    dropout: float = 0.3
    freeze_base_layers: int = 3  # freeze the first N transformer layers, fine-tune the rest


@dataclass
class FusionConfig:
    strategy: str = "weighted_late_fusion"  # or "meta_classifier"
    audio_weight: float = 0.4
    text_weight: float = 0.6
    meta_classifier: str = "logistic_regression"  # used when strategy == "meta_classifier"


@dataclass
class TrainConfig:
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 2e-5
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 5
    seed: int = 42
    device: str = "cuda"  # falls back to cpu automatically, see utils/device.py
    grad_clip_norm: float = 1.0
    class_balance: bool = True  # weighted loss for imbalanced emotion classes


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    text: TextConfig = field(default_factory=TextConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
