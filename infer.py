#!/usr/bin/env python
"""Single-utterance inference: given an audio file (+ optional transcript),
predict the emotion label and probability distribution.

If no transcript is supplied, falls back to audio-only prediction
(re-normalized fusion weights) -- useful for real-time streaming triage
before a transcript is available from an ASR pass.

Usage:
    python infer.py --audio call_clip.wav --text "I can't breathe, please help us"
    python infer.py --audio call_clip.wav   # audio-only
"""

from __future__ import annotations

import argparse
import json
import logging

import torch

from src.audio.features import Wav2Vec2FeatureExtractor, extract_features
from src.audio.model import CNNBiLSTMAttentionAudioModel
from src.config import IDX2LABEL, NUM_CLASSES
from src.fusion.late_fusion import WeightedLateFusion
from src.text.model import DistilRoBERTaEmotionClassifier, get_tokenizer, tokenize_batch
from src.utils.config_loader import load_config
from src.utils.device import get_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class EmotionPredictor:
    """Loads both checkpoints once and exposes a simple .predict() call --
    intended to be instantiated once and reused across a stream of calls
    (e.g. wrapped by a FastAPI/WebSocket service for real-time triage)
    rather than re-loading models per utterance.
    """

    def __init__(self, config_path: str, audio_checkpoint: str, text_checkpoint: str):
        self.cfg = load_config(config_path)
        self.device = get_device(self.cfg.train.device)

        self.w2v_extractor = (
            Wav2Vec2FeatureExtractor(self.cfg.audio.wav2vec2_model_name, device=str(self.device))
            if self.cfg.audio.use_wav2vec2
            else None
        )

        self.audio_model = CNNBiLSTMAttentionAudioModel(
            input_dim=self.cfg.audio.acoustic_feature_dim,
            num_classes=NUM_CLASSES,
            cnn_channels=self.cfg.audio.cnn_channels,
            lstm_hidden_dim=self.cfg.audio.lstm_hidden_dim,
            lstm_layers=self.cfg.audio.lstm_layers,
            attention_dim=self.cfg.audio.attention_dim,
            dropout=self.cfg.audio.dropout,
            use_wav2vec2=self.cfg.audio.use_wav2vec2,
        )
        self.audio_model.load_state_dict(torch.load(audio_checkpoint, map_location=self.device))
        self.audio_model.to(self.device).eval()

        self.tokenizer = get_tokenizer(self.cfg.text.model_name)
        self.text_model = DistilRoBERTaEmotionClassifier(
            model_name=self.cfg.text.model_name,
            num_classes=NUM_CLASSES,
            classifier_hidden_dim=self.cfg.text.classifier_hidden_dim,
            dropout=self.cfg.text.dropout,
            freeze_base_layers=self.cfg.text.freeze_base_layers,
        )
        self.text_model.load_state_dict(torch.load(text_checkpoint, map_location=self.device))
        self.text_model.to(self.device).eval()

        self.fusion = WeightedLateFusion(self.cfg.fusion.audio_weight, self.cfg.fusion.text_weight)

    def predict(self, audio_path: str, text: str | None = None) -> dict:
        audio_proba = self._predict_audio_proba(audio_path)
        text_proba = self._predict_text_proba(text) if text else None

        result = self.fusion.fuse(audio_proba, text_proba)
        pred_idx = int(result.predictions[0])

        return {
            "predicted_emotion": IDX2LABEL[pred_idx],
            "probabilities": {IDX2LABEL[i]: float(p) for i, p in enumerate(result.probabilities[0])},
            "modalities_used": ["audio", "text"] if text else ["audio"],
        }

    def _predict_audio_proba(self, audio_path: str):
        features = extract_features(
            audio_path,
            self.cfg.audio.sample_rate,
            self.cfg.audio.max_duration_sec,
            self.cfg.audio.n_mfcc,
            self.w2v_extractor,
        )
        acoustic = torch.from_numpy(features.acoustic).float().unsqueeze(0).to(self.device)
        wav2vec2 = None
        if features.wav2vec2 is not None:
            wav2vec2 = torch.from_numpy(features.wav2vec2).float().unsqueeze(0).to(self.device)
        proba = self.audio_model.predict_proba(acoustic, wav2vec2)
        return proba.cpu().numpy()

    def _predict_text_proba(self, text: str):
        encoded = tokenize_batch([text], self.tokenizer, self.cfg.text.max_seq_length)
        proba = self.text_model.predict_proba(
            encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)
        )
        return proba.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--audio-checkpoint", default="checkpoints/audio_model.pt")
    parser.add_argument("--text-checkpoint", default="checkpoints/text_model.pt")
    parser.add_argument("--audio", required=True, help="Path to a .wav/.mp3/.flac audio file")
    parser.add_argument("--text", default=None, help="Optional transcript text")
    args = parser.parse_args()

    predictor = EmotionPredictor(args.config, args.audio_checkpoint, args.text_checkpoint)
    result = predictor.predict(args.audio, args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
