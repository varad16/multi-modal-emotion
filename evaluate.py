#!/usr/bin/env python
"""Evaluate a trained audio, text, or fused model on a held-out test manifest.

Usage:
    python evaluate.py --config configs/default.yaml --test-manifest data/test.csv \\
        --stage fusion --audio-checkpoint checkpoints/audio_model.pt \\
        --text-checkpoint checkpoints/text_model.pt
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.audio.features import Wav2Vec2FeatureExtractor
from src.audio.model import CNNBiLSTMAttentionAudioModel
from src.config import NUM_CLASSES
from src.data.collate import audio_collate_fn, multimodal_collate_fn
from src.data.dataset import AudioEmotionDataset, MultimodalEmotionDataset, TextEmotionDataset, load_manifest
from src.fusion.late_fusion import WeightedLateFusion
from src.text.model import DistilRoBERTaEmotionClassifier, get_tokenizer
from src.utils.config_loader import load_config
from src.utils.device import get_device
from src.utils.metrics import compute_metrics, full_report, get_confusion_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_audio(cfg, test_df, checkpoint_path, device):
    w2v_extractor = (
        Wav2Vec2FeatureExtractor(cfg.audio.wav2vec2_model_name, device=str(device))
        if cfg.audio.use_wav2vec2
        else None
    )
    test_ds = AudioEmotionDataset(
        test_df, cfg.audio.sample_rate, cfg.audio.max_duration_sec, cfg.audio.n_mfcc, w2v_extractor
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=audio_collate_fn
    )

    model = CNNBiLSTMAttentionAudioModel(
        input_dim=cfg.audio.acoustic_feature_dim,
        num_classes=NUM_CLASSES,
        cnn_channels=cfg.audio.cnn_channels,
        lstm_hidden_dim=cfg.audio.lstm_hidden_dim,
        lstm_layers=cfg.audio.lstm_layers,
        attention_dim=cfg.audio.attention_dim,
        dropout=cfg.audio.dropout,
        use_wav2vec2=cfg.audio.use_wav2vec2,
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            wav2vec2 = batch.get("wav2vec2")
            logits = model(
                batch["acoustic"].to(device), wav2vec2.to(device) if wav2vec2 is not None else None
            )["logits"]
            all_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            all_labels.append(batch["label"].numpy())

    y_pred, y_true = np.concatenate(all_preds), np.concatenate(all_labels)
    logger.info("=== Audio model results ===")
    logger.info("\n%s", full_report(y_true, y_pred))
    logger.info("Confusion matrix:\n%s", get_confusion_matrix(y_true, y_pred))
    return compute_metrics(y_true, y_pred)


def evaluate_text(cfg, test_df, checkpoint_path, device):
    tokenizer = get_tokenizer(cfg.text.model_name)
    test_ds = TextEmotionDataset(test_df, tokenizer, cfg.text.max_seq_length)
    test_loader = DataLoader(test_ds, batch_size=cfg.train.batch_size, shuffle=False)

    model = DistilRoBERTaEmotionClassifier(
        model_name=cfg.text.model_name,
        num_classes=NUM_CLASSES,
        classifier_hidden_dim=cfg.text.classifier_hidden_dim,
        dropout=cfg.text.dropout,
        freeze_base_layers=cfg.text.freeze_base_layers,
    )
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.to(device).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]
            all_preds.append(torch.argmax(logits, dim=-1).cpu().numpy())
            all_labels.append(batch["label"].numpy())

    y_pred, y_true = np.concatenate(all_preds), np.concatenate(all_labels)
    logger.info("=== Text model results ===")
    logger.info("\n%s", full_report(y_true, y_pred))
    logger.info("Confusion matrix:\n%s", get_confusion_matrix(y_true, y_pred))
    return compute_metrics(y_true, y_pred)


def evaluate_fusion(
    cfg, test_df, audio_checkpoint, text_checkpoint, device, audio_weight=None, text_weight=None
):
    tokenizer = get_tokenizer(cfg.text.model_name)
    w2v_extractor = (
        Wav2Vec2FeatureExtractor(cfg.audio.wav2vec2_model_name, device=str(device))
        if cfg.audio.use_wav2vec2
        else None
    )

    test_ds = MultimodalEmotionDataset(
        test_df,
        tokenizer,
        cfg.audio.sample_rate,
        cfg.audio.max_duration_sec,
        cfg.audio.n_mfcc,
        cfg.text.max_seq_length,
        wav2vec2_extractor=w2v_extractor,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=multimodal_collate_fn
    )

    audio_model = CNNBiLSTMAttentionAudioModel(
        input_dim=cfg.audio.acoustic_feature_dim,
        num_classes=NUM_CLASSES,
        cnn_channels=cfg.audio.cnn_channels,
        lstm_hidden_dim=cfg.audio.lstm_hidden_dim,
        lstm_layers=cfg.audio.lstm_layers,
        attention_dim=cfg.audio.attention_dim,
        dropout=cfg.audio.dropout,
        use_wav2vec2=cfg.audio.use_wav2vec2,
    )
    audio_model.load_state_dict(torch.load(audio_checkpoint, map_location=device))
    audio_model.to(device).eval()

    text_model = DistilRoBERTaEmotionClassifier(
        model_name=cfg.text.model_name,
        num_classes=NUM_CLASSES,
        classifier_hidden_dim=cfg.text.classifier_hidden_dim,
        dropout=cfg.text.dropout,
        freeze_base_layers=cfg.text.freeze_base_layers,
    )
    text_model.load_state_dict(torch.load(text_checkpoint, map_location=device))
    text_model.to(device).eval()

    all_audio_proba, all_text_proba, all_labels = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            wav2vec2 = batch.get("wav2vec2")
            a_logits = audio_model(
                batch["acoustic"].to(device), wav2vec2.to(device) if wav2vec2 is not None else None
            )["logits"]
            t_logits = text_model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]
            all_audio_proba.append(torch.softmax(a_logits, dim=-1).cpu().numpy())
            all_text_proba.append(torch.softmax(t_logits, dim=-1).cpu().numpy())
            all_labels.append(batch["label"].numpy())

    audio_proba = np.concatenate(all_audio_proba)
    text_proba = np.concatenate(all_text_proba)
    y_true = np.concatenate(all_labels)

    fusion = WeightedLateFusion(
        audio_weight if audio_weight is not None else cfg.fusion.audio_weight,
        text_weight if text_weight is not None else cfg.fusion.text_weight,
    )
    result = fusion.fuse(audio_proba, text_proba)

    logger.info(
        "=== Fused (multimodal) results — audio_w=%.2f text_w=%.2f ===",
        fusion.audio_weight,
        fusion.text_weight,
    )
    logger.info("\n%s", full_report(y_true, result.predictions))
    logger.info("Confusion matrix:\n%s", get_confusion_matrix(y_true, result.predictions))
    return compute_metrics(y_true, result.predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--stage", choices=["audio", "text", "fusion"], default="fusion")
    parser.add_argument("--audio-checkpoint", default="checkpoints/audio_model.pt")
    parser.add_argument("--text-checkpoint", default="checkpoints/text_model.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg.train.device)
    test_df = load_manifest(args.test_manifest)

    if args.stage == "audio":
        metrics = evaluate_audio(cfg, test_df, args.audio_checkpoint, device)
    elif args.stage == "text":
        metrics = evaluate_text(cfg, test_df, args.text_checkpoint, device)
    else:
        metrics = evaluate_fusion(cfg, test_df, args.audio_checkpoint, args.text_checkpoint, device)

    logger.info("Final metrics: %s", metrics)


if __name__ == "__main__":
    main()
