#!/usr/bin/env python
"""Train the audio model, text model, and (optionally) calibrate fusion weights.

Usage:
    python train.py --config configs/default.yaml --train-manifest data/train.csv \\
        --val-manifest data/val.csv --stage all

    --stage can be: audio | text | fusion | all
"""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.audio.features import Wav2Vec2FeatureExtractor
from src.audio.model import CNNBiLSTMAttentionAudioModel
from src.config import NUM_CLASSES
from src.data.collate import audio_collate_fn, multimodal_collate_fn
from src.data.dataset import AudioEmotionDataset, TextEmotionDataset, compute_class_weights, load_manifest
from src.fusion.late_fusion import WeightedLateFusion
from src.text.model import DistilRoBERTaEmotionClassifier, get_tokenizer
from src.utils.config_loader import load_config
from src.utils.device import get_device
from src.utils.metrics import full_report
from src.utils.seed import set_seed
from src.utils.trainer import train_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def audio_forward_fn(model, batch, device):
    acoustic = batch["acoustic"].to(device)
    wav2vec2 = batch.get("wav2vec2")
    wav2vec2 = wav2vec2.to(device) if wav2vec2 is not None else None
    return model(acoustic, wav2vec2)["logits"]


def text_forward_fn(model, batch, device):
    return model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]


def train_audio(cfg, train_df, val_df, device):
    logger.info("=== Training audio model (CNN-BiLSTM-Attention) ===")
    w2v_extractor = (
        Wav2Vec2FeatureExtractor(cfg.audio.wav2vec2_model_name, device=str(device))
        if cfg.audio.use_wav2vec2
        else None
    )

    train_ds = AudioEmotionDataset(
        train_df, cfg.audio.sample_rate, cfg.audio.max_duration_sec, cfg.audio.n_mfcc, w2v_extractor
    )
    val_ds = AudioEmotionDataset(
        val_df, cfg.audio.sample_rate, cfg.audio.max_duration_sec, cfg.audio.n_mfcc, w2v_extractor
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=audio_collate_fn, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=audio_collate_fn, num_workers=2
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

    class_weights = compute_class_weights(train_df) if cfg.train.class_balance else None
    ckpt_path = os.path.join(cfg.checkpoint_dir, "audio_model.pt")

    train_model(
        model,
        train_loader,
        val_loader,
        audio_forward_fn,
        device,
        epochs=cfg.train.epochs,
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        warmup_ratio=cfg.train.warmup_ratio,
        grad_clip_norm=cfg.train.grad_clip_norm,
        early_stopping_patience=cfg.train.early_stopping_patience,
        class_weights=class_weights,
        checkpoint_path=ckpt_path,
    )
    return model, ckpt_path


def train_text(cfg, train_df, val_df, device):
    logger.info("=== Training text model (DistilRoBERTa) ===")
    tokenizer = get_tokenizer(cfg.text.model_name)
    train_ds = TextEmotionDataset(train_df, tokenizer, cfg.text.max_seq_length)
    val_ds = TextEmotionDataset(val_df, tokenizer, cfg.text.max_seq_length)
    train_loader = DataLoader(train_ds, batch_size=cfg.train.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=cfg.train.batch_size, shuffle=False, num_workers=2)

    model = DistilRoBERTaEmotionClassifier(
        model_name=cfg.text.model_name,
        num_classes=NUM_CLASSES,
        classifier_hidden_dim=cfg.text.classifier_hidden_dim,
        dropout=cfg.text.dropout,
        freeze_base_layers=cfg.text.freeze_base_layers,
    )

    class_weights = compute_class_weights(train_df) if cfg.train.class_balance else None
    ckpt_path = os.path.join(cfg.checkpoint_dir, "text_model.pt")

    train_model(
        model,
        train_loader,
        val_loader,
        text_forward_fn,
        device,
        epochs=cfg.train.epochs,
        lr=cfg.train.learning_rate,
        weight_decay=cfg.train.weight_decay,
        warmup_ratio=cfg.train.warmup_ratio,
        grad_clip_norm=cfg.train.grad_clip_norm,
        early_stopping_patience=cfg.train.early_stopping_patience,
        class_weights=class_weights,
        checkpoint_path=ckpt_path,
    )
    return model, ckpt_path


def calibrate_fusion(cfg, audio_model, text_model, val_df, device):
    logger.info("=== Calibrating late-fusion weights on validation set ===")
    tokenizer = get_tokenizer(cfg.text.model_name)
    w2v_extractor = (
        Wav2Vec2FeatureExtractor(cfg.audio.wav2vec2_model_name, device=str(device))
        if cfg.audio.use_wav2vec2
        else None
    )

    from src.data.dataset import MultimodalEmotionDataset

    val_ds = MultimodalEmotionDataset(
        val_df,
        tokenizer,
        cfg.audio.sample_rate,
        cfg.audio.max_duration_sec,
        cfg.audio.n_mfcc,
        cfg.text.max_seq_length,
        wav2vec2_extractor=w2v_extractor,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=multimodal_collate_fn
    )

    audio_model.eval()
    text_model.eval()
    all_audio_proba, all_text_proba, all_labels = [], [], []
    with torch.no_grad():
        for batch in val_loader:
            a_logits = audio_model(
                batch["acoustic"].to(device), batch.get("wav2vec2", None) and batch["wav2vec2"].to(device)
            )["logits"]
            t_logits = text_model(batch["input_ids"].to(device), batch["attention_mask"].to(device))["logits"]
            all_audio_proba.append(torch.softmax(a_logits, dim=-1).cpu().numpy())
            all_text_proba.append(torch.softmax(t_logits, dim=-1).cpu().numpy())
            all_labels.append(batch["label"].numpy())

    audio_proba = np.concatenate(all_audio_proba)
    text_proba = np.concatenate(all_text_proba)
    labels = np.concatenate(all_labels)

    fusion = WeightedLateFusion(cfg.fusion.audio_weight, cfg.fusion.text_weight)
    fusion.tune_weights(audio_proba, text_proba, labels)
    result = fusion.fuse(audio_proba, text_proba)

    logger.info("Tuned fusion weights: audio=%.2f text=%.2f", fusion.audio_weight, fusion.text_weight)
    logger.info("\n%s", full_report(labels, result.predictions))
    return fusion


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest", required=True)
    parser.add_argument("--stage", choices=["audio", "text", "fusion", "all"], default="all")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    device = get_device(cfg.train.device)
    logger.info("Using device: %s", device)

    train_df = load_manifest(args.train_manifest)
    val_df = load_manifest(args.val_manifest)

    audio_model = text_model = None
    if args.stage in ("audio", "all"):
        audio_model, _ = train_audio(cfg, train_df, val_df, device)
    if args.stage in ("text", "all"):
        text_model, _ = train_text(cfg, train_df, val_df, device)
    if args.stage in ("fusion", "all") and audio_model is not None and text_model is not None:
        calibrate_fusion(cfg, audio_model, text_model, val_df, device)


if __name__ == "__main__":
    main()
