"""Generic training loop shared by the audio and text model trainers.

Kept model-agnostic via a `forward_fn(model, batch, device) -> logits`
callback, so the same loop drives both CNNBiLSTMAttentionAudioModel and
DistilRoBERTaEmotionClassifier without duplicating the epoch/early-stopping/
checkpointing logic.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from src.utils.metrics import compute_metrics

logger = logging.getLogger(__name__)


@dataclass
class TrainState:
    best_val_f1: float = -1.0
    best_epoch: int = -1
    epochs_without_improvement: int = 0
    history: list = field(default_factory=list)


def linear_warmup_schedule(optimizer, num_training_steps: int, warmup_ratio: float):
    warmup_steps = int(num_training_steps * warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (num_training_steps - step) / max(1, num_training_steps - warmup_steps))

    return LambdaLR(optimizer, lr_lambda)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    forward_fn: Callable[[nn.Module, dict, torch.device], torch.Tensor],
    device: torch.device,
    epochs: int = 30,
    lr: float = 2e-5,
    weight_decay: float = 1e-4,
    warmup_ratio: float = 0.1,
    grad_clip_norm: float = 1.0,
    early_stopping_patience: int = 5,
    class_weights: Optional[torch.Tensor] = None,
    checkpoint_path: Optional[str] = None,
) -> TrainState:
    model.to(device)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
    num_training_steps = epochs * len(train_loader)
    scheduler = linear_warmup_schedule(optimizer, num_training_steps, warmup_ratio)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    state = TrainState()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = forward_fn(model, batch, device)
            labels = batch["label"].to(device)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item() * labels.size(0)
        train_loss /= len(train_loader.dataset)

        val_loss, val_metrics = evaluate_model(model, val_loader, forward_fn, device, criterion)
        state.history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **val_metrics})

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f | val_macro_f1=%.4f",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["macro_f1"],
        )

        if val_metrics["macro_f1"] > state.best_val_f1:
            state.best_val_f1 = val_metrics["macro_f1"]
            state.best_epoch = epoch
            state.epochs_without_improvement = 0
            if checkpoint_path:
                os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(
                    "Saved new best checkpoint to %s (macro_f1=%.4f)", checkpoint_path, state.best_val_f1
                )
        else:
            state.epochs_without_improvement += 1
            if state.epochs_without_improvement >= early_stopping_patience:
                logger.info(
                    "Early stopping at epoch %d (no improvement for %d epochs)",
                    epoch,
                    early_stopping_patience,
                )
                break

    return state


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    forward_fn: Callable[[nn.Module, dict, torch.device], torch.Tensor],
    device: torch.device,
    criterion: Optional[nn.Module] = None,
):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            logits = forward_fn(model, batch, device)
            labels = batch["label"].to(device)
            if criterion is not None:
                total_loss += criterion(logits, labels).item() * labels.size(0)
            preds = torch.argmax(logits, dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    metrics = compute_metrics(y_true, y_pred)
    avg_loss = total_loss / len(loader.dataset) if criterion is not None else 0.0
    return avg_loss, metrics
