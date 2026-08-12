"""DistilRoBERTa-based text emotion classifier.

Pipeline: raw transcript text --> tokenizer --> DistilRoBERTa encoder -->
pooled [CLS]-equivalent representation (mean-pooled over the last hidden
state, masked for padding) --> MLP classifier head -> softmax over
EMOTION_LABELS.

The first `freeze_base_layers` transformer layers are frozen by default to
reduce overfitting on smaller emotion-labeled datasets while still allowing
the upper layers to adapt to the emergency-call domain.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class MeanPooling(nn.Module):
    """Attention-mask-aware mean pooling over token embeddings."""

    def forward(self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        summed = torch.sum(token_embeddings * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts


class DistilRoBERTaEmotionClassifier(nn.Module):
    def __init__(
        self,
        model_name: str = "distilroberta-base",
        num_classes: int = 7,
        hidden_dim: int = 768,
        classifier_hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_base_layers: int = 3,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self._freeze_layers(freeze_base_layers)

        self.pooling = MeanPooling()
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def _freeze_layers(self, n_layers: int) -> None:
        if n_layers <= 0:
            return
        # DistilRoBERTa exposes its transformer stack at encoder.encoder.layer
        if hasattr(self.encoder, "embeddings"):
            for param in self.encoder.embeddings.parameters():
                param.requires_grad = False
        layers = getattr(getattr(self.encoder, "encoder", None), "layer", None)
        if layers is not None:
            for layer in list(layers)[:n_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = outputs.last_hidden_state  # (batch, seq_len, hidden_dim)
        pooled = self.pooling(token_embeddings, attention_mask)  # (batch, hidden_dim)
        logits = self.classifier(pooled)
        return {"logits": logits, "representation": pooled}

    def predict_proba(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)["logits"]
            return F.softmax(logits, dim=-1)


def get_tokenizer(model_name: str = "distilroberta-base"):
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_batch(
    texts,
    tokenizer,
    max_length: int = 128,
):
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
