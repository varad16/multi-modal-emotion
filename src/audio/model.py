"""CNN-BiLSTM-Attention model for speech emotion recognition.

Pipeline: frame-level acoustic features (T, F) -->
  1D-CNN stack (local spectro-temporal pattern extraction, downsamples T)
  --> BiLSTM (models longer-range temporal/prosodic dynamics)
  --> additive (Bahdanau-style) attention (learns which frames -- e.g. a
      raised-pitch, high-energy segment -- matter most for the utterance-
      level emotion label)
  --> linear classifier head -> softmax over EMOTION_LABELS

Optionally fuses in Wav2Vec2 embeddings as a second input stream, pooled
and concatenated with the attended acoustic representation before the
classifier head.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, pool: int = 2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.bn = nn.BatchNorm1d(out_channels)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, channels, time)
        return self.pool(F.relu(self.bn(self.conv(x))))


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention over a BiLSTM's output sequence."""

    def __init__(self, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self, sequence: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        sequence: (batch, time, hidden_dim)
        mask: (batch, time) with 1 for valid frames, 0 for padding
        Returns: (context_vector: (batch, hidden_dim), attn_weights: (batch, time))
        """
        energy = self.score(torch.tanh(self.proj(sequence))).squeeze(-1)  # (batch, time)
        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(energy, dim=-1)  # (batch, time)
        context = torch.bmm(weights.unsqueeze(1), sequence).squeeze(1)  # (batch, hidden_dim)
        return context, weights


class CNNBiLSTMAttentionAudioModel(nn.Module):
    def __init__(
        self,
        input_dim: int = 65,
        num_classes: int = 7,
        cnn_channels=(64, 128, 256),
        lstm_hidden_dim: int = 128,
        lstm_layers: int = 2,
        attention_dim: int = 128,
        dropout: float = 0.3,
        use_wav2vec2: bool = True,
        wav2vec2_dim: int = 768,
    ):
        super().__init__()
        self.use_wav2vec2 = use_wav2vec2

        # --- CNN front-end over handcrafted acoustic features ---
        conv_blocks = []
        in_ch = input_dim
        for out_ch in cnn_channels:
            conv_blocks.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.cnn = nn.Sequential(*conv_blocks)

        # --- BiLSTM over CNN output sequence ---
        self.lstm = nn.LSTM(
            input_size=cnn_channels[-1],
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden_dim * 2

        self.attention = AdditiveAttention(lstm_out_dim, attention_dim)

        # --- Optional Wav2Vec2 stream: mean-pool over time, project down ---
        fusion_dim = lstm_out_dim
        if use_wav2vec2:
            self.w2v_proj = nn.Sequential(
                nn.Linear(wav2vec2_dim, lstm_out_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            fusion_dim = lstm_out_dim * 2

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, num_classes),
        )

    def forward(
        self,
        acoustic_features: torch.Tensor,  # (batch, T, input_dim)
        wav2vec2_features: Optional[torch.Tensor] = None,  # (batch, T', 768)
        lengths: Optional[torch.Tensor] = None,  # (batch,) valid frame counts, pre-CNN
    ) -> dict:
        x = acoustic_features.transpose(1, 2)  # -> (batch, input_dim, T)
        x = self.cnn(x)  # -> (batch, channels, T_reduced)
        x = x.transpose(1, 2)  # -> (batch, T_reduced, channels)

        lstm_out, _ = self.lstm(x)  # (batch, T_reduced, lstm_out_dim)
        context, attn_weights = self.attention(lstm_out)  # (batch, lstm_out_dim)

        representation = context
        if self.use_wav2vec2 and wav2vec2_features is not None:
            pooled_w2v = wav2vec2_features.mean(dim=1)  # mean-pool over time
            w2v_repr = self.w2v_proj(pooled_w2v)
            representation = torch.cat([context, w2v_repr], dim=-1)

        representation = self.dropout(representation)
        logits = self.classifier(representation)

        return {"logits": logits, "attention_weights": attn_weights, "representation": representation}

    def predict_proba(self, *args, **kwargs) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(*args, **kwargs)["logits"]
            return F.softmax(logits, dim=-1)
