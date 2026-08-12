"""Multimodal Emotion Recognition for Emergency Response.

Combines speech (Wav2Vec2 + acoustic features -> CNN-BiLSTM-Attention) and
text (DistilRoBERTa embeddings) emotion recognition pipelines via late
fusion, targeting real-time triage of distress signals in 911/emergency
call transcripts and audio.
"""

__version__ = "1.0.0"
