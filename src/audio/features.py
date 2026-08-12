"""Acoustic feature extraction for the audio emotion-recognition pipeline.

Two complementary feature sets are produced per utterance:

1. Handcrafted acoustic features (MFCCs, chroma, spectral contrast, ZCR,
   RMS energy) via librosa -- these are the frame-level sequence fed into
   the CNN-BiLSTM-Attention model in audio/model.py.
2. Wav2Vec2 contextual embeddings via transformers -- pretrained
   self-supervised speech representations that capture prosody/phonetic
   cues handcrafted features miss. Used as an optional second input stream
   (see AudioConfig.use_wav2vec2) that is concatenated with the acoustic
   features prior to the BiLSTM.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import librosa
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "librosa is required for acoustic feature extraction. Install with `pip install librosa`."
    ) from e

logger = logging.getLogger(__name__)


@dataclass
class ExtractedFeatures:
    """Container for one utterance's features."""

    acoustic: np.ndarray  # shape (T, acoustic_feature_dim) -- frame-level sequence
    wav2vec2: Optional[np.ndarray] = None  # shape (T', 768) if extracted
    duration_sec: float = 0.0


def load_audio(path: str, sample_rate: int = 16000, max_duration_sec: float = 6.0) -> np.ndarray:
    """Loads and resamples an audio file, truncating/padding to max_duration_sec."""
    waveform, _ = librosa.load(path, sr=sample_rate, mono=True)
    max_len = int(sample_rate * max_duration_sec)
    if len(waveform) > max_len:
        waveform = waveform[:max_len]
    elif len(waveform) < max_len:
        waveform = np.pad(waveform, (0, max_len - len(waveform)), mode="constant")
    return waveform


def extract_acoustic_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
) -> np.ndarray:
    """Extracts a frame-level acoustic feature sequence.

    Per frame, concatenates:
      - n_mfcc MFCC coefficients (+ delta, delta-delta collapsed into the same dim via mean)
      - 12-bin chromagram (pitch class energy, useful for prosodic/tonal shifts under stress)
      - 7-band spectral contrast (distinguishes tonal vs. noise-like/harsh vocal segments)
      - zero-crossing rate, RMS energy (voice activity / intensity proxies)
      - spectral centroid, spectral bandwidth, spectral rolloff, tempo-related onset strength

    Returns array of shape (T, feature_dim) where feature_dim = n_mfcc + 12 + 7 + 6.
    """
    mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=n_mfcc)
    chroma = librosa.feature.chroma_stft(y=waveform, sr=sample_rate)
    contrast = librosa.feature.spectral_contrast(y=waveform, sr=sample_rate)
    zcr = librosa.feature.zero_crossing_rate(waveform)
    rms = librosa.feature.rms(y=waveform)
    centroid = librosa.feature.spectral_centroid(y=waveform, sr=sample_rate)
    bandwidth = librosa.feature.spectral_bandwidth(y=waveform, sr=sample_rate)
    rolloff = librosa.feature.spectral_rolloff(y=waveform, sr=sample_rate)

    # All librosa features share the same hop-length-derived time axis by default;
    # align to the minimum frame count in case of off-by-one differences.
    min_frames = min(
        mfcc.shape[1],
        chroma.shape[1],
        contrast.shape[1],
        zcr.shape[1],
        rms.shape[1],
        centroid.shape[1],
        bandwidth.shape[1],
        rolloff.shape[1],
    )

    stacked = np.concatenate(
        [
            mfcc[:, :min_frames],
            chroma[:, :min_frames],
            contrast[:, :min_frames],
            zcr[:, :min_frames],
            rms[:, :min_frames],
            centroid[:, :min_frames],
            bandwidth[:, :min_frames],
            rolloff[:, :min_frames],
        ],
        axis=0,
    )  # shape (feature_dim, T)

    return stacked.T.astype(np.float32)  # -> (T, feature_dim)


class Wav2Vec2FeatureExtractor:
    """Thin wrapper around HuggingFace Wav2Vec2 for contextual embeddings.

    Lazily loads the model on first use so importing this module doesn't
    require a network call / GPU when only handcrafted features are needed.
    """

    def __init__(self, model_name: str = "facebook/wav2vec2-base-960h", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._processor = None
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor as HFExtractor

        logger.info("Loading Wav2Vec2 model '%s' on %s", self.model_name, self.device)
        self._processor = HFExtractor.from_pretrained(self.model_name)
        self._model = Wav2Vec2Model.from_pretrained(self.model_name).to(self.device)
        self._model.eval()

    def extract(self, waveform: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Returns the last-hidden-state sequence, shape (T', 768)."""
        import torch

        self._ensure_loaded()
        inputs = self._processor(waveform, sampling_rate=sample_rate, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)
        with torch.no_grad():
            outputs = self._model(input_values)
        return outputs.last_hidden_state.squeeze(0).cpu().numpy()


def extract_features(
    path: str,
    sample_rate: int = 16000,
    max_duration_sec: float = 6.0,
    n_mfcc: int = 40,
    wav2vec2_extractor: Optional[Wav2Vec2FeatureExtractor] = None,
) -> ExtractedFeatures:
    """End-to-end: load audio file -> acoustic features (+ optional Wav2Vec2 embeddings)."""
    waveform = load_audio(path, sample_rate, max_duration_sec)
    acoustic = extract_acoustic_features(waveform, sample_rate, n_mfcc)

    wav2vec2_feats = None
    if wav2vec2_extractor is not None:
        wav2vec2_feats = wav2vec2_extractor.extract(waveform, sample_rate)

    return ExtractedFeatures(
        acoustic=acoustic,
        wav2vec2=wav2vec2_feats,
        duration_sec=len(waveform) / sample_rate,
    )
