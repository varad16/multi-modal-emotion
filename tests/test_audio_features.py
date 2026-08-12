import numpy as np

from src.audio.features import extract_acoustic_features


def test_extract_acoustic_features_shape():
    sample_rate = 16000
    duration_sec = 2.0
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Synthetic tone (440Hz) stands in for a real utterance -- exercises the
    # full librosa feature pipeline without needing a dataset on disk.
    waveform = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)

    features = extract_acoustic_features(waveform, sample_rate=sample_rate, n_mfcc=40)

    expected_dim = (
        40 + 12 + 7 + 1 + 1 + 1 + 1 + 1
    )  # mfcc + chroma + contrast + zcr + rms + centroid + bandwidth + rolloff
    assert features.ndim == 2
    assert features.shape[1] == expected_dim
    assert features.shape[0] > 0
    assert np.isfinite(features).all()


def test_extract_acoustic_features_silence_does_not_crash():
    sample_rate = 16000
    waveform = np.zeros(sample_rate * 1, dtype=np.float32)
    features = extract_acoustic_features(waveform, sample_rate=sample_rate, n_mfcc=40)
    assert np.isfinite(features).all()
