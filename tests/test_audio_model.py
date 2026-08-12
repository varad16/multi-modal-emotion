import torch

from src.audio.model import AdditiveAttention, CNNBiLSTMAttentionAudioModel


def test_additive_attention_output_shapes():
    batch, time, hidden = 4, 20, 64
    attn = AdditiveAttention(hidden_dim=hidden, attention_dim=32)
    sequence = torch.randn(batch, time, hidden)
    context, weights = attn(sequence)
    assert context.shape == (batch, hidden)
    assert weights.shape == (batch, time)
    # attention weights should sum to ~1 across time for each batch item
    assert torch.allclose(weights.sum(dim=-1), torch.ones(batch), atol=1e-5)


def test_audio_model_forward_without_wav2vec2():
    batch, time, feat_dim, num_classes = 2, 300, 65, 7
    model = CNNBiLSTMAttentionAudioModel(input_dim=feat_dim, num_classes=num_classes, use_wav2vec2=False)
    acoustic = torch.randn(batch, time, feat_dim)
    out = model(acoustic)
    assert out["logits"].shape == (batch, num_classes)
    assert out["attention_weights"].shape[0] == batch


def test_audio_model_forward_with_wav2vec2():
    batch, time, feat_dim, num_classes = 2, 300, 65, 7
    w2v_time, w2v_dim = 50, 768
    model = CNNBiLSTMAttentionAudioModel(
        input_dim=feat_dim, num_classes=num_classes, use_wav2vec2=True, wav2vec2_dim=w2v_dim
    )
    acoustic = torch.randn(batch, time, feat_dim)
    wav2vec2 = torch.randn(batch, w2v_time, w2v_dim)
    out = model(acoustic, wav2vec2)
    assert out["logits"].shape == (batch, num_classes)


def test_audio_model_predict_proba_sums_to_one():
    batch, time, feat_dim, num_classes = 3, 100, 65, 7
    model = CNNBiLSTMAttentionAudioModel(input_dim=feat_dim, num_classes=num_classes, use_wav2vec2=False)
    acoustic = torch.randn(batch, time, feat_dim)
    proba = model.predict_proba(acoustic)
    assert torch.allclose(proba.sum(dim=-1), torch.ones(batch), atol=1e-5)
