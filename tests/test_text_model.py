import pytest
import torch

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def text_model_and_tokenizer():
    from src.text.model import DistilRoBERTaEmotionClassifier, get_tokenizer

    tokenizer = get_tokenizer("distilroberta-base")
    model = DistilRoBERTaEmotionClassifier(
        model_name="distilroberta-base", num_classes=7, freeze_base_layers=3
    )
    model.eval()
    return model, tokenizer


def test_text_model_forward_shape(text_model_and_tokenizer):
    model, tokenizer = text_model_and_tokenizer
    from src.text.model import tokenize_batch

    encoded = tokenize_batch(["I need help immediately, there's smoke everywhere"], tokenizer, max_length=32)
    with torch.no_grad():
        out = model(encoded["input_ids"], encoded["attention_mask"])
    assert out["logits"].shape == (1, 7)


def test_text_model_frozen_layers_have_no_grad(text_model_and_tokenizer):
    model, _ = text_model_and_tokenizer
    frozen_params = [p for p in model.encoder.embeddings.parameters()]
    assert all(not p.requires_grad for p in frozen_params)


def test_predict_proba_sums_to_one(text_model_and_tokenizer):
    model, tokenizer = text_model_and_tokenizer
    from src.text.model import tokenize_batch

    encoded = tokenize_batch(["Everything is fine, thank you"], tokenizer, max_length=32)
    proba = model.predict_proba(encoded["input_ids"], encoded["attention_mask"])
    assert torch.allclose(proba.sum(dim=-1), torch.ones(1), atol=1e-5)
