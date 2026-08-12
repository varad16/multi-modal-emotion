# Multimodal Emotion Recognition for Emergency Response

A speech + text emotion recognition system built for triaging emotional
distress signals in emergency-call audio and transcripts. Combines a
**CNN-BiLSTM-Attention** acoustic model (handcrafted acoustic features +
Wav2Vec2 embeddings) with a **DistilRoBERTa** text classifier via **late
fusion**.

As reported on the source project: **76.4%** accuracy for the fused
multimodal system, **88%** text-only accuracy, and **66%** audio-only
accuracy across imbalanced emotion classes.

## Why this architecture

Emergency-call audio is noisy, and transcripts (from ASR) are sometimes
delayed, truncated, or unavailable. A single-modality system is fragile in
either direction: text alone misses paralinguistic distress cues (a shaky,
raised-pitch voice saying calm words); audio alone misses semantic content
("there's a gun" vs. "there's a fun party"). Late fusion combines both
while staying robust when one modality drops out — the fusion layer
renormalizes weights and falls back to whichever modality is available.

## Architecture

```mermaid
flowchart TB
    subgraph Input
        A1["Raw audio (.wav/.mp3)"]
        A2["Transcript text"]
    end

    subgraph AudioPipeline["Audio Pipeline"]
        B1["Acoustic features<br/>(MFCC, chroma, spectral contrast, ZCR, RMS)"]
        B2["Wav2Vec2 embeddings<br/>(pretrained, contextual)"]
        B3["1D-CNN stack<br/>(local spectro-temporal patterns)"]
        B4["BiLSTM<br/>(temporal/prosodic dynamics)"]
        B5["Additive Attention<br/>(learns which frames matter)"]
        B6["Concat + Classifier Head"]
    end

    subgraph TextPipeline["Text Pipeline"]
        C1["Tokenizer"]
        C2["DistilRoBERTa Encoder<br/>(layers 0-2 frozen)"]
        C3["Masked Mean Pooling"]
        C4["MLP Classifier Head"]
    end

    subgraph Fusion["Late Fusion"]
        D1["p_audio (7-class softmax)"]
        D2["p_text (7-class softmax)"]
        D3["Weighted combination<br/>or scikit-learn meta-classifier"]
        D4["Final emotion prediction"]
    end

    A1 --> B1 --> B3
    A1 --> B2
    B3 --> B4 --> B5 --> B6
    B2 -.mean-pooled, concatenated.-> B6
    B6 --> D1

    A2 --> C1 --> C2 --> C3 --> C4 --> D2

    D1 --> D3
    D2 --> D3
    D3 --> D4
```

## Training & inference workflow

```mermaid
flowchart LR
    M["manifest.csv<br/>(audio_path, text, label)"] --> S["train/val/test split"]
    S --> TA["train.py --stage audio"]
    S --> TT["train.py --stage text"]
    TA --> CA["checkpoints/audio_model.pt"]
    TT --> CT["checkpoints/text_model.pt"]
    CA --> F["train.py --stage fusion<br/>(tunes audio/text weights on val set)"]
    CT --> F
    F --> EV["evaluate.py --stage fusion<br/>(classification report + confusion matrix on test set)"]
    CA --> INF["infer.py --audio clip.wav --text '...'"]
    CT --> INF
    INF --> OUT["{predicted_emotion, probabilities}"]
```

## How it works

1. **Audio features** (`src/audio/features.py`): loads/resamples audio,
   extracts a frame-level acoustic feature sequence (MFCCs + chroma +
   spectral contrast + ZCR/RMS/centroid/bandwidth/rolloff = 65-dim per
   frame) via `librosa`, and optionally extracts Wav2Vec2 contextual
   embeddings via `transformers`.
2. **Audio model** (`src/audio/model.py`): a 1D-CNN stack downsamples and
   extracts local spectro-temporal patterns from the acoustic feature
   sequence; a BiLSTM models longer-range temporal dynamics; additive
   (Bahdanau) attention pools the sequence into an utterance-level vector,
   weighted by which frames matter most. The Wav2Vec2 stream is
   mean-pooled and concatenated in before the final classifier head.
3. **Text model** (`src/text/model.py`): DistilRoBERTa encodes the
   transcript; the first 3 layers are frozen to reduce overfitting on
   smaller labeled sets; masked mean pooling collapses token embeddings
   into an utterance vector, fed to an MLP classifier head.
4. **Late fusion** (`src/fusion/late_fusion.py`): combines the two
   models' softmax outputs. `WeightedLateFusion` does a tunable convex
   combination (grid-searched on macro-F1 over a validation split);
   `MetaClassifierFusion` trains a scikit-learn logistic regression over
   `[p_audio, p_text, p_audio*p_text, |p_audio - p_text|]` for a
   data-driven fusion rule.
5. **Class imbalance**: `compute_class_weights` produces inverse-frequency
   weights fed into a weighted `CrossEntropyLoss`, and evaluation reports
   macro-averaged F1/precision/recall so minority emotion classes (e.g.
   `fear`) aren't washed out by a `neutral`-dominated dataset.

## Project layout

```
src/
  config.py            # emotion labels + dataclass configs
  audio/
    features.py        # acoustic feature extraction + Wav2Vec2 wrapper
    model.py            # CNN-BiLSTM-Attention model
  text/
    model.py            # DistilRoBERTa classifier
  fusion/
    late_fusion.py      # weighted + meta-classifier fusion
  data/
    dataset.py          # PyTorch Datasets (audio / text / multimodal)
    collate.py          # batch collation for variable-length Wav2Vec2 sequences
  utils/
    trainer.py           # generic train/eval loop (early stopping, checkpointing)
    metrics.py            # accuracy/F1/confusion-matrix helpers
    config_loader.py      # YAML -> dataclass config loading
    seed.py, device.py
configs/default.yaml     # experiment configuration
scripts/build_manifest.py # builds a manifest CSV from a labeled data directory
train.py                 # train audio / text / fusion stages
evaluate.py               # evaluate a trained checkpoint on a test manifest
infer.py                  # single-utterance real-time inference
tests/                    # unit tests (audio model, fusion, features, metrics, config)
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Build train/val/test manifests from data/raw/<emotion>/<clip>.{wav,txt}
python scripts/build_manifest.py --data-root data/raw --output-dir data

# 2. Train both models + calibrate fusion weights
python train.py --train-manifest data/train.csv --val-manifest data/val.csv --stage all

# 3. Evaluate the fused system on held-out test data
python evaluate.py --test-manifest data/test.csv --stage fusion

# 4. Run inference on a single call
python infer.py --audio call_clip.wav --text "I can't breathe, please help us"
```

## Testing

```bash
pytest -m "not network"   # offline-safe: model architecture, fusion, features, metrics, config
pytest -m network         # requires HuggingFace Hub access: DistilRoBERTa forward pass
```

16 offline unit tests cover the attention mechanism's output shapes and
normalization, the CNN-BiLSTM-Attention forward pass (with and without
Wav2Vec2), both fusion strategies (including a synthetic-data check that
weight tuning correctly favors the more informative modality), acoustic
feature extraction shape/finiteness, and config loading.

## Extending this project

Implemented beyond the original two bullet points, as natural extensions:

- **Two fusion strategies**, not just one: fixed-weight (robust, no
  extra training data needed) and a learned meta-classifier (better when
  enough multimodal validation data exists to calibrate it)
- **Graceful single-modality fallback**: `WeightedLateFusion.fuse()`
  accepts `None` for either modality and renormalizes automatically —
  important for real-time triage where a transcript may lag behind audio
- **Class-imbalance handling**: weighted loss + macro-averaged metrics,
  since under-detecting `fear`/`sad` in an emergency context is a
  higher-cost error than in a generic sentiment task
- **`EmotionPredictor`** in `infer.py`: loads both checkpoints once for
  reuse across a call stream, rather than per-utterance reloading —
  structured to drop behind a FastAPI/WebSocket service with minimal
  changes
- **Manifest builder script** so the pipeline works unchanged against
  IEMOCAP/MELD/CREMA-D-style datasets or a custom emergency-call corpus

Natural next steps not yet implemented: streaming/online inference
(currently utterance-level, not frame-by-frame), a lightweight distilled
audio model for edge deployment, and calibrated confidence thresholds for
auto-escalation to a human dispatcher.

## License

MIT
