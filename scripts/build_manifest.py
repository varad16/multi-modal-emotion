#!/usr/bin/env python
"""Builds a manifest CSV (audio_path,text,label) from a directory structure:

    data_root/
      <emotion_label>/
        clip001.wav
        clip001.txt     # transcript, same basename as the audio file
        clip002.wav
        clip002.txt
        ...

Also supports a flat CSV input (e.g. exported from a labeling tool) via
--from-csv, in which case it just validates and copies/renames columns to
the (audio_path, text, label) schema.

Usage:
    python scripts/build_manifest.py --data-root data/raw --output data/manifest.csv
    python scripts/build_manifest.py --split --train-frac 0.7 --val-frac 0.15
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from pathlib import Path

from src.config import EMOTION_LABELS

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a"}


def build_from_directory(data_root: str) -> list[dict]:
    rows = []
    root = Path(data_root)
    for label_dir in sorted(root.iterdir()):
        if not label_dir.is_dir():
            continue
        label = label_dir.name
        if label not in EMOTION_LABELS:
            print(f"[warn] skipping directory '{label}' -- not in EMOTION_LABELS {EMOTION_LABELS}")
            continue
        for audio_file in sorted(label_dir.iterdir()):
            if audio_file.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            transcript_file = audio_file.with_suffix(".txt")
            text = transcript_file.read_text().strip() if transcript_file.exists() else ""
            rows.append({"audio_path": str(audio_file), "text": text, "label": label})
    return rows


def split_and_write(rows: list[dict], output_dir: str, train_frac: float, val_frac: float, seed: int = 42):
    random.Random(seed).shuffle(rows)
    n = len(rows)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    splits = {
        "train": rows[:n_train],
        "val": rows[n_train : n_train + n_val],
        "test": rows[n_train + n_val :],
    }
    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_rows in splits.items():
        path = os.path.join(output_dir, f"{split_name}.csv")
        write_csv(split_rows, path)
        print(f"Wrote {len(split_rows)} rows to {path}")


def write_csv(rows: list[dict], path: str):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["audio_path", "text", "label"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="Directory of <label>/<clip>.wav + .txt files")
    parser.add_argument("--output-dir", default="data", help="Where to write train/val/test.csv")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = build_from_directory(args.data_root)
    print(f"Found {len(rows)} labeled utterances across {len(set(r['label'] for r in rows))} classes")
    split_and_write(rows, args.output_dir, args.train_frac, args.val_frac, args.seed)


if __name__ == "__main__":
    main()
