from __future__ import annotations

import glob
import io
import os
import random
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .config import TrainConfig
from .latex import normalize_latex


@dataclass
class OCRSample:
    image: Any
    text: str | None
    has_target: bool


class MixedOCRDataset(Dataset):
    def __init__(self, cfg: TrainConfig, tokenizer, image_processor):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.samples = load_samples(cfg)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        image = resize_pad(load_image(sample.image), self.cfg.image_size)
        pixel_values = self.image_processor(image, do_resize=False, return_tensors="pt").pixel_values.squeeze(0)

        labels = None
        text = normalize_latex(sample.text or "")
        if sample.has_target and text:
            ids = self.tokenizer(text, max_length=self.cfg.max_length, truncation=True, add_special_tokens=True).input_ids
            labels = torch.tensor(ids, dtype=torch.long)

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "target": text,
            "has_target": sample.has_target and labels is not None,
        }


def load_samples(cfg: TrainConfig) -> list[OCRSample]:
    supervised = read_parquet_dir(cfg.supervised_dir, has_target=True)
    unsupervised = read_parquet_dir(cfg.unsupervised_dir, has_target=False)
    rng = random.Random(cfg.seed)
    rng.shuffle(supervised)
    rng.shuffle(unsupervised)

    if not supervised and not unsupervised:
        raise ValueError("No training samples were found.")
    if not supervised:
        return unsupervised
    if not unsupervised:
        return supervised

    total = len(supervised) + len(unsupervised)
    n_supervised = int(total * cfg.supervised_ratio)
    n_unsupervised = total - n_supervised
    mixed = repeat_to_length(supervised, n_supervised) + repeat_to_length(unsupervised, n_unsupervised)
    rng.shuffle(mixed)
    return mixed


def read_parquet_dir(path: str, has_target: bool) -> list[OCRSample]:
    if not path:
        return []
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    samples: list[OCRSample] = []
    for file_path in files:
        frame = pd.read_parquet(file_path)
        if "image" not in frame.columns:
            continue
        for _, row in frame.iterrows():
            text = normalize_latex(row.get("text", "")) if has_target else None
            if has_target and not text:
                continue
            samples.append(OCRSample(image=row["image"], text=text, has_target=has_target))
    return samples


def repeat_to_length(items: list[OCRSample], length: int) -> list[OCRSample]:
    if length <= 0 or not items:
        return []
    return [items[i % len(items)] for i in range(length)]


def load_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path"):
            return Image.open(value["path"]).convert("RGB")
    raise ValueError(f"Unsupported image value: {type(value)!r}")


def resize_pad(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    scale = size / max(width, height)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image.resize(new_size, Image.Resampling.LANCZOS), ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas


def collate_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
    label_items = [item["labels"] for item in batch]
    valid_labels = [item for item in label_items if item is not None]
    labels = None
    if valid_labels:
        max_len = max(int(item.numel()) for item in valid_labels)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for idx, item in enumerate(label_items):
            if item is not None:
                labels[idx, : item.numel()] = item
    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "targets": [item["target"] for item in batch],
        "has_target": [bool(item["has_target"]) for item in batch],
    }

