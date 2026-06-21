"""Run both comparison checkpoints on testdata.parquet and print samples + edit similarity.

Usage:
    python tools/infer_testdata.py --weights-dir weights --data testdata.parquet --limit 8
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

# Reuse the exact preprocessing the trainer uses, so inference matches training.
from corela.data import resize_pad, load_image
from corela.reward import token_edit_similarity


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference smoke test on testdata.parquet.")
    p.add_argument("--weights-dir", default="weights")
    p.add_argument("--data", default="testdata.parquet")
    p.add_argument("--models", default="sft_baseline,rl_best")
    p.add_argument("--limit", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--image-size", type=int, default=512)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"device: {device}")

    frame = pd.read_parquet(args.data)
    if args.limit > 0:
        frame = frame.head(args.limit)
    samples = [
        (load_image(row["image"]), str(row.get("text", "") or ""))
        for _, row in frame.iterrows()
    ]

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    for name in names:
        path = Path(args.weights_dir) / name
        if not path.is_dir():
            print(f"[skip] missing {path}")
            continue
        print(f"\n=== {name} ({path}) ===")
        tokenizer = AutoTokenizer.from_pretrained(path)
        image_processor = AutoImageProcessor.from_pretrained(path)
        # Weights are stored fp16; the image processor emits fp32, so load the model in fp32
        # to avoid conv-layer dtype mismatch on CPU/MPS. (Matches trainer behavior after fix.)
        model = VisionEncoderDecoderModel.from_pretrained(path, torch_dtype=torch.float32).to(device).eval()

        sims: list[float] = []
        for img, gt in samples:
            canvas = resize_pad(img, args.image_size)
            pixel_values = image_processor(canvas, do_resize=False, return_tensors="pt").pixel_values.to(device)
            with torch.no_grad():
                out = model.generate(
                    pixel_values=pixel_values,
                    max_new_tokens=args.max_new_tokens,
                    num_beams=1,
                    do_sample=False,
                )
            text = tokenizer.decode(out[0], skip_special_tokens=True).strip()
            sim = token_edit_similarity(text, gt) if gt else 0.0
            sims.append(sim)
            print(f"  edit_sim={sim:.3f}")
            print(f"    pred: {text[:140]!r}")
            print(f"    gt:   {gt[:140]!r}")
        if sims:
            mean = sum(sims) / len(sims)
            print(f"  mean edit_sim over {len(sims)} samples: {mean:.3f}")


if __name__ == "__main__":
    main()
