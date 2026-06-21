from __future__ import annotations

import argparse

from .config import TrainConfig
from .trainer import train


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CoreLa syntax-aware GRPO for image-to-LaTeX OCR.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--supervised-dir", default="")
    parser.add_argument("--unsupervised-dir", default="")
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--n-candidates", type=int, default=6)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--supervised-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=233)
    parser.add_argument("--save-every-steps", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        model_path=args.model_path,
        supervised_dir=args.supervised_dir,
        unsupervised_dir=args.unsupervised_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        n_candidates=args.n_candidates,
        max_new_tokens=args.max_new_tokens,
        max_length=args.max_length,
        image_size=args.image_size,
        supervised_ratio=args.supervised_ratio,
        seed=args.seed,
        save_every_steps=args.save_every_steps,
    )
    train(cfg)


if __name__ == "__main__":
    main()

