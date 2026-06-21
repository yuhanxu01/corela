from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent

MODELS = {
    "sft_baseline": WORKSPACE / "runs" / "standalone_pure_sft_async" / "final",
    "rl_best": WORKSPACE
    / "runs"
    / "ablation_20260418_025316"
    / "syntax_valid_anchor_graded_pseudo_ce"
    / "checkpoint-best-ned",
}


def copy_tree(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise FileNotFoundError(f"Missing checkpoint: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "training_state.json", "reference_model"))


def main() -> None:
    weights_dir = ROOT / "weights"
    weights_dir.mkdir(exist_ok=True)
    for name, src in MODELS.items():
        dst = weights_dir / name
        copy_tree(src, dst)
        print(f"copied {src} -> {dst}")


if __name__ == "__main__":
    main()

