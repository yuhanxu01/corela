"""CoreLa: syntax-aware RL fine-tuning components for image-to-LaTeX OCR."""

from .config import TrainConfig
from .reward import RewardDetail, RewardScorer
from .trainer import train

__all__ = ["RewardDetail", "RewardScorer", "TrainConfig", "train"]

