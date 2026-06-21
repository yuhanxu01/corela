from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TrainConfig:
    model_path: str
    supervised_dir: str
    unsupervised_dir: str
    output_dir: str

    image_size: int = 512
    max_length: int = 512
    max_new_tokens: int = 512

    epochs: int = 1
    batch_size: int = 1
    grad_accum: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.01
    max_grad_norm: float = 1.0

    n_candidates: int = 6
    temperature: float = 1.0
    top_p: float = 0.95
    std_floor: float = 0.02
    advantage_clip: float = 5.0
    ppo_clip: float = 0.2

    sft_weight: float = 0.5
    grpo_weight: float = 0.5
    kl_weight: float = 0.08
    entropy_weight: float = 0.008
    pseudo_ce_weight: float = 0.15
    pseudo_ce_min_reward: float = 0.35

    entropy_lo: float = 0.75
    entropy_hi: float = 0.99
    entropy_reward_weight: float = 0.08
    peer_reward_weight: float = 0.22
    structure_reward_weight: float = 0.28
    length_reward_weight: float = 0.12

    supervised_ratio: float = 0.5
    num_workers: int = 0
    seed: int = 233
    save_every_steps: int = 0
    log_every_steps: int = 20

    def validate(self) -> None:
        if self.n_candidates < 2:
            raise ValueError("n_candidates must be at least 2 for group-relative advantages.")
        if not 0.0 <= self.supervised_ratio <= 1.0:
            raise ValueError("supervised_ratio must be in [0, 1].")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if self.grad_accum < 1:
            raise ValueError("grad_accum must be positive.")

