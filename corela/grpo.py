from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from .config import TrainConfig
from .latex import normalize_latex
from .reward import RewardDetail, RewardScorer


@dataclass
class GRPOBatch:
    loss: torch.Tensor
    candidate_ids: list[list[list[int]]]
    rewards: list[list[float]]
    details: list[list[RewardDetail]]
    best_indices: list[int]


def compute_grpo_loss(
    model,
    ref_model,
    tokenizer,
    pixel_values: torch.Tensor,
    targets: list[str],
    has_target: list[bool],
    cfg: TrainConfig,
    scorer: RewardScorer,
) -> GRPOBatch:
    device = pixel_values.device
    batch_size = pixel_values.size(0)
    group_size = cfg.n_candidates

    generated_ids = sample_candidate_ids(model, tokenizer, pixel_values, cfg)
    grouped_ids, grouped_texts, flat_ids = group_candidates(generated_ids, tokenizer, batch_size, group_size)
    labels = pad_sequence(flat_ids, batch_first=True, padding_value=-100).to(device)
    safe_labels = labels.masked_fill(labels.eq(-100), 0)
    mask = labels.ne(-100).float()

    candidate_pixels = pixel_values.repeat_interleave(group_size, dim=0)
    with torch.no_grad():
        ref_out = ref_model(pixel_values=candidate_pixels, labels=labels)
        ref_tok_logp, _, _ = sequence_logprob(ref_out.logits, safe_labels, labels, mask)

    out = model(pixel_values=candidate_pixels, labels=labels)
    tok_logp, row_logp, entropy = sequence_logprob(out.logits, safe_labels, labels, mask, include_entropy=True)
    old_row_logp = row_logp.detach()

    grouped_rewards, grouped_details, best_indices = score_groups(grouped_texts, targets, has_target, scorer)
    advantages = validity_gated_advantages(grouped_rewards, grouped_details, cfg).to(device)

    ratio = torch.exp(torch.clamp(row_logp - old_row_logp, min=-10.0, max=10.0))
    clipped = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip)
    policy_loss = -torch.min(ratio * advantages, clipped * advantages).mean()

    delta = torch.clamp(tok_logp - ref_tok_logp, min=-10.0, max=10.0)
    kl = ((torch.exp(delta) - delta - 1.0) * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
    loss = policy_loss + cfg.kl_weight * kl.mean() - cfg.entropy_weight * entropy.mean()

    return GRPOBatch(loss, grouped_ids, grouped_rewards, grouped_details, best_indices)


@torch.no_grad()
def sample_candidate_ids(model, tokenizer, pixel_values: torch.Tensor, cfg: TrainConfig) -> torch.Tensor:
    was_training = model.training
    model.eval()
    try:
        sequences = model.generate(
            pixel_values=pixel_values,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            num_return_sequences=cfg.n_candidates,
            num_beams=1,
        )
    finally:
        if was_training:
            model.train()

    start_id = getattr(model.config, "decoder_start_token_id", None)
    if start_id is not None and sequences.size(1) > 0 and torch.all(sequences[:, 0].eq(start_id)):
        sequences = sequences[:, 1:]
    return sequences


def group_candidates(generated_ids: torch.Tensor, tokenizer, batch_size: int, group_size: int):
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    grouped_ids: list[list[list[int]]] = []
    grouped_texts: list[list[str]] = []
    flat_ids: list[torch.Tensor] = []

    for batch_idx in range(batch_size):
        one_ids: list[list[int]] = []
        one_texts: list[str] = []
        for group_idx in range(group_size):
            row = batch_idx * group_size + group_idx
            ids = trim_ids(generated_ids[row].detach().cpu().tolist(), eos_id=eos_id, pad_id=pad_id)
            if not ids:
                ids = [eos_id or pad_id or 0]
            one_ids.append(ids)
            one_texts.append(normalize_latex(tokenizer.decode(ids, skip_special_tokens=True)))
            flat_ids.append(torch.tensor(ids, dtype=torch.long))
        grouped_ids.append(one_ids)
        grouped_texts.append(one_texts)
    return grouped_ids, grouped_texts, flat_ids


def trim_ids(ids: list[int], eos_id: int | None, pad_id: int | None) -> list[int]:
    if eos_id is not None and eos_id in ids:
        ids = ids[: ids.index(eos_id) + 1]
    if pad_id is not None:
        ids = [idx for idx in ids if idx != pad_id]
    return ids


def sequence_logprob(
    logits: torch.Tensor,
    safe_labels: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    include_entropy: bool = False,
):
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1).masked_fill(labels.eq(-100), 0.0)
    row_logp = tok_logp.sum(-1) / mask.sum(-1).clamp(min=1.0)
    if not include_entropy:
        return tok_logp, row_logp, torch.zeros_like(row_logp)
    tok_entropy = -(logp.exp() * logp).sum(dim=-1)
    row_entropy = (tok_entropy * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
    return tok_logp, row_logp, row_entropy


def score_groups(
    grouped_texts: list[list[str]],
    targets: list[str],
    has_target: list[bool],
    scorer: RewardScorer,
):
    grouped_rewards: list[list[float]] = []
    grouped_details: list[list[RewardDetail]] = []
    best_indices: list[int] = []

    for texts, target, supervised in zip(grouped_texts, targets, has_target):
        details = [scorer.supervised(text, target) for text in texts] if supervised else [scorer.unsupervised(text, texts) for text in texts]
        rewards = [detail.total for detail in details]
        grouped_rewards.append(rewards)
        grouped_details.append(details)
        best_indices.append(int(np.argmax(rewards)))
    return grouped_rewards, grouped_details, best_indices


def validity_gated_advantages(
    grouped_rewards: list[list[float]],
    grouped_details: list[list[RewardDetail]],
    cfg: TrainConfig,
) -> torch.Tensor:
    rows: list[float] = []
    for rewards, details in zip(grouped_rewards, grouped_details):
        reward_t = torch.tensor(rewards, dtype=torch.float32)
        std = torch.std(reward_t, unbiased=False).item()
        std = cfg.std_floor if not np.isfinite(std) or std < cfg.std_floor else std
        adv = torch.clamp((reward_t - reward_t.mean()) / std, -cfg.advantage_clip, cfg.advantage_clip)

        valid = torch.tensor([detail.syntax_ok for detail in details], dtype=torch.bool)
        if not bool(valid.any()):
            adv.zero_()
        else:
            adv = torch.where(valid, adv, torch.minimum(adv, torch.zeros_like(adv)))
        rows.extend(float(x) for x in adv)
    return torch.tensor(rows, dtype=torch.float32)

