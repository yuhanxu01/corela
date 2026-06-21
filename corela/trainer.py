from __future__ import annotations

import os
import random
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

from .config import TrainConfig
from .data import MixedOCRDataset, collate_batch
from .grpo import compute_grpo_loss
from .reward import RewardScorer


def train(cfg: TrainConfig) -> None:
    cfg.validate()
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path)
    added_tokens = 0
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            added_tokens = tokenizer.add_special_tokens({"pad_token": "<pad>"})
    image_processor = AutoImageProcessor.from_pretrained(cfg.model_path)

    model = VisionEncoderDecoderModel.from_pretrained(cfg.model_path).to(device)
    ref_model = VisionEncoderDecoderModel.from_pretrained(cfg.model_path).to(device)
    if added_tokens:
        model.decoder.resize_token_embeddings(len(tokenizer))
        ref_model.decoder.resize_token_embeddings(len(tokenizer))
    patch_special_token_ids(model, tokenizer)
    patch_special_token_ids(ref_model, tokenizer)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    dataset = MixedOCRDataset(cfg, tokenizer, image_processor)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=partial(collate_batch, pad_token_id=tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    total_update_steps = max(1, (len(loader) * cfg.epochs) // cfg.grad_accum)
    warmup_steps = int(total_update_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_update_steps)
    scorer = RewardScorer(cfg)

    global_step = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(cfg.epochs):
        progress = tqdm(loader, desc=f"epoch {epoch + 1}/{cfg.epochs}")
        for micro_step, batch in enumerate(progress, start=1):
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device) if batch["labels"] is not None else None

            loss_parts: list[torch.Tensor] = []
            if labels is not None and any(batch["has_target"]):
                sft_loss = model(pixel_values=pixel_values, labels=labels).loss
                loss_parts.append(cfg.sft_weight * sft_loss)

            grpo = compute_grpo_loss(
                model=model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                pixel_values=pixel_values,
                targets=batch["targets"],
                has_target=batch["has_target"],
                cfg=cfg,
                scorer=scorer,
            )
            loss_parts.append(cfg.grpo_weight * grpo.loss)

            pseudo_ce = compute_pseudo_ce(model, tokenizer, pixel_values, grpo, batch["has_target"], cfg, device)
            if pseudo_ce is not None:
                loss_parts.append(cfg.pseudo_ce_weight * pseudo_ce)

            loss = sum(loss_parts)
            (loss / cfg.grad_accum).backward()

            if micro_step % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if cfg.log_every_steps > 0 and global_step % cfg.log_every_steps == 0:
                    progress.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

                if cfg.save_every_steps > 0 and global_step % cfg.save_every_steps == 0:
                    save_checkpoint(model, tokenizer, image_processor, cfg.output_dir, f"step-{global_step}")

    save_checkpoint(model, tokenizer, image_processor, cfg.output_dir, "final")


def compute_pseudo_ce(model, tokenizer, pixel_values, grpo, has_target: list[bool], cfg: TrainConfig, device):
    chosen_pixels: list[torch.Tensor] = []
    chosen_labels: list[torch.Tensor] = []
    for idx, supervised in enumerate(has_target):
        if supervised:
            continue
        best_idx = grpo.best_indices[idx]
        best_reward = grpo.rewards[idx][best_idx]
        best_detail = grpo.details[idx][best_idx]
        if best_reward < cfg.pseudo_ce_min_reward or not best_detail.syntax_ok:
            continue
        chosen_pixels.append(pixel_values[idx])
        chosen_labels.append(torch.tensor(grpo.candidate_ids[idx][best_idx], dtype=torch.long))

    if not chosen_labels:
        return None
    labels = torch.nn.utils.rnn.pad_sequence(chosen_labels, batch_first=True, padding_value=tokenizer.pad_token_id)
    labels[labels == tokenizer.pad_token_id] = -100
    labels = labels.to(device)
    pixels = torch.stack(chosen_pixels, dim=0).to(device)
    return model(pixel_values=pixels, labels=labels).loss


def save_checkpoint(model, tokenizer, image_processor, output_dir: str, name: str) -> None:
    path = os.path.join(output_dir, name)
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    image_processor.save_pretrained(path)


def patch_special_token_ids(model, tokenizer) -> None:
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    start_id = tokenizer.bos_token_id
    if start_id is None:
        start_id = tokenizer.cls_token_id
    if start_id is None:
        start_id = eos_id
    if start_id is None:
        start_id = pad_id
    model.config.pad_token_id = pad_id
    model.config.eos_token_id = eos_id
    if getattr(model.config, "decoder_start_token_id", None) is None:
        model.config.decoder_start_token_id = start_id
    if hasattr(model, "generation_config"):
        model.generation_config.pad_token_id = pad_id
        model.generation_config.eos_token_id = eos_id
        if model.generation_config.decoder_start_token_id is None:
            model.generation_config.decoder_start_token_id = model.config.decoder_start_token_id


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

