from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TrainConfig
from .latex import check_latex, latex_tokens, normalized_entropy


@dataclass(frozen=True)
class RewardDetail:
    total: float
    syntax_ok: bool
    gate: str
    reason: str = ""


class RewardScorer:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg

    def supervised(self, pred: str, target: str) -> RewardDetail:
        syntax = check_latex(pred)
        if not syntax.ok:
            return RewardDetail(-self._syntax_penalty(syntax.reasons, has_target=True), False, "syntax", syntax.reasons[0])

        bleu = token_bleu(pred, target)
        edit_sim = token_edit_similarity(pred, target)
        length_score = length_similarity(len(latex_tokens(pred)), len(latex_tokens(target)))
        entropy_score = self._entropy_reward(pred)
        w = self.cfg.entropy_reward_weight
        base = 0.25 + 0.30 * bleu + 0.30 * edit_sim + 0.15 * length_score
        return RewardDetail((1.0 - w) * base + w * entropy_score, True, "ok")

    def unsupervised(self, pred: str, peers: list[str]) -> RewardDetail:
        syntax = check_latex(pred)
        if not syntax.ok:
            return RewardDetail(-self._syntax_penalty(syntax.reasons, has_target=False), False, "syntax", syntax.reasons[0])

        tokens = latex_tokens(pred)
        structure = structure_score(tokens)
        length_score = length_window_score(len(tokens), lo=8, hi=256, soft_lo=4, soft_hi=384)
        peer_score = peer_consistency(pred, peers)
        entropy_score = self._entropy_reward(pred)
        w = self.cfg.entropy_reward_weight
        base = (
            0.14
            + self.cfg.structure_reward_weight * structure
            + self.cfg.peer_reward_weight * peer_score
            + self.cfg.length_reward_weight * length_score
        )
        return RewardDetail((1.0 - w) * base + w * entropy_score, True, "ok")

    def _entropy_reward(self, text: str) -> float:
        h = normalized_entropy(text)
        if self.cfg.entropy_lo <= h <= self.cfg.entropy_hi:
            return 1.0
        distance = self.cfg.entropy_lo - h if h < self.cfg.entropy_lo else h - self.cfg.entropy_hi
        if distance <= 0.10:
            return 1.0 - 2.0 * distance / 0.10
        return -1.0

    @staticmethod
    def _syntax_penalty(reasons: tuple[str, ...], has_target: bool) -> float:
        base = 0.45 if has_target else 0.55
        penalty = base + 0.08 * max(0, len(reasons) - 1)
        for reason in reasons:
            if "left" in reason or "right" in reason:
                penalty += 0.16
            elif "environment" in reason or "begin" in reason or "end" in reason:
                penalty += 0.22
            elif "repeated" in reason:
                penalty += 0.30
            elif "parse" in reason or "brace" in reason:
                penalty += 0.20
            else:
                penalty += 0.12
        return min(penalty, 0.95 if has_target else 1.05)


def token_bleu(pred: str, ref: str, max_n: int = 4) -> float:
    pred_tokens = latex_tokens(pred)
    ref_tokens = latex_tokens(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    brevity = min(1.0, len(pred_tokens) / max(len(ref_tokens), 1))
    logs: list[float] = []
    for n in range(1, max_n + 1):
        pred_ngrams = ngrams(pred_tokens, n)
        ref_ngrams = ngrams(ref_tokens, n)
        if not pred_ngrams:
            break
        clipped = sum(min(count, ref_ngrams.get(gram, 0)) for gram, count in pred_ngrams.items())
        precision = clipped / max(sum(pred_ngrams.values()), 1)
        if precision <= 0:
            break
        logs.append(float(np.log(precision)))
    if not logs:
        return 0.0
    return float(brevity * np.exp(sum(logs) / len(logs)))


def ngrams(tokens: list[str], n: int) -> dict[tuple[str, ...], int]:
    out: dict[tuple[str, ...], int] = {}
    for idx in range(0, len(tokens) - n + 1):
        gram = tuple(tokens[idx : idx + n])
        out[gram] = out.get(gram, 0) + 1
    return out


def token_edit_similarity(pred: str, ref: str) -> float:
    pred_tokens = latex_tokens(pred)
    ref_tokens = latex_tokens(ref)
    if not ref_tokens:
        return 0.0
    return 1.0 - min(edit_distance(pred_tokens, ref_tokens) / len(ref_tokens), 1.0)


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        cur = [i]
        for j, token_b in enumerate(b, start=1):
            cost = 0 if token_a == token_b else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def length_similarity(pred_len: int, ref_len: int) -> float:
    if ref_len <= 0:
        return 0.0
    ratio = pred_len / ref_len
    if 0.5 <= ratio <= 2.0:
        return 1.0
    if 0.2 <= ratio <= 3.0:
        return 0.5
    return 0.0


def length_window_score(value: int, lo: int, hi: int, soft_lo: int, soft_hi: int) -> float:
    if lo <= value <= hi:
        return 1.0
    if soft_lo <= value <= soft_hi:
        return 0.5
    return 0.0


def structure_score(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    score = 0.0
    if 5 <= len(tokens) <= 500:
        score += 0.4
    elif 3 <= len(tokens) <= 1000:
        score += 0.15
    math_tokens = {"\\frac", "\\sum", "\\int", "\\sqrt", "\\lim", "\\partial", "^", "_", "=", "+", "-"}
    if sum(1 for token in tokens if token in math_tokens) >= 2:
        score += 0.3
    score += 0.3 * min(len(set(tokens)) / max(len(tokens), 1) / 0.3, 1.0)
    return min(score, 1.0)


def peer_consistency(pred: str, peers: list[str]) -> float:
    others = [peer for peer in peers if peer != pred]
    if not others:
        return 0.0
    scores = [0.5 * token_bleu(pred, peer) + 0.5 * token_edit_similarity(pred, peer) for peer in others]
    return float(np.mean(scores))

