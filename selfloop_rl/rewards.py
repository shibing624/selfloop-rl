"""SelfLoop-RL verifiable math rewards, non-saturated length shaping, and bounded DCSD KL."""

from __future__ import annotations

import math
import re
from typing import Any

import torch

_BOXED_RE = re.compile(r"\\boxed\{")
_STRIP_SPECIAL_RE = re.compile(r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_of_text\|>")


def clean_decoded_text(txt: str) -> str:
    return _STRIP_SPECIAL_RE.sub("", txt or "")


def check_math_main(solution_str: str, ground_truth: str) -> tuple[bool, str]:
    from math_verify import parse as mv_parse, verify as mv_verify

    text = solution_str or ""
    if "</think>" in text:
        body = text.split("</think>")[-1].strip()
    else:
        body = text.strip()
    if not body:
        return False, "empty"
    if len(body) > 20000:
        body = body[-20000:]
    if not _BOXED_RE.search(body) and _BOXED_RE.search(text):
        body = text[-20000:]
    try:
        gold_str = f"\\boxed{{{ground_truth}}}" if "\\boxed" not in str(ground_truth) else str(ground_truth)
        gold = mv_parse(gold_str, parsing_timeout=5)
        pred = mv_parse(body, parsing_timeout=5)
        return bool(mv_verify(gold, pred, timeout_seconds=5)), "ok"
    except Exception as e:
        return False, f"err:{type(e).__name__}"


def compute_think_stats(resp_ids: list[int], text: str, end_think_id: int | None) -> dict[str, Any]:
    if end_think_id is not None and end_think_id in resp_ids:
        idx = resp_ids.index(end_think_id)
        return {
            "has_end_think": True,
            "think_tokens": idx,
            "answer_tokens": len(resp_ids) - idx - 1,
            "total_tokens": len(resp_ids),
        }
    has_end = "</think>" in text
    return {
        "has_end_think": has_end,
        "think_tokens": len(resp_ids),
        "answer_tokens": 0,
        "total_tokens": len(resp_ids),
    }


def compute_selfloop_rewards(
    group: list[dict[str, Any]],
    *,
    is_short: bool = True,
    target_think_tokens: int = 600,
    len_ramp_tokens: int = 2000,
    len_alpha: float = 0.35,
    len_beta: float = 0.35,
    min_correct_reward: float = 0.55,
    max_correct_reward: float = 1.35,
    unclosed_correct_reward: float = 0.25,
    adv_norm: str = "std",
) -> list[dict[str, Any]]:
    """Compute SelfLoop-RL rewards and group-relative advantages for one prompt rollout group.

    Each item in ``group`` must provide ``correct`` (float/bool), ``think_tokens`` (int),
    and ``has_end_think`` (bool).
    """
    corr_lens = [x["think_tokens"] for x in group if float(x["correct"]) > 0.5 and x["has_end_think"]]
    mu_l = sum(corr_lens) / len(corr_lens) if corr_lens else 0.0
    var_l = sum((l - mu_l) ** 2 for l in corr_lens) / len(corr_lens) if len(corr_lens) >= 2 else 0.0
    std_l = math.sqrt(var_l)

    out: list[dict[str, Any]] = []
    ramp = float(len_ramp_tokens if len_ramp_tokens > 0 else target_think_tokens)
    for x in group:
        corr = float(x["correct"])
        if not is_short:
            r_val = corr
        elif corr < 0.5:
            r_val = 0.0
        elif not x["has_end_think"]:
            r_val = float(unclosed_correct_reward)
        else:
            rel = (
                max(-1.5, min(1.5, (x["think_tokens"] - mu_l) / (std_l + 50.0)))
                if len(corr_lens) >= 2
                else 0.0
            )
            abs_pen = min(
                1.0,
                max(0.0, x["think_tokens"] - target_think_tokens) / max(1.0, ramp),
            )
            r_val = max(
                float(min_correct_reward),
                min(float(max_correct_reward), 1.0 - float(len_alpha) * rel - float(len_beta) * abs_pen),
            )
        item = dict(x)
        item["reward"] = float(r_val)
        out.append(item)

    mean_r = sum(x["reward"] for x in out) / max(1, len(out))
    std_r = math.sqrt(sum((x["reward"] - mean_r) ** 2 for x in out) / max(1, len(out)))
    for x in out:
        adv = x["reward"] - mean_r
        if adv_norm == "std":
            adv = adv / (std_r + 1e-4)
        x["advantage"] = float(adv)
    return out


def compute_dcsd_kl(
    log_probs_teacher: torch.Tensor,
    log_probs_student: torch.Tensor,
    *,
    kl_clamp_max: float = 10.0,
) -> torch.Tensor:
    """Clamped token-level forward KL(p_teacher || p_student) for Depth-Cross Self-Distillation."""
    probs_t = log_probs_teacher.exp()
    kl_tok = (probs_t * (log_probs_teacher - log_probs_student)).sum(dim=-1)
    return torch.clamp(kl_tok, 0.0, float(kl_clamp_max))
