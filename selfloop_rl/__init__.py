"""SelfLoop-RL: Folding Explicit Chain-of-Thought into Latent Loops."""

from .rewards import (
    check_math_main,
    clean_decoded_text,
    compute_dcsd_kl,
    compute_selfloop_rewards,
    compute_think_stats,
)

__all__ = [
    "check_math_main",
    "clean_decoded_text",
    "compute_dcsd_kl",
    "compute_selfloop_rewards",
    "compute_think_stats",
]
