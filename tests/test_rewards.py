import torch

from selfloop_rl.rewards import compute_dcsd_kl, compute_selfloop_rewards, compute_think_stats


def test_compute_think_stats():
    stats_closed = compute_think_stats([10, 11, 12, 248069, 20, 21], "", end_think_id=248069)
    assert stats_closed["has_end_think"] is True
    assert stats_closed["think_tokens"] == 3
    assert stats_closed["answer_tokens"] == 2
    assert stats_closed["total_tokens"] == 6

    stats_open = compute_think_stats([10, 11, 12], "no end tag", end_think_id=248069)
    assert stats_open["has_end_think"] is False
    assert stats_open["think_tokens"] == 3
    assert stats_open["answer_tokens"] == 0


def test_selfloop_rewards_ordering_and_saturation():
    group = [
        {"correct": 1.0, "think_tokens": 500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 1200, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 2500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 3500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 4000, "has_end_think": False},
        {"correct": 0.0, "think_tokens": 400, "has_end_think": True},
    ]
    out = compute_selfloop_rewards(group, is_short=True, target_think_tokens=600, len_ramp_tokens=2000)
    assert out[0]["reward"] > out[1]["reward"] > out[2]["reward"]
    assert out[2]["reward"] >= 0.55
    assert out[4]["reward"] == 0.25  # unclosed penalty
    assert out[5]["reward"] == 0.0  # wrong answer
    assert abs(sum(x["advantage"] for x in out)) < 1e-6


def test_dcsd_kl_clamped():
    lp_t = torch.log_softmax(torch.tensor([[10.0, -10.0, -10.0]]), dim=-1)
    lp_s = torch.log_softmax(torch.tensor([[-10.0, 10.0, -10.0]]), dim=-1)
    kl = compute_dcsd_kl(lp_t, lp_s, kl_clamp_max=10.0)
    assert kl.shape == (1,)
    assert float(kl.item()) == 10.0
