import importlib.util
from pathlib import Path

import pytest
import torch

from selfloop_rl.rewards import compute_selfloop_rewards

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_rl = _load("_test_rl_v21", "scripts/train_qwen4_selfloop.py")
_soup = _load("_test_soup_v21", "scripts/soup_qwen4_adapters.py")


def test_free_zone_reward_and_spr():
    grp = [
        {"correct": 1.0, "think_tokens": 500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 1000, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 2000, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 4000, "has_end_think": True},
        {"correct": 0.0, "think_tokens": 400, "has_end_think": True, "passed_tests": 3, "total_tests": 5},
        {"correct": 0.0, "think_tokens": 400, "has_end_think": True, "passed_tests": 0, "total_tests": 5},
    ]
    out = compute_selfloop_rewards(
        grp,
        is_short=True,
        target_think_tokens=1000,
        len_ramp_tokens=2000,
        min_correct_reward=0.75,
        unclosed_correct_reward=0.25,
        length_mode="free_zone",
        use_spr=True,
        spr_max_reward=0.35,
    )
    # Inside free zone: zero penalty
    assert out[0]["reward"] == 1.0
    assert out[1]["reward"] == 1.0
    # Smooth decay outside free zone, never below floor
    assert 0.75 < out[2]["reward"] < 1.0
    assert out[3]["reward"] == pytest.approx(0.75)
    # SPR strictly below BOTH unclosed_correct_reward (0.25) and min_correct_reward (0.75)
    assert 0.0 < out[4]["reward"] < 0.25
    assert out[5]["reward"] == 0.0
    assert out[3]["reward"] > out[4]["reward"]
    # SPR must NOT leak into is_short=False pure-accuracy control arm
    out_acc = compute_selfloop_rewards(
        grp, is_short=False, use_spr=True, spr_max_reward=0.35
    )
    assert out_acc[4]["reward"] == 0.0
    assert out_acc[0]["reward"] == 1.0


def test_aes_token_advantages_only_penalize_overlong_high_entropy_suffix():
    ent = torch.tensor([[1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 5.0, 0.1, 0.2, 9.9]])
    adv = _rl._compute_aes_token_advantages(
        1.0, ent, is_correct=True, t_ref=3, beta_aes=0.2, q_quantile=0.80, think_end_pos=8
    )
    # Prefix t < t_ref untouched even though entropy at t=2 is high
    assert torch.allclose(adv[:, :3], torch.ones(1, 3))
    # Low-entropy suffix untouched
    assert float(adv[0, 3].item()) == pytest.approx(1.0)
    # High-entropy thinking suffix penalized (t=6)
    assert float(adv[0, 6].item()) < 1.0
    # Answer region t >= think_end_pos (t=9, even with entropy 9.9) untouched
    assert float(adv[0, 9].item()) == pytest.approx(1.0)
    # Wrong or concise trajectory untouched
    adv_wrong = _rl._compute_aes_token_advantages(
        -1.0, ent, is_correct=False, t_ref=3, beta_aes=0.2, q_quantile=0.80
    )
    assert torch.allclose(adv_wrong, torch.full_like(ent, -1.0))
    adv_short = _rl._compute_aes_token_advantages(
        1.0, ent, is_correct=True, t_ref=20, beta_aes=0.2, q_quantile=0.80
    )
    assert torch.allclose(adv_short, torch.ones_like(ent))


def test_depth_loss_weights_balance_and_clamp():
    items = [
        {"num_passes": 3, "old_logp": torch.zeros(1, 100)},
        {"num_passes": 4, "old_logp": torch.zeros(1, 900)},
    ]
    ws = _rl._compute_depth_loss_weights(items, max_weight=3.0)
    # Weighted token mass equals unweighted token mass (1000.0)
    assert (ws[0] * 100.0 + ws[1] * 900.0) == pytest.approx(1000.0)
    assert ws[0] > ws[1]
    # Cross-rank global_tok_by_depth applies balance even if local batch has 1 depth
    ws_single = _rl._compute_depth_loss_weights(
        [{"num_passes": 3, "old_logp": torch.zeros(1, 100)}],
        global_tok_by_depth={3: 900.0, 4: 300.0},
    )
    assert ws_single[0] < 1.0


def test_online_fdr_sampler_weights_and_cooldown():
    s = _rl.OnlineFDRSampler(4, cooldown_steps=3, anchor_easy_weight=0.20)
    assert s.weight(0, 1) == 2.0  # unseen
    s.update(1, 3, 6, 1)  # p=0.50 -> peak frontier
    s.update(2, 6, 6, 1)  # p=1.0 -> easy mastered
    s.update(0, 0, 0, 1)  # empty observation ignored
    assert s.n_seen[0] == 0
    s.update(3, 0, 6, 1)
    s.update(3, 0, 6, 2)  # 2nd zero -> cooldown until step 5
    assert s.weight(1, 2) == pytest.approx(4.0)
    assert s.weight(2, 2) == pytest.approx(0.20)
    assert s.weight(3, 3) == pytest.approx(0.15)
    assert s.weight(3, 5) == pytest.approx(0.50)
    # Roundtrip persistence for resume
    s2 = _rl.OnlineFDRSampler(4)
    s2.load_state_dict(s.state_dict())
    assert s2.weight(1, 2) == pytest.approx(4.0)
    assert s2.weight(3, 3) == pytest.approx(0.15)


def test_exact_f64_qr_svd_lora_soup():
    torch.manual_seed(0)
    m, n, r = 64, 48, 8
    a1 = torch.randn(r, n, dtype=torch.float32) * 0.1
    b1 = torch.randn(m, r, dtype=torch.float32) * 0.1
    # Identical matrices should recover exact same delta
    a_same, b_same = _soup.svd_soup_lora_pair(a1, b1, a1, b1, alpha=0.5)
    assert torch.allclose(b_same @ a_same, b1 @ a1, atol=1e-5)
    # General pair: must match optimal rank-r SVD of 0.5*(B1A1 + B2A2)
    a2 = torch.randn(r, n, dtype=torch.float32) * 0.1
    b2 = torch.randn(m, r, dtype=torch.float32) * 0.1
    target = 0.5 * (b1.double() @ a1.double()) + 0.5 * (b2.double() @ a2.double())
    u, s, vh = torch.linalg.svd(target, full_matrices=False)
    opt_r = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
    a_out, b_out = _soup.svd_soup_lora_pair(a1, b1, a2, b2, alpha=0.5)
    assert torch.allclose((b_out.double() @ a_out.double()), opt_r, atol=1e-6)
    # Refuse silent rank drop when r > min(m, n)
    with pytest.raises(ValueError, match="exceeds matrix dimensions"):
        _soup.svd_soup_lora_pair(torch.zeros(8, 5), torch.zeros(6, 8), torch.zeros(8, 5), torch.zeros(6, 8))
    # soup_state_dicts must NOT SVD-rotate HorizonLoRALinear pairs that have pass_delta/rem_delta
    sd = {
        "layer.0.ungated.lora_a": a1,
        "layer.0.ungated.lora_b": b1,
        "layer.0.gated.lora_a": a1,
        "layer.0.gated.lora_b": b1,
        "layer.0.gated.pass_delta": torch.randn(3, r),
    }
    merged, stats = _soup.soup_state_dicts(sd, sd, alpha=0.5)
    assert stats["svd_pairs"] == 1
    assert stats["lerp_gated_pairs"] == 1
    assert torch.allclose(merged["layer.0.gated.lora_a"], a1)
    assert torch.allclose(merged["layer.0.gated.lora_b"], b1)


def test_drgrpo_seq_mean_eliminates_length_bias_and_masks_truncated_neg():
    # Sequence-mean scale gives identical total weight to short (1500) and long (8192) rollouts
    s_short = _rl._compute_rollout_loss_scale(
        seq_len=1500, loss_agg="seq_mean", global_tok_mean=15000.0, global_seq_mean=6.0
    )
    s_long = _rl._compute_rollout_loss_scale(
        seq_len=8192, loss_agg="seq_mean", global_tok_mean=15000.0, global_seq_mean=6.0
    )
    # 5 correct short (+1/6) + 1 wrong long (-5/6) must sum to EXACTLY 0.0 under seq_mean
    total_pg = 5 * (-(1.0 / 6.0) * 1500 * s_short) + 1 * (-(-5.0 / 6.0) * 8192 * s_long)
    assert total_pg == pytest.approx(0.0, abs=1e-12)

    # Under token_mean, the same group is heavily positive (negative-gradient dominated)
    t_scale = _rl._compute_rollout_loss_scale(
        seq_len=1500, loss_agg="token_mean", global_tok_mean=15692.0, global_seq_mean=6.0
    )
    tok_pg = 5 * (-(1.0 / 6.0) * 1500 * t_scale) + 1 * (-(-5.0 / 6.0) * 8192 * t_scale)
    assert tok_pg > 0.30

    # Depth weighting under seq_mean balances by sequence count, not token length
    items = [
        {"num_passes": 3, "old_logp": torch.zeros(1, 100)},
        {"num_passes": 3, "old_logp": torch.zeros(1, 100)},
        {"num_passes": 3, "old_logp": torch.zeros(1, 100)},
        {"num_passes": 4, "old_logp": torch.zeros(1, 8000)},
    ]
    ws = _rl._compute_depth_loss_weights(items, loss_agg="seq_mean")
    assert sum(ws[:3]) == pytest.approx(ws[3])
    assert sum(ws) == pytest.approx(4.0)

    # Overlong filtering only masks negative-advantage budget-truncated rollouts
    assert _rl._should_mask_truncated_neg(
        resp_tokens=8192, max_new_tokens=8192, seq_truncated=False, advantage=-0.5, correct=0.0, enabled=True
    )
    assert _rl._should_mask_truncated_neg(
        resp_tokens=4000, max_new_tokens=8192, seq_truncated=True, advantage=-0.5, correct=0.0, enabled=True
    )
    # Correct rollouts (e.g. unclosed-correct with negative adv) are never masked
    assert not _rl._should_mask_truncated_neg(
        resp_tokens=8192, max_new_tokens=8192, seq_truncated=False, advantage=-0.5, correct=1.0, enabled=True
    )
    assert not _rl._should_mask_truncated_neg(
        resp_tokens=8192, max_new_tokens=8192, seq_truncated=False, advantage=0.5, correct=0.0, enabled=True
    )
    assert not _rl._should_mask_truncated_neg(
        resp_tokens=1200, max_new_tokens=8192, seq_truncated=False, advantage=-0.5, correct=0.0, enabled=True
    )
    assert not _rl._should_mask_truncated_neg(
        resp_tokens=8192, max_new_tokens=8192, seq_truncated=False, advantage=-0.5, correct=0.0, enabled=False
    )

    # Multi-rank DDP seq_mean gradient check (unequal rollout counts & lengths across 2 ranks)
    rank_rollouts = [[(100, 2.0), (8000, -1.0)], [(500, 3.0)]]
    world_size = len(rank_rollouts)
    n_total = sum(len(r) for r in rank_rollouts)
    global_seq_mean = n_total / world_size
    rank_grads = []
    for rollouts in rank_rollouts:
        g = 0.0
        for seq_len, per_tok_grad in rollouts:
            scale = _rl._compute_rollout_loss_scale(
                seq_len=seq_len, loss_agg="seq_mean", global_tok_mean=1.0, global_seq_mean=global_seq_mean
            )
            g += (seq_len * per_tok_grad) * scale
        rank_grads.append(g)
    ddp_grad = sum(rank_grads) / world_size
    expected_grad = (2.0 - 1.0 + 3.0) / n_total
    assert ddp_grad == pytest.approx(expected_grad, abs=1e-12)

    # Cross-rank global_tok_by_depth under seq_mean & invalid loss_agg guard on empty items
    ws_ddp = _rl._compute_depth_loss_weights(
        [{"num_passes": 3, "old_logp": torch.zeros(1, 500)}],
        global_tok_by_depth={3: 3.0, 4: 1.0},
        loss_agg="seq_mean",
    )
    assert ws_ddp[0] == pytest.approx(2.0 / 3.0)
    with pytest.raises(ValueError, match="Unsupported loss_agg"):
        _rl._compute_depth_loss_weights([], loss_agg="invalid")


def test_multinode_topology_and_cpu_offload_helpers():
    from collections import namedtuple

    addr, port, off, ws = _rl._resolve_dist_topology(
        local_world_size=8, master_addr="127.0.0.1", master_port=0, rank_offset=0, global_world_size=0
    )
    assert addr == "127.0.0.1" and port > 0 and off == 0 and ws == 8

    addr2, port2, off2, ws2 = _rl._resolve_dist_topology(
        local_world_size=4, master_addr="29.226.50.71", master_port=29515, rank_offset=8, global_world_size=12
    )
    assert (addr2, port2, off2, ws2) == ("29.226.50.71", 29515, 8, 12)

    with pytest.raises(ValueError, match="--master_port"):
        _rl._resolve_dist_topology(
            local_world_size=4, master_addr="29.226.50.71", master_port=0, rank_offset=8, global_world_size=12
        )
    with pytest.raises(ValueError, match="master_port must be in"):
        _rl._resolve_dist_topology(
            local_world_size=4, master_addr="29.226.50.71", master_port=70000, rank_offset=0, global_world_size=4
        )
    with pytest.raises(ValueError, match="global_world_size must be >= 0"):
        _rl._resolve_dist_topology(
            local_world_size=4, master_addr="127.0.0.1", master_port=0, rank_offset=0, global_world_size=-8
        )
    with pytest.raises(ValueError, match="global_world_size"):
        _rl._resolve_dist_topology(
            local_world_size=4, master_addr="29.226.50.71", master_port=29515, rank_offset=8, global_world_size=10
        )

    Pair = namedtuple("Pair", ["cos", "sin"])
    nested = {
        "a": torch.ones(2),
        "b": Pair(torch.zeros(1), torch.ones(1)),
        "c": [torch.ones(1), "keep", None],
    }
    moved = _rl._move_to_device(nested, "meta")
    assert moved["a"].device.type == "meta"
    assert isinstance(moved["b"], Pair)
    assert moved["b"].cos.device.type == "meta" and moved["b"].sin.device.type == "meta"
    assert moved["c"][0].device.type == "meta" and moved["c"][1] == "keep" and moved["c"][2] is None
