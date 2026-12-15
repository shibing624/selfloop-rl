import torch

from selfloop_rl.qwen4_adapter.loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    LoopNextConfig,
)
from selfloop_rl.qwen4_adapter.qwen4_moe_loop import (
    convert_alesha_v3_state_dict,
    export_alesha_v3_state_dict,
    infer_loop_config_from_ckpt,
)


def test_alesha_v3_config_schema_for_qwen4_35b_a3b():
    meta = {
        "version": 3,
        "T_max": 3,
        "loop_config": {
            "mode": "gated_workspace",
            "core_start": 12,
            "core_end": 28,
            "num_passes": 3,
            "max_passes": 8,
            "max_trained_passes": 3,
            "hc_count": 4,
            "hidden_size": 2048,
            "entry_rank": 128,
            "mixer_rank": 128,
            "lora_rank": 0,
            "coda_lora_rank": 0,
            "coda_lora_layers": 0,
            "per_pass_conditioning": True,
            "delta_rms_match": True,
            "mixer_layers": [15, 19, 23, 27],
            "mixer_source": "core_exit",
            "s_hat_mode": "rms_match",
        },
    }
    cfg = LoopNextConfig.from_dict(meta)
    assert cfg.core_start == 12
    assert cfg.core_end == 28
    assert cfg.hidden_size == 2048
    assert cfg.mixer_layers == (15, 19, 23, 27)
    assert cfg.delta_rms_match is True
    assert cfg.pass_indices(1, 3) == (0, 1)
    assert cfg.pass_indices(2, 3) == (1, 0)
    # T=5 extrapolates smoothly by clamping to max_trained_slot = 1
    assert cfg.pass_indices(4, 5) == (1, 0)


def test_zero_init_identity_and_alesha_v3_roundtrip():
    hc, d = 4, 64
    entry = FourStreamWorkspaceEntry(hc, d, rank=16, max_extra_passes=7, delta_rms_match=True)
    mixer = GroupedCrossPassMixer(hc, d, rank=16, max_extra_passes=7, delta_rms_match=True)
    entry.eval()
    mixer.eval()

    anchor = torch.randn(2, 5, hc * d)
    s_prev = torch.randn(2, 5, hc * d)
    assert torch.equal(entry(anchor, s_prev, 0, 1), anchor)
    assert torch.equal(mixer(anchor, s_prev, 0, 1), anchor)

    # Non-zero gates produce differentiable output and round-trip cleanly through alesha_v3 layout
    with torch.no_grad():
        entry.g_state_base.fill_(0.15)
        entry.norm_s.weight.fill_(0.05)
        mixer.gamma.fill_(0.02)
        mixer.norm.weight.fill_(-0.03)

    canon = {}
    for n, p in entry.named_parameters():
        canon[f"workspace_entry.{n}"] = p.detach().clone()
    for n, p in mixer.named_parameters():
        canon[f"cross_pass_mixers.15.{n}"] = p.detach().clone()

    v3 = export_alesha_v3_state_dict(canon, core_start=12, core_end=28)
    assert "core_steps.3.mixer.gamma" in v3
    assert torch.allclose(v3["workspace_entry.norm_s.weight"], torch.full((hc * d,), 1.05))

    inferred = infer_loop_config_from_ckpt({}, v3, default_core_start=12, default_core_end=28, default_hidden_size=d)
    assert inferred.mixer_layers == (15,)

    back, bridges = convert_alesha_v3_state_dict(v3, core_start=12, core_end=28, hc_count=hc, hidden_size=d)
    assert bridges == {}
    for k, v in canon.items():
        assert torch.allclose(back[k], v, atol=1e-6)
