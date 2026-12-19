import sys
import types
from pathlib import Path

import torch
from torch import nn

from selfloop_rl.qwen4_adapter.loop_math import (
    FourStreamWorkspaceEntry,
    GroupedCrossPassMixer,
    LoopNextConfig,
    chunked_head_ce_kl_stop,
    compute_detached_valid_nll,
)
from selfloop_rl.qwen4_adapter.qwen4_moe_loop import (
    BatchedLoopedQwen4MoeGenerator,
    GDN_LORA_SITES,
    LoopedQwen4Moe,
    PipelineQwen4MoeLM,
    QSA_LORA_SITES,
    SHARED_MLP_LORA_SITES,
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


class _TinyRouter(nn.Module):
    def __init__(self, hidden_dim: int, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_dim) * 0.05)

    def forward(self, hidden_states: torch.Tensor):
        hs = hidden_states.reshape(-1, self.hidden_dim)
        logits = torch.nn.functional.linear(hs, self.weight)
        probs = torch.softmax(logits.float(), dim=-1)
        topv, topi = torch.topk(probs, self.top_k, dim=-1)
        topv = topv / topv.sum(dim=-1, keepdim=True)
        return logits, topv.to(logits.dtype), topi


class _TinyLinearAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        for site in GDN_LORA_SITES:
            setattr(self, site, nn.Linear(d, d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.in_proj_qkv(x) + self.in_proj_z(x) + self.in_proj_a(x) + self.in_proj_b(x)
        return self.out_proj(torch.tanh(y))


class _TinySelfAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        for site in QSA_LORA_SITES:
            setattr(self, site, nn.Linear(d, d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.q_proj(x) + self.k_proj(x) + self.v_proj(x)
        return self.o_proj(torch.tanh(y))


class _TinySharedExpert(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        for site in SHARED_MLP_LORA_SITES:
            setattr(self, site, nn.Linear(d, d, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyMLP(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.shared_expert = _TinySharedExpert(d)
        self.gate = _TinyRouter(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _lg, rw, _idx = self.gate(x)
        return self.shared_expert(x) + 0.05 * rw.sum(dim=-1, keepdim=True).reshape(*x.shape[:-1], 1)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, hc: int, layer_type: str) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.ple = None
        self.hc = hc
        self.d = d
        if layer_type == "linear_attention":
            self.linear_attn = _TinyLinearAttn(d)
        else:
            self.self_attn = _TinySelfAttn(d)
        self.mlp = _TinyMLP(d)

    def forward(self, stream_h: torch.Tensor, **kwargs) -> torch.Tensor:
        x4 = stream_h.reshape(*stream_h.shape[:-1], self.hc, self.d)
        x_mean = x4.mean(dim=-2)
        attn_out = self.linear_attn(x_mean) if self.layer_type == "linear_attention" else self.self_attn(x_mean)
        mlp_out = self.mlp(x_mean + attn_out)
        return (x4 + 0.1 * (attn_out + mlp_out).unsqueeze(-2)).flatten(-2)


class _TinyTextModel(nn.Module):
    def __init__(self, n_layers: int = 8, hc: int = 4, d: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(
            num_hidden_layers=n_layers,
            hc_count=hc,
            hidden_size=d,
            vocab_size=vocab,
            ple_layer_ids=[],
            eos_token_id=2,
        )
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList(
            [_TinyLayer(d, hc, "indexed_attention" if i % 4 == 3 else "linear_attention") for i in range(n_layers)]
        )
        self.rotary_emb = lambda embeds, pos3: (
            torch.ones(1, embeds.shape[1], 4, dtype=embeds.dtype),
            torch.zeros(1, embeds.shape[1], 4, dtype=embeds.dtype),
        )
        self.hyper_connection_mixer = lambda h: h.reshape(*h.shape[:-1], hc, d).mean(dim=-2)


def _make_tiny_pipe() -> PipelineQwen4MoeLM:
    torch.manual_seed(0)
    tm = _TinyTextModel(n_layers=8, hc=4, d=16, vocab=32)
    lm_head = nn.Linear(16, 32, bias=False)
    return PipelineQwen4MoeLM(
        text_model=tm,
        lm_head=lm_head,
        rotary_emb_dev1=tm.rotary_emb,
        split_layer=4,
        dev0=torch.device("cpu"),
        dev1=torch.device("cpu"),
    )


def _make_tiny_looped_model(
    *,
    lora_rank: int = 4,
    coda_lora_rank: int = 4,
    coda_lora_layers: int = 2,
    gate_lora_rank: int = 2,
    coda_gate_lora_rank: int = 2,
) -> LoopedQwen4Moe:
    pipe = _make_tiny_pipe()
    lcfg = LoopNextConfig(
        core_start=2,
        core_end=5,
        num_passes=3,
        max_passes=6,
        max_trained_passes=4,
        hc_count=4,
        hidden_size=16,
        entry_rank=8,
        mixer_rank=8,
        mixer_layers=(3, 4),
        lora_rank=lora_rank,
        coda_lora_rank=coda_lora_rank,
        coda_lora_layers=coda_lora_layers,
        gate_lora_rank=gate_lora_rank,
        coda_gate_lora_rank=coda_gate_lora_rank,
        grad_checkpoint=True,
        delta_rms_match=True,
    )
    return LoopedQwen4Moe(pipe, lcfg)


def _dummy_anchor_inputs(bsz: int = 1, seq: int = 6, hc: int = 4, d: int = 16):
    anchor_h = torch.randn(bsz, seq, hc * d)
    cmm = {"indexed_attention": None, "linear_attention": None}
    pe = (torch.ones(bsz, seq, 4), torch.zeros(bsz, seq, 4))
    return anchor_h, cmm, None, pe, pe


def test_step0_bit_identity_with_loras_and_alesha_v3_roundtrip(tmp_path: Path):
    model = _make_tiny_looped_model()
    model.eval()
    ah, cmm, cm, pe0, pe1 = _dummy_anchor_inputs()
    with torch.no_grad():
        h1 = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=1).last_hidden_state
        h2 = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=2).last_hidden_state
        h3 = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state
        h_ctrl = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, control_t1=True).last_hidden_state
    assert torch.equal(h1, h2)
    assert torch.equal(h1, h3)
    assert torch.equal(h1, h_ctrl)

    # Perturb gates + Core/Coda/Router LoRA weights, save as alesha_v3, reload, and verify exact match.
    with torch.no_grad():
        model.workspace_entry.g_state_base.fill_(0.2)
        model.cross_pass_mixers["3"].gamma.fill_(0.1)
        for mod in model._core_loras + model._coda_loras:
            mod.lora_b.normal_(0.0, 0.05)
            if mod.has_pass_gates:
                mod.pass_delta.normal_(0.0, 0.05)
                mod.rem_delta.normal_(0.0, 0.05)
        model.eval()
        h3_before = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state

    ckpt = tmp_path / "lora_v3.safetensors"
    model.save_alesha_v3_checkpoint(ckpt, step=7)

    reloaded = LoopedQwen4Moe.from_checkpoint(_make_tiny_pipe(), ckpt, verify_sha256=True)
    reloaded.eval()
    assert reloaded.loop_cfg.lora_rank == 4
    assert reloaded.loop_cfg.coda_lora_rank == 4
    assert reloaded.loop_cfg.coda_lora_layers == 2
    assert reloaded.loop_cfg.gate_lora_rank == 2
    assert reloaded.loop_cfg.coda_gate_lora_rank == 2
    with torch.no_grad():
        h3_after = reloaded.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state
    assert torch.allclose(h3_before, h3_after, atol=1e-6)

    # Expanding coda_lora_layers (2 -> 3) with strict=False keeps existing weights & initializes new layer at 0.
    expanded = LoopedQwen4Moe.from_checkpoint(
        _make_tiny_pipe(),
        ckpt,
        strict=False,
        coda_lora_layers=3,
    )
    expanded.eval()
    with torch.no_grad():
        h3_exp = expanded.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state
    assert torch.allclose(h3_before, h3_exp, atol=1e-6)


def test_grad_checkpoint_pass_indices_and_path_isolation():
    model = _make_tiny_looped_model(coda_lora_layers=2)
    with torch.no_grad():
        model.workspace_entry.g_state_base.fill_(0.25)
        for mod in model._core_loras + model._coda_loras:
            mod.lora_b.fill_(0.05)

    model.train()
    ah, cmm, cm, pe0, pe1 = _dummy_anchor_inputs()
    out = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3)
    out.last_hidden_state.pow(2).mean().backward()

    # Pass 1 uses (p_eff=0, r_eff=1), Pass 2 uses (p_eff=1, r_eff=0); slot 2 must stay 0.
    core_lora = model._core_loras[0]
    assert core_lora.pass_delta.grad is not None
    assert core_lora.pass_delta.grad[0].abs().sum().item() > 0.0
    assert core_lora.pass_delta.grad[1].abs().sum().item() > 0.0
    assert core_lora.pass_delta.grad[2].abs().sum().item() == 0.0
    assert core_lora.rem_delta.grad[0].abs().sum().item() > 0.0
    assert core_lora.rem_delta.grad[1].abs().sum().item() > 0.0
    assert core_lora.rem_delta.grad[2].abs().sum().item() == 0.0
    model.zero_grad(set_to_none=True)

    # Verify set_lora_trainable freezes Core/Coda cleanly and parameter_groups forces gate wd=0.
    model.set_lora_trainable(core=False, coda=False)
    groups, gate_params, lora_or_mixer = model.parameter_groups(base_lr=2.5e-4, gate_lr_mult=12.0, weight_decay=0.01, lora_lr=3e-5)
    assert len(gate_params) > 0
    assert len(lora_or_mixer) > 0
    # Re-enable LoRAs and check that pass_delta/rem_delta land in `lora_gates` with lora_lr and wd=0.
    model.set_lora_trainable(core=True, coda=True)
    groups_full, _, _ = model.parameter_groups(base_lr=2.5e-4, gate_lr_mult=12.0, weight_decay=0.01, lora_lr=3e-5)
    lora_gates_pg = next(g for g in groups_full if g["group_name"] == "lora_gates")
    assert lora_gates_pg["lr"] == 3e-5
    assert lora_gates_pg["weight_decay"] == 0.0
    for g in groups:
        if not str(g["group_name"]).startswith(("entry_mixers", "lora_")):
            assert g["weight_decay"] == 0.0

    # Verify control_t1 vs Stock T=1 vs anchor_only isolation in eval.
    model.eval()
    with torch.no_grad():
        h_stock = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=1).last_hidden_state
        h_ctrl = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, control_t1=True).last_hidden_state
        h_ao2 = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=2, anchor_only=True).last_hidden_state
        h_full2 = model.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=2).last_hidden_state
    assert not torch.allclose(h_stock, h_ctrl)
    assert not torch.allclose(h_ao2, h_full2)


def test_generator_step_forward_control_t1_matches_forward(monkeypatch):
    fake_pkg = types.ModuleType("transformers.models.qwen4_moe")
    fake_mod = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    fake_mod.create_compression_mask = lambda **kwargs: None
    fake_mod.create_recurrent_attention_mask = lambda **kwargs: None
    fake_pkg.modeling_qwen4_moe = fake_mod
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe", fake_pkg)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen4_moe.modeling_qwen4_moe", fake_mod)

    model = _make_tiny_looped_model()
    with torch.no_grad():
        model.workspace_entry.g_state_base.fill_(0.25)
        for mod in model._core_loras + model._coda_loras:
            mod.lora_b.fill_(0.05)
    model.eval()

    gen = BatchedLoopedQwen4MoeGenerator(model, pad_token_id=0, eos_token_ids=(2,))
    ids = torch.tensor([[1, 5, 7, 9]], dtype=torch.long)
    am = torch.ones_like(ids)
    pos3 = torch.arange(ids.shape[1]).view(1, 1, -1).expand(3, 1, -1)

    with torch.no_grad():
        logits_fwd_ctrl = model(ids, attention_mask=am, position_ids=pos3, control_t1=True)[:, -1, :]
        logits_gen_ctrl = gen._step_forward(
            ids, am, pos3, base_cache=None, extra_caches=[], num_passes=1, loop_cd_omega=0.0, loop_cd_ref="first", control_t1=True
        )
        logits_fwd_stock = model(ids, attention_mask=am, position_ids=pos3, num_passes=1)[:, -1, :]
    assert torch.allclose(logits_fwd_ctrl, logits_gen_ctrl, atol=1e-6)
    assert not torch.allclose(logits_fwd_ctrl, logits_fwd_stock)

    # Batch > 1 coverage for num_passes=1 and multi-pass _step_forward return sites
    ids_b2 = torch.tensor([[1, 5, 7, 9, 11], [2, 6, 8, 10, 12]], dtype=torch.long)
    am_b2 = torch.ones_like(ids_b2)
    pos3_b2 = torch.arange(ids_b2.shape[1]).view(1, 1, -1).expand(3, 2, -1)
    with torch.no_grad():
        for npass in (1, 2):
            l_fwd = model(ids_b2, attention_mask=am_b2, position_ids=pos3_b2, num_passes=npass)[:, -1, :]
            l_gen = gen._step_forward(
                ids_b2, am_b2, pos3_b2, base_cache=None, extra_caches=[None] * (npass - 1), num_passes=npass, loop_cd_omega=0.0, loop_cd_ref="first"
            )
            assert l_gen.shape == l_fwd.shape
            assert torch.allclose(l_fwd, l_gen, atol=1e-6)


def test_chunked_head_ce_kl_stop_with_progressive_margin():
    torch.manual_seed(1)
    hs = torch.randn(1, 5, 16, requires_grad=True)
    ht = torch.randn(1, 5, 16)
    w = torch.randn(32, 16)
    targets = torch.tensor([[-100, 3, 7, 11, 2]], dtype=torch.long)
    ce_mask = torch.tensor([[0.0, 0.5, 0.5, 0.5, 0.5]])
    think_mask = torch.tensor([[False, True, True, False, False]])
    ref_d1 = compute_detached_valid_nll(ht, w, targets) + 0.5

    res = chunked_head_ce_kl_stop(
        hs,
        w,
        targets,
        h_teacher=ht,
        ce_mask=ce_mask,
        lam_kl=0.15,
        lam_stop=0.10,
        stop_mask=think_mask,
        stop_token_ids=(2, 2),
        prog_think_mask=think_mask,
        ref_nll_d1=ref_d1,
        prog_w_d1=0.25,
        prog_m_d1=0.015,
        chunk_tokens=2,
    )
    res["loss"].backward()
    assert hs.grad is not None
    assert float(res["ce"].item()) > 0.0
    assert float(res["kl"].item()) >= 0.0
    assert float(res["stop"].item()) >= 0.0


def test_from_checkpoint_is_idempotent_on_same_pipeline(tmp_path: Path):
    from selfloop_rl.qwen4_adapter.loop_math import HorizonLoRALinear
    from selfloop_rl.qwen4_adapter.qwen4_moe_loop import LoRARouterWrapper

    m1 = _make_tiny_looped_model()
    with torch.no_grad():
        for mod in m1._core_loras + m1._coda_loras:
            mod.lora_b.add_(0.05)
    ckpt = tmp_path / "loop_idem.safetensors"
    m1.save_alesha_v3_checkpoint(ckpt, step=3)
    ah, cmm, cm, pe0, pe1 = _dummy_anchor_inputs()
    with torch.no_grad():
        h1 = m1.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state
    # Re-loading on the exact same base_model / pipeline must unwrap cleanly without double-wrapping LoRAs
    m2 = LoopedQwen4Moe.from_checkpoint(m1.base_model, ckpt, verify_sha256=True)
    with torch.no_grad():
        h2 = m2.forward_from_anchor(ah, cmm, cm, pe0, pe1, num_passes=3).last_hidden_state
    assert torch.equal(h1, h2)
    # And loading an alesha_v3 (rank=0) checkpoint onto the same already-wrapped pipeline must also unwrap cleanly
    m_old = _make_tiny_looped_model(lora_rank=0, coda_lora_rank=0, coda_lora_layers=0, gate_lora_rank=0, coda_gate_lora_rank=0)
    old_ckpt = tmp_path / "old.safetensors"
    m_old.save_alesha_v3_checkpoint(old_ckpt, step=1)
    m_old2 = LoopedQwen4Moe.from_checkpoint(m2.base_model, old_ckpt, verify_sha256=True)
    assert len(m_old2._core_loras) == 0 and len(m_old2._coda_loras) == 0
    assert not any(isinstance(mod, (HorizonLoRALinear, LoRARouterWrapper)) for mod in m_old2.text_model.modules())
