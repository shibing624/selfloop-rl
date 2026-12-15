# Copyright (c) 2026 Jason Titus (adapted for selfloop-rl, MIT License).
"""4-stream hyper-connection recurrent loop primitives for Qwen4 architectures."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

RMS_EPS = 1e-6


def clamp_pass_slot(idx: int, n_slots: int, max_trained_idx: Optional[int] = None) -> int:
    """Clamp `(p_idx, rem_idx)` to trained slot bounds so `T > T_train` extrapolates safely."""
    if n_slots <= 0:
        return 0
    cap = n_slots - 1
    if max_trained_idx is not None:
        cap = min(cap, int(max_trained_idx))
    return max(0, min(int(idx), cap))


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """Match RMS of `src` to `ref` along the last axis in FP32."""
    src_rms = torch.sqrt(torch.mean(src * src, dim=-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(torch.mean(ref * ref, dim=-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


@dataclass
class LoopNextConfig:
    core_start: int = 12
    core_end: int = 28
    num_passes: int = 3
    max_passes: int = 8
    max_trained_passes: int = 3
    hc_count: int = 4
    hidden_size: int = 2048
    entry_rank: int = 128
    mixer_rank: int = 128
    mixer_layers: Tuple[int, ...] = (15, 19, 23, 27)
    lora_rank: int = 0
    lora_alpha: float = 32.0
    coda_lora_rank: int = 0
    coda_lora_layers: int = 0
    gate_lora_rank: int = 0
    coda_gate_lora_rank: int = 0
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False
    grad_checkpoint: bool = True
    s_hat_mode: str = "rms_match"
    mixer_source: str = "core_exit"
    loop_cd_omega: float = 0.0
    loop_cd_ref: str = "first"
    loop_cd_rms_match: bool = True
    loop_cd_rms_mode: str = "per_stream"
    delta_rms_match: bool = True

    def __post_init__(self) -> None:
        self.mixer_layers = tuple(int(x) for x in self.mixer_layers)
        if self.core_start <= 0 or self.core_start > self.core_end:
            raise ValueError(f"Require 0 < core_start <= core_end, got {self.core_start}..{self.core_end}")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"loop_cd_ref must be 'prev' or 'first', got {self.loop_cd_ref!r}")
        if self.s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"s_hat_mode must be 'rms_match' or 'mul_ref_rms', got {self.s_hat_mode!r}")
        if self.mixer_source not in ("layer_tap", "core_exit"):
            raise ValueError(f"mixer_source must be 'layer_tap' or 'core_exit', got {self.mixer_source!r}")
        if self.loop_cd_rms_mode not in ("per_stream", "global"):
            raise ValueError(f"loop_cd_rms_mode must be 'per_stream' or 'global', got {self.loop_cd_rms_mode!r}")
        for lid in self.mixer_layers:
            if not (self.core_start <= lid < self.core_end):
                raise ValueError(f"mixer layer {lid} outside core [{self.core_start}, {self.core_end})")

    @property
    def max_extra_passes(self) -> int:
        return self.max_passes - 1

    @property
    def max_trained_slot(self) -> int:
        return max(0, self.max_trained_passes - 2)

    @property
    def stream_dim(self) -> int:
        return self.hc_count * self.hidden_size

    def pass_indices(self, pass_idx: int, total_passes: int) -> Tuple[int, int]:
        """Return clamped `(p_eff, rem_eff)` for 1-based extra pass `p in 1..T-1`."""
        if pass_idx < 1 or pass_idx >= total_passes:
            raise ValueError(f"pass_idx={pass_idx} invalid for total_passes={total_passes}")
        p_raw = pass_idx - 1
        r_raw = total_passes - 1 - pass_idx
        return (
            clamp_pass_slot(p_raw, self.max_extra_passes, self.max_trained_slot),
            clamp_pass_slot(r_raw, self.max_extra_passes, self.max_trained_slot),
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["mixer_layers"] = list(self.mixer_layers)
        return d

    @classmethod
    def from_dict(cls, raw: dict, **overrides) -> "LoopNextConfig":
        has_nested = isinstance(raw, dict) and "loop_config" in raw
        d = dict(raw["loop_config"] if has_nested else (raw or {}))
        top_ver = raw.get("version") if isinstance(raw, dict) else None
        is_v3_schema = bool(
            top_ver == 3
            or d.get("version") == 3
            or "lora_moe_router" in d
            or "router_lora_rank" in d
            or (d.get("mode") == "gated_workspace" and "mixer_layers" not in d)
        )
        if is_v3_schema:
            cs = int(d.get("core_start", 12))
            ce = int(d.get("core_end", 28))
            d.setdefault("mixer_layers", tuple(range(cs, ce)))
            d.setdefault("mixer_source", "core_exit")
            d.setdefault("s_hat_mode", "mul_ref_rms")
            d.setdefault("loop_cd_rms_mode", "global")
            d.setdefault("loop_cd_ref", str(d.get("loop_cd_ref", "prev")))
            d.setdefault("loop_cd_omega", float(d.get("loop_cd_omega", 0.0)))
            d.setdefault("coda_lora_layers", int(d.get("coda_lora_layers", 0)))
            d.setdefault("coda_lora_rank", int(d.get("coda_lora_rank", d.get("lora_rank", 0))))
            d.setdefault("entry_rank", int(d.get("entry_rank", d.get("mixer_rank", 128))))
            if d.get("lora_moe_router") or d.get("router_lora_rank", 0):
                r_gate = int(d.get("router_lora_rank") or d.get("lora_rank", 16))
                d.setdefault("gate_lora_rank", r_gate)
                d.setdefault("coda_gate_lora_rank", int(d.get("coda_router_lora_rank", r_gate)))
            if "max_trained_passes" not in d:
                raw_tmax = raw.get("T_max", d.get("T_max", d.get("t_max")))
                d["max_trained_passes"] = (
                    int(raw_tmax) if raw_tmax is not None else (int(d.get("max_passes", 8)) + 1)
                )
        d.update(overrides)
        if "mixer_layers" in d:
            d["mixer_layers"] = tuple(d["mixer_layers"])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm in FP32 with `(1 + weight)` parameterization."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = RMS_EPS) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))

    def forward(self, x4: torch.Tensor) -> torch.Tensor:
        xf = x4.float()
        inv_rms = torch.rsqrt(torch.mean(xf * xf, dim=-1, keepdim=True) + self.eps)
        return xf * inv_rms * (1.0 + self.weight)


class FourStreamWorkspaceEntry(nn.Module):
    """4-stream horizon-conditioned recurrent entry gate at `core_start`."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        per_pass_conditioning: bool = True,
        s_hat_mode: str = "rms_match",
        delta_rms_match: bool = True,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        if s_hat_mode not in ("rms_match", "mul_ref_rms"):
            raise ValueError(f"Unsupported s_hat_mode={s_hat_mode!r}")
        self.s_hat_mode = str(s_hat_mode)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm_s = GroupedRMSNorm(self.hc_count, self.hidden_size)
        self.norm_a = GroupedRMSNorm(self.hc_count, self.hidden_size)

        in_cat = 2 * self.stream_dim
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.entry_a = nn.Parameter(torch.randn(eff_rank, in_cat, dtype=torch.float32) / math.sqrt(in_cat))
        self.entry_b = nn.Parameter(torch.randn(self.stream_dim, eff_rank, dtype=torch.float32) * b_scale)

        self.g_state_base = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        if self.per_pass:
            self.g_state_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_state_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_mix_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.g_mix_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )

        self._eval_zero_cache: Dict[Tuple[Optional[int], Optional[int]], bool] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_zero_cache.clear()
        return self

    def effective_gates(
        self, p_eff: Optional[int], r_eff: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base
        gm = self.g_mix_base
        if self.per_pass and p_eff is not None and r_eff is not None:
            gs = gs + self.g_state_pass[int(p_eff)] + self.g_state_rem[int(r_eff)]
            gm = gm + self.g_mix_pass[int(p_eff)] + self.g_mix_rem[int(r_eff)]
        return gs, gm

    def is_exact_zero(self, p_eff: Optional[int], r_eff: Optional[int]) -> bool:
        key = (int(p_eff) if p_eff is not None else None, int(r_eff) if r_eff is not None else None)
        if not self.training and key in self._eval_zero_cache:
            return self._eval_zero_cache[key]
        with torch.no_grad():
            gs, gm = self.effective_gates(p_eff, r_eff)
            res = not (bool(torch.any(gs != 0).item()) or bool(torch.any(gm != 0).item()))
        if not self.training:
            self._eval_zero_cache[key] = res
        return res

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_eff: Optional[int] = None,
        r_eff: Optional[int] = None,
        *,
        zero_gates: bool = False,
        anchor_only: bool = False,
        force_carry: bool = False,
    ) -> torch.Tensor:
        if zero_gates or (
            not self.training and not anchor_only and not force_carry and self.is_exact_zero(p_eff, r_eff)
        ):
            return anchor

        orig_dtype = anchor.dtype
        prefix_shape = anchor.shape[:-1]
        af = anchor.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        ref_af = af.detach() if self.delta_rms_match else af
        na = self.norm_a(af)

        gs, gm = self.effective_gates(p_eff, r_eff)
        if anchor_only:
            if self.delta_rms_match:
                return anchor
            zeros_ns = torch.zeros_like(na)
            cat_flat = torch.cat([zeros_ns.flatten(-2), na.flatten(-2)], dim=-1)
            delta = F.linear(F.linear(cat_flat, self.entry_a), self.entry_b).reshape_as(af)
            out = af + gm * delta
            return out.flatten(-2).to(orig_dtype)

        sf = s_prev.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        ns = self.norm_s(sf)
        if self.s_hat_mode == "mul_ref_rms":
            s_hat = ns * torch.sqrt(torch.mean(ref_af * ref_af, dim=-1, keepdim=True) + self.norm_s.eps)
        else:
            s_hat = rms_match(ns, ref_af, eps=self.norm_s.eps)
        cat_flat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1)
        delta = F.linear(F.linear(cat_flat, self.entry_a), self.entry_b).reshape_as(af)
        gs_eff = torch.ones_like(gs) if force_carry else torch.tanh(gs)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta, ref_af, eps=self.norm_s.eps)
            out = af + gs_eff * (s_hat - af) + torch.tanh(gm) * delta_scaled
        else:
            out = af + gs_eff * (s_hat - af) + gm * delta
        return out.flatten(-2).to(orig_dtype)


class GroupedCrossPassMixer(nn.Module):
    """Grouped 4-stream cross-pass residual bridge (`m_{p-1} -> x^{(p)}`)."""

    def __init__(
        self,
        hc_count: int,
        hidden_size: int,
        rank: int = 128,
        max_extra_passes: int = 7,
        per_pass_conditioning: bool = True,
        delta_rms_match: bool = True,
    ) -> None:
        super().__init__()
        self.hc_count = int(hc_count)
        self.hidden_size = int(hidden_size)
        self.stream_dim = self.hc_count * self.hidden_size
        eff_rank = min(int(rank), self.stream_dim)
        self.rank = eff_rank
        self.max_extra_passes = int(max_extra_passes)
        self.per_pass = bool(per_pass_conditioning and self.max_extra_passes > 0)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm = GroupedRMSNorm(self.hc_count, self.hidden_size)
        b_scale = (1.0 / math.sqrt(eff_rank)) if self.delta_rms_match else 1e-3
        self.mix_a = nn.Parameter(
            torch.randn(eff_rank, self.stream_dim, dtype=torch.float32) / math.sqrt(self.stream_dim)
        )
        self.mix_b = nn.Parameter(torch.randn(self.stream_dim, eff_rank, dtype=torch.float32) * b_scale)

        self.gamma = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(self.hc_count, self.hidden_size, dtype=torch.float32))
        if self.per_pass:
            self.gamma_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.gamma_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.dkappa_pass = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )
            self.dkappa_rem = nn.Parameter(
                torch.zeros(self.max_extra_passes, self.hc_count, self.hidden_size, dtype=torch.float32)
            )

        self._eval_zero_cache: Dict[Tuple[Optional[int], Optional[int]], bool] = {}

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_zero_cache.clear()
        return self

    def effective_gates(
        self, p_eff: Optional[int], r_eff: Optional[int]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gamma
        dk = self.delta_kappa
        if self.per_pass and p_eff is not None and r_eff is not None:
            g = g + self.gamma_pass[int(p_eff)] + self.gamma_rem[int(r_eff)]
            dk = dk + self.dkappa_pass[int(p_eff)] + self.dkappa_rem[int(r_eff)]
        return g, dk

    def is_exact_zero(self, p_eff: Optional[int], r_eff: Optional[int]) -> bool:
        key = (int(p_eff) if p_eff is not None else None, int(r_eff) if r_eff is not None else None)
        if not self.training and key in self._eval_zero_cache:
            return self._eval_zero_cache[key]
        with torch.no_grad():
            g, dk = self.effective_gates(p_eff, r_eff)
            res = not (bool(torch.any(g != 0).item()) or bool(torch.any(dk != 0).item()))
        if not self.training:
            self._eval_zero_cache[key] = res
        return res

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_eff: Optional[int] = None,
        r_eff: Optional[int] = None,
        *,
        zero_gates: bool = False,
        anchor_only: bool = False,
    ) -> torch.Tensor:
        if zero_gates or anchor_only or (not self.training and self.is_exact_zero(p_eff, r_eff)):
            return x
        orig_dtype = x.dtype
        prefix_shape = x.shape[:-1]
        m4 = m_prev.reshape(*prefix_shape, self.hc_count, self.hidden_size)
        u_flat = self.norm(m4).flatten(-2)
        delta4 = F.linear(F.linear(u_flat, self.mix_a), self.mix_b).reshape_as(m4)
        x4 = x.reshape(*prefix_shape, self.hc_count, self.hidden_size).float()
        g, dk = self.effective_gates(p_eff, r_eff)
        if self.delta_rms_match:
            delta_scaled = rms_match(delta4, x4.detach(), eps=self.norm.eps)
            out4 = x4 + torch.tanh(dk) * x4 + torch.tanh(g) * delta_scaled
        else:
            out4 = x4 + dk * x4 + g * delta4
        return out4.flatten(-2).to(orig_dtype)


class HorizonLoRALinear(nn.Module):
    """Frozen linear layer + horizon-modulated low-rank adapter (`B=0` init)."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        per_pass_conditioning: bool = True,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        in_features = int(base.in_features)
        out_features = int(base.out_features)
        eff_rank = min(int(rank), in_features, out_features) if rank > 0 else 0
        self.in_features = in_features
        self.out_features = out_features
        self.rank = eff_rank
        self.scale = (alpha / float(eff_rank)) if (eff_rank > 0 and alpha > 0.0) else (1.0 if eff_rank > 0 else 0.0)
        self.fp32_eval = bool(fp32_eval)
        dev = base.weight.device

        self.lora_a = nn.Parameter(
            torch.randn(eff_rank, in_features, dtype=torch.float32, device=dev) / math.sqrt(in_features)
        )
        self.lora_b = nn.Parameter(torch.zeros(out_features, eff_rank, dtype=torch.float32, device=dev))

        self.has_pass_gates = bool(per_pass_conditioning and max_extra_passes > 0 and eff_rank > 0)
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32, device=dev))
            self.rem_delta = nn.Parameter(torch.zeros(max_extra_passes, eff_rank, dtype=torch.float32, device=dev))

        self._active: bool = False
        self._p_eff: Optional[int] = None
        self._r_eff: Optional[int] = None
        self._eval_b_is_zero: Optional[bool] = True

    def train(self, mode: bool = True):
        super().train(mode)
        self._eval_b_is_zero = None
        return self

    def set_context(self, active: bool, p_eff: Optional[int] = None, r_eff: Optional[int] = None) -> None:
        self._active = bool(active)
        self._p_eff = int(p_eff) if p_eff is not None else None
        self._r_eff = int(r_eff) if r_eff is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self._active or self.rank <= 0:
            return y
        if not self.training:
            if self._eval_b_is_zero is None:
                self._eval_b_is_zero = not bool(torch.any(self.lora_b != 0).item())
            if self._eval_b_is_zero:
                return y

        if self.training or self.fp32_eval:
            h = F.linear(x.float(), self.lora_a)
            if self.has_pass_gates and self._p_eff is not None and self._r_eff is not None:
                gate = 1.0 + self.pass_delta[self._p_eff] + self.rem_delta[self._r_eff]
                h = h * gate
            delta = F.linear(h, self.lora_b)
            if self.scale != 1.0:
                delta = delta * self.scale
            return y + delta.to(y.dtype)

        dt = x.dtype
        h = F.linear(x, self.lora_a.to(dt))
        if self.has_pass_gates and self._p_eff is not None and self._r_eff is not None:
            gate = (1.0 + self.pass_delta[self._p_eff] + self.rem_delta[self._r_eff]).to(dt)
            h = h * gate
        b_scaled = (self.lora_b * self.scale).to(dt)
        return y + F.linear(h, b_scaled)


def apply_loop_cd_hidden(
    final_stream: torch.Tensor,
    ref_stream: torch.Tensor,
    omega: float,
    *,
    hc_count: int = 4,
    rms_match_streams: bool = True,
    rms_mode: str = "per_stream",
) -> torch.Tensor:
    """LoopCD-Hidden extrapolation right before Coda."""
    if float(omega) == 0.0:
        return final_stream
    orig_dtype = final_stream.dtype
    if rms_mode == "global":
        mf_flat = final_stream.float()
        rf_flat = ref_stream.float()
        extrap_flat = mf_flat + float(omega) * (mf_flat - rf_flat)
        if rms_match_streams:
            extrap_flat = rms_match(extrap_flat, mf_flat)
        return extrap_flat.to(orig_dtype)
    hidden = final_stream.shape[-1] // hc_count
    mf = final_stream.reshape(*final_stream.shape[:-1], hc_count, hidden).float()
    rf = ref_stream.reshape(*ref_stream.shape[:-1], hc_count, hidden).float()
    extrap = mf + float(omega) * (mf - rf)
    if rms_match_streams:
        extrap = rms_match(extrap, mf)
    return extrap.flatten(-2).to(orig_dtype)
