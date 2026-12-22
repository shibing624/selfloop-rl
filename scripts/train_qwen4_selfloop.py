#!/usr/bin/env python3
"""SelfLoop-RL trainer for Looped Qwen4-35B-A3B (qwen4_moe).

Freezes 100% of the 35B MoE backbone and trains only the 12.8M Pure-Recurrence Adapter
(`FourStreamWorkspaceEntry` + `GroupedCrossPassMixer`s) using:
  - Length-constrained Short-GRPO / GSPO rewards with non-saturated linear ramp
  - Optional online Depth-Cross Self-Distillation (DCSD) from T=5 teacher to T=3 student
  - Multi-replica data-parallel 2-GPU pipelines (e.g., 4x2 GPUs on 8x H20) synced over gloo
  - Chunked lm_head log-probabilities to keep 248k-vocab memory under 1.5 GiB
"""

from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
import multiprocessing as mp
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import safetensors.torch as st_torch
import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfloop_rl.rewards import (
    build_prompt_for_item,
    clean_decoded_text,
    compute_dcsd_kl,
    compute_selfloop_rewards,
    compute_think_stats,
    verify_rollouts_batch,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _check_rl_circuit_breaker(
    history: List[Dict[str, float]],
    *,
    window: int,
    min_rolling_acc: float,
    min_end_think: float,
    max_kl_ref: float,
) -> Optional[str]:
    if window <= 0 or len(history) < window:
        return None
    recent = history[-window:]
    mean_acc = sum(x["acc"] for x in recent) / float(window)
    mean_end = sum(x["end_think_rate"] for x in recent) / float(window)
    mean_kl = sum(x["kl_ref"] for x in recent) / float(window)
    if min_rolling_acc > 0.0 and mean_acc < min_rolling_acc:
        return f"rolling_acc {mean_acc:.2f} < {min_rolling_acc:.2f} over last {window} steps"
    if min_end_think > 0.0 and mean_end < min_end_think:
        return f"rolling_end_think {mean_end:.2f} < {min_end_think:.2f} over last {window} steps"
    if max_kl_ref > 0.0 and mean_kl > max_kl_ref:
        return f"rolling_kl_ref {mean_kl:.5f} > {max_kl_ref:.5f} over last {window} steps"
    return None


def _load_cb_history(log_path: Path, window: int) -> List[Dict[str, float]]:
    if window <= 0 or not log_path.exists():
        return []
    hist: List[Dict[str, float]] = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "acc" in rec and "end_think_rate" in rec and "kl_ref" in rec:
            hist.append(
                {
                    "acc": float(rec["acc"]),
                    "end_think_rate": float(rec["end_think_rate"]),
                    "kl_ref": float(rec["kl_ref"]),
                }
            )
    return hist[-window:]


def _chunked_resp_logprob_and_kl(
    lm_head: torch.nn.Linear,
    h_student: torch.Tensor,  # [1, L, D]
    full_ids: torch.Tensor,  # [1, L] on head device
    resp_start: int,
    h_teacher: Optional[torch.Tensor] = None,
    chunk_size: int = 512,
    kl_clamp_max: float = 10.0,
    return_entropy: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    h_s = h_student[:, resp_start - 1 : -1, :]
    tgt = full_ids[:, resp_start:]
    L = tgt.shape[1]
    h_t = h_teacher[:, resp_start - 1 : -1, :] if h_teacher is not None else None

    lp_parts: List[torch.Tensor] = []
    kl_parts: List[torch.Tensor] = []
    ent_parts: List[torch.Tensor] = []
    eff_chunk = max(1, chunk_size // 2) if return_entropy else chunk_size
    for s0 in range(0, L, eff_chunk):
        s1 = min(s0 + eff_chunk, L)
        lg_s = lm_head(h_s[:, s0:s1, :]).float()
        logp_s = F.log_softmax(lg_s, dim=-1)
        lp_parts.append(logp_s.gather(-1, tgt[:, s0:s1].unsqueeze(-1)).squeeze(-1))
        if return_entropy:
            probs_s = logp_s.exp()
            ent_parts.append(-(probs_s * logp_s).sum(dim=-1).detach())
        if h_t is not None:
            with torch.no_grad():
                lg_t = lm_head(h_t[:, s0:s1, :]).float()
                logp_t = F.log_softmax(lg_t, dim=-1)
            kl_parts.append(compute_dcsd_kl(logp_t, logp_s, kl_clamp_max=kl_clamp_max))

    logp = torch.cat(lp_parts, dim=1)
    kl = torch.cat(kl_parts, dim=1) if kl_parts else None
    ent = torch.cat(ent_parts, dim=1) if ent_parts else None
    return logp, kl, ent


def _compute_aes_token_advantages(
    base_adv: float,
    entropy: torch.Tensor,  # [1, L]
    *,
    is_correct: bool,
    t_ref: int,
    beta_aes: float,
    q_quantile: float = 0.90,
    think_end_pos: Optional[int] = None,
) -> torch.Tensor:
    """Adaptive Entropy-Sparing (arXiv:2611.11901) per-token advantages.

    Applies a negative advantage offset solely to high-entropy tokens in the suffix
    ``t_ref <= t < think_end_pos`` of correct trajectories longer than ``t_ref``
    (the shortest correct ``<think>`` trace in the same prompt group), never
    penalizing answer tokens after ``</think>``.
    """
    adv_tok = torch.full_like(entropy, float(base_adv), dtype=torch.float32)
    seq_len = int(entropy.shape[1])
    hi = seq_len if think_end_pos is None else min(seq_len, max(0, int(think_end_pos)))
    if beta_aes <= 0.0 or (not is_correct) or t_ref <= 0 or hi <= t_ref:
        return adv_tok
    suffix_h = entropy[:, t_ref:hi].float()
    if suffix_h.numel() == 0:
        return adv_tok
    thresh = torch.quantile(suffix_h.reshape(-1), min(max(float(q_quantile), 0.0), 1.0))
    high_ent_mask = suffix_h >= thresh
    eta_excess = min(1.0, float(hi - t_ref) / float(max(1, t_ref)))
    adv_tok[:, t_ref:hi] = adv_tok[:, t_ref:hi] - (float(beta_aes) * eta_excess) * high_ent_mask.float()
    return adv_tok


def _compute_depth_loss_weights(
    items: List[Dict[str, Any]],
    *,
    max_weight: float = 3.0,
    global_tok_by_depth: Optional[Dict[int, float]] = None,
    loss_agg: str = "token_mean",
) -> List[float]:
    """Balance policy-gradient loss equally across unique rollout depths ``num_passes``.

    When ``global_tok_by_depth`` is provided (all-reduced across replicas), weighting is
    consistent across ranks. Clamped weights are renormalized so the weighted mass
    equals the unweighted mass (tokens for ``token_mean``, sequences for ``seq_mean``).
    """
    if loss_agg not in ("token_mean", "seq_mean"):
        raise ValueError(f"Unsupported loss_agg: {loss_agg!r}")
    if not items:
        return []
    if global_tok_by_depth is not None:
        tok_by_depth = {int(k): float(v) for k, v in global_tok_by_depth.items() if float(v) > 0.0}
        total_toks = sum(tok_by_depth.values())
    else:
        tok_by_depth = {}
        total_toks = 0.0
        for it in items:
            d = int(it["num_passes"])
            n_tok = 1.0 if loss_agg == "seq_mean" else float(it["old_logp"].shape[1])
            tok_by_depth[d] = tok_by_depth.get(d, 0.0) + n_tok
            total_toks += n_tok
    n_depths = len(tok_by_depth)
    if n_depths <= 1 or total_toks <= 0.0:
        return [1.0] * len(items)
    clamped_by_d: Dict[int, float] = {}
    eff_mass = 0.0
    for d, dt in tok_by_depth.items():
        raw_w = total_toks / (float(n_depths) * max(1.0, dt))
        cw = min(float(max_weight), max(0.0, raw_w))
        clamped_by_d[d] = cw
        eff_mass += cw * dt
    renorm = (total_toks / eff_mass) if eff_mass > 0.0 else 1.0
    weights: List[float] = []
    for it in items:
        d = int(it["num_passes"])
        weights.append(clamped_by_d.get(d, 1.0) * renorm)
    return weights


def _should_mask_truncated_neg(
    *,
    resp_tokens: int,
    max_new_tokens: int,
    seq_truncated: bool,
    advantage: float,
    correct: float = 0.0,
    enabled: bool,
) -> bool:
    """DAPO overlong filtering: drop failed budget-truncated rollouts from policy updates."""
    if not enabled or float(advantage) >= 0.0 or float(correct) > 0.5:
        return False
    return bool(int(resp_tokens) >= int(max_new_tokens) or bool(seq_truncated))


def _compute_rollout_loss_scale(
    *,
    seq_len: int,
    loss_agg: str,
    global_tok_mean: float,
    global_seq_mean: float,
) -> float:
    """Return multiplicative loss scale for token-mean vs Dr.GRPO seq-mean aggregation."""
    if loss_agg == "token_mean":
        return 1.0 / max(1.0, float(global_tok_mean))
    if loss_agg == "seq_mean":
        return 1.0 / (max(1.0, float(seq_len)) * max(1.0, float(global_seq_mean)))
    raise ValueError(f"Unsupported loss_agg: {loss_agg!r}")


def _resolve_dist_topology(
    *,
    local_world_size: int,
    master_addr: str,
    master_port: int,
    rank_offset: int,
    global_world_size: int,
) -> Tuple[str, int, int, int]:
    """Validate and resolve single-node or multi-node Gloo rendezvous parameters."""
    if local_world_size <= 0:
        raise ValueError(f"local_world_size must be positive, got {local_world_size}")
    if rank_offset < 0:
        raise ValueError(f"rank_offset must be >= 0, got {rank_offset}")
    if global_world_size < 0:
        raise ValueError(f"global_world_size must be >= 0 (0=auto), got {global_world_size}")
    world_size = local_world_size if global_world_size == 0 else int(global_world_size)
    if world_size < rank_offset + local_world_size:
        raise ValueError(
            f"global_world_size ({world_size}) < rank_offset ({rank_offset}) + local_world_size ({local_world_size})"
        )
    addr = str(master_addr).strip()
    if not addr:
        raise ValueError("master_addr must be non-empty")
    port = int(master_port)
    if port < 0 or port > 65535:
        raise ValueError(f"master_port must be in [0, 65535], got {port}")
    if world_size > local_world_size:
        if port <= 0:
            raise ValueError("--master_port (1..65535) is required for multi-node training")
    elif port == 0:
        port = _find_free_port()
    return addr, port, int(rank_offset), world_size


def _move_to_device(obj: Any, device: Any) -> Any:
    """Recursively move nested tensors (dict/list/tuple) to target device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device=device)
    if isinstance(obj, tuple):
        moved = tuple(_move_to_device(x, device) for x in obj)
        if type(obj) is not tuple and hasattr(obj, "_fields"):
            return type(obj)(*moved)
        return moved
    if isinstance(obj, list):
        return [_move_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


class OnlineFDRSampler:
    """Online frontier-difficulty resampler weighting prompts near ``p ~= 0.50``."""

    def __init__(self, n_prompts: int, *, cooldown_steps: int = 3, anchor_easy_weight: float = 0.20) -> None:
        self.n_prompts = int(n_prompts)
        self.cooldown_steps = int(cooldown_steps)
        self.anchor_easy_weight = float(anchor_easy_weight)
        self.n_seen = [0] * self.n_prompts
        self.n_corr = [0] * self.n_prompts
        self.n_tot = [0] * self.n_prompts
        self.zero_until_step = [0] * self.n_prompts

    def weight(self, idx: int, step: int) -> float:
        seen = self.n_seen[idx]
        if seen == 0:
            return 2.0
        if step < self.zero_until_step[idx]:
            return 0.15
        p = float(self.n_corr[idx]) / float(max(1, self.n_tot[idx]))
        if p >= 0.85:
            return self.anchor_easy_weight
        if p <= 0.0 and seen >= 2:
            return 0.5
        # Peak weight 4.0 at p=0.50, linearly tapering toward 1.5 at edges
        return max(1.5, 4.0 - 5.0 * abs(p - 0.50))

    def sample(self, rng: random.Random, k: int, step: int) -> List[int]:
        ws = [self.weight(i, step) for i in range(self.n_prompts)]
        return rng.choices(range(self.n_prompts), weights=ws, k=k)

    def update(self, idx: int, n_correct: int, n_total: int, step: int) -> None:
        if int(n_total) <= 0:
            return
        self.n_seen[idx] += 1
        self.n_corr[idx] += int(n_correct)
        self.n_tot[idx] += int(n_total)
        if n_correct == 0 and self.n_seen[idx] >= 2 and step >= self.zero_until_step[idx]:
            self.zero_until_step[idx] = step + self.cooldown_steps
        elif n_correct > 0:
            self.zero_until_step[idx] = 0

    def state_dict(self) -> Dict[str, Any]:
        return {
            "n_prompts": self.n_prompts,
            "cooldown_steps": self.cooldown_steps,
            "anchor_easy_weight": self.anchor_easy_weight,
            "n_seen": list(self.n_seen),
            "n_corr": list(self.n_corr),
            "n_tot": list(self.n_tot),
            "zero_until_step": list(self.zero_until_step),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if int(state.get("n_prompts", -1)) != self.n_prompts:
            return
        self.n_seen = [int(x) for x in state["n_seen"]]
        self.n_corr = [int(x) for x in state["n_corr"]]
        self.n_tot = [int(x) for x in state["n_tot"]]
        self.zero_until_step = [int(x) for x in state["zero_until_step"]]


def _load_canonical_ref_state(ckpt_spec: str, actor: Any) -> Dict[str, torch.Tensor]:
    from selfloop_rl.qwen4_adapter.qwen4_moe_loop import (
        convert_alesha_v3_state_dict,
        is_alesha_v3_state_dict,
        resolve_checkpoint_spec,
    )

    ckpt_path, _ = resolve_checkpoint_spec(ckpt_spec)
    loaded = st_torch.load_file(str(ckpt_path), device="cpu")
    if is_alesha_v3_state_dict(loaded):
        loaded, _ = convert_alesha_v3_state_dict(
            loaded,
            core_start=actor.loop_cfg.core_start,
            core_end=actor.loop_cfg.core_end,
            hc_count=actor.loop_cfg.hc_count,
            hidden_size=actor.loop_cfg.hidden_size,
        )
    return loaded


def _swap_actor_state(
    actor: Any,
    target_sd: Dict[str, torch.Tensor],
    *,
    zero_missing_lora_b: bool,
) -> Dict[str, torch.Tensor]:
    backup = actor.loop_state_dict()
    param_map = {actor._canonical_loop_key(n): p for n, p in actor.all_loop_named_parameters()}
    with torch.no_grad():
        for k, p in param_map.items():
            if k in target_sd:
                if tuple(target_sd[k].shape) != tuple(p.shape):
                    raise ValueError(
                        f"State swap shape mismatch on {k}: target {tuple(target_sd[k].shape)} vs model {tuple(p.shape)}"
                    )
                p.copy_(target_sd[k].to(device=p.device, dtype=p.dtype))
            elif zero_missing_lora_b and k.endswith(".lora_b"):
                p.zero_()
    actor.workspace_entry._eval_zero_cache.clear()
    for m in actor.cross_pass_mixers.values():
        m._eval_zero_cache.clear()
    for mod in actor._core_loras + actor._coda_loras:
        mod._eval_b_is_zero = None
    return backup


def _train_worker(
    rank: int,
    world_size: int,
    gpu_group: Tuple[int, ...],
    master_addr: str,
    master_port: int,
    prompts: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if world_size > 1:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://{master_addr}:{master_port}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(hours=2),
        )

    from transformers import AutoTokenizer
    from selfloop_rl.qwen4_adapter import (
        BatchedLoopedQwen4MoeGenerator,
        LoopedQwen4Moe,
        LoopNextConfig,
        load_qwen4_moe_pipeline_2gpu,
    )

    seed = int(args_dict["seed"]) + rank * 997
    random.seed(seed)
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(args_dict["model_path"], trust_remote_code=True)
    end_think_id = tok.convert_tokens_to_ids("</think>")
    if not isinstance(end_think_id, int) or end_think_id < 0:
        end_think_id = 248069
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 248044
    eos_ids = [tok.eos_token_id or 248046, 248044]

    dev1 = "cuda:0" if len(gpu_group) == 1 else "cuda:1"
    pipe = load_qwen4_moe_pipeline_2gpu(
        args_dict["model_path"],
        split_layer=args_dict["split_layer"],
        dev0="cuda:0",
        dev1=dev1,
        ple_device=args_dict["ple_device"],
        compute_dtype=torch.bfloat16,
        experts_impl=args_dict["experts_impl"],
    )

    if args_dict["init_ckpt"]:
        from selfloop_rl.qwen4_adapter.qwen4_moe_loop import infer_loop_config_from_ckpt, resolve_checkpoint_spec

        ckpt_p, meta_p = resolve_checkpoint_spec(args_dict["init_ckpt"])
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if (meta_p and meta_p.exists()) else {}
        raw_t = st_torch.load_file(str(ckpt_p), device="cpu")
        cfg = pipe.text_model.config
        base_lcfg = infer_loop_config_from_ckpt(
            meta,
            raw_t,
            default_hc_count=int(cfg.hc_count),
            default_hidden_size=int(cfg.hidden_size),
        )
        overrides: Dict[str, Any] = {}
        req_coda_layers = int(args_dict["coda_lora_layers"])
        if req_coda_layers >= 0 and req_coda_layers != base_lcfg.coda_lora_layers:
            overrides["coda_lora_layers"] = req_coda_layers
            if req_coda_layers > 0 and base_lcfg.coda_lora_rank == 0:
                overrides["coda_lora_rank"] = int(args_dict["coda_lora_rank"])
        if int(args_dict["max_trained_passes"]) > 0:
            overrides["max_trained_passes"] = int(args_dict["max_trained_passes"])
        allow_expand = bool(overrides.get("coda_lora_layers", base_lcfg.coda_lora_layers) > base_lcfg.coda_lora_layers)
        actor = LoopedQwen4Moe.from_checkpoint(
            pipe,
            args_dict["init_ckpt"],
            verify_sha256=True,
            strict=not allow_expand,
            **overrides,
        )
        if allow_expand:
            old_coda_end = base_lcfg.core_end + base_lcfg.coda_lora_layers
            cur_keys = {actor._canonical_loop_key(n) for n, _ in actor.all_loop_named_parameters()}
            loaded_canon = _load_canonical_ref_state(args_dict["init_ckpt"], actor)
            bad_missing = [
                k
                for k in sorted(cur_keys - set(loaded_canon.keys()))
                if not (k.startswith("layers.") and int(k.split(".")[1]) >= old_coda_end)
            ]
            if bad_missing:
                raise KeyError(f"Unexpected missing keys outside expanded Coda layers: {bad_missing[:5]}")
    else:
        cfg = pipe.text_model.config
        actor = LoopedQwen4Moe(
            pipe,
            LoopNextConfig(
                core_start=12,
                core_end=28,
                num_passes=args_dict["ut_steps_student"],
                max_trained_passes=(int(args_dict["max_trained_passes"]) if int(args_dict["max_trained_passes"]) > 0 else 4),
                hc_count=int(cfg.hc_count),
                hidden_size=int(cfg.hidden_size),
                mixer_layers=(15, 19, 23, 27),
                lora_rank=int(args_dict["lora_rank"]),
                coda_lora_rank=int(args_dict["coda_lora_rank"]),
                coda_lora_layers=(int(args_dict["coda_lora_layers"]) if int(args_dict["coda_lora_layers"]) >= 0 else 8),
                gate_lora_rank=int(args_dict["gate_lora_rank"]),
            ),
        )
    actor.loop_cfg.grad_checkpoint = True
    actor.loop_cfg.fp32_lora_eval = True
    for mod in actor._core_loras + actor._coda_loras:
        mod.fp32_eval = True
    gen = BatchedLoopedQwen4MoeGenerator(actor, pad_token_id=pad_id, eos_token_ids=eos_ids)

    is_ctrl = bool(args_dict["control_t1"])
    freeze_lora = bool(args_dict["freeze_lora"])
    if is_ctrl:
        for p in actor.workspace_entry.parameters():
            p.requires_grad_(False)
        for p in actor.cross_pass_mixers.parameters():
            p.requires_grad_(False)
    if freeze_lora:
        actor.set_lora_trainable(core=False, coda=False)

    ref_spec = str(args_dict["ref_ckpt"]).strip() or str(args_dict["init_ckpt"]).strip()
    ref_tensors = _load_canonical_ref_state(ref_spec, actor) if ref_spec else actor.loop_state_dict()

    groups, gate_params, mixer_params = actor.parameter_groups(
        base_lr=args_dict["lr"],
        gate_lr_mult=args_dict["gate_lr_mult"],
        weight_decay=float(args_dict["weight_decay"]),
        lora_lr=float(args_dict["lora_lr"]) if float(args_dict["lora_lr"]) > 0.0 else None,
        scale_lora_by_out_dim=bool(args_dict["scale_lora_by_out_dim"]),
    )
    all_trainable = [p for p in actor.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    out_dir = Path(args_dict["output_dir"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        n_tr = sum(p.numel() for p in all_trainable)
        init_diag = actor.gate_diagnostics()
        print(
            f"[SelfLoop-Qwen4] world_size={world_size}, trainable_params={n_tr:,}, "
            f"control_t1={is_ctrl}, freeze_lora={freeze_lora}, ppo_epochs={args_dict['ppo_epochs']}, "
            f"init_lora_b_rms={init_diag['mean_lora_b_rms']}, init_tanh_gs={init_diag['mean_abs_tanh_gs']}",
            flush=True,
        )

    ut_s = 1 if is_ctrl else int(args_dict["ut_steps_student"])
    ut_t = int(args_dict["ut_steps_teacher"])
    distill_w = 0.0 if is_ctrl else float(args_dict["distill_weight"])
    cond_dcsd = bool(args_dict["conditional_dcsd"])
    mix_prob = 0.0 if is_ctrl else float(args_dict["mix_pass_prob"])
    mix_val = int(args_dict["mix_pass_value"])
    ppo_epochs = max(1, int(args_dict["ppo_epochs"]))
    skip_zero_adv_dcsd = bool(args_dict["skip_zero_adv_dcsd"])
    rollout_mb = int(args_dict["rollout_micro_batch"])
    beta_kl = float(args_dict["beta_kl"])
    eps_low = float(args_dict["eps_low"])
    eps_high = float(args_dict["eps_high"])
    group_sz = int(args_dict["group_size"])
    p_per_rep = int(args_dict["prompts_per_replica"])
    max_seq_len = int(args_dict["max_seq_len"])
    head_dev = actor.lm_head.weight.device
    offload_prepared = len(gpu_group) == 1
    aes_beta = float(args_dict["aes_beta"])
    aes_q = float(args_dict["aes_quantile"])
    loss_per_depth = bool(args_dict["loss_per_depth"])
    loss_agg = str(args_dict["loss_agg"])
    mask_trunc_neg = bool(args_dict["mask_truncated_neg"])
    max_new_toks = int(args_dict["max_new_tokens"])
    use_fdr = bool(args_dict["use_fdr"])
    fdr_sampler = (
        OnlineFDRSampler(len(prompts), anchor_easy_weight=float(args_dict["fdr_easy_weight"]))
        if use_fdr
        else None
    )
    fdr_state_path = out_dir / "fdr_state.json"

    rng = random.Random(int(args_dict["seed"]) + rank * 131)
    mix_rng = random.Random(int(args_dict["seed"]) + rank * 7919 + 3)
    log_path = out_dir / "train_metrics.jsonl"

    init_step = int(args_dict["init_step"])
    if fdr_sampler is not None and init_step > 0 and fdr_state_path.exists():
        fdr_sampler.load_state_dict(json.loads(fdr_state_path.read_text(encoding="utf-8")))
    for _ in range(init_step * p_per_rep):
        rng.randrange(len(prompts))
    cb_window = int(args_dict["abort_rolling_window"])
    cb_history = _load_cb_history(log_path, cb_window) if init_step > 0 else []
    if rank == 0:
        cb_min_acc = float(args_dict["abort_min_rolling_acc"])
        cb_min_end = float(args_dict["abort_min_end_think"])
        cb_max_kl = float(args_dict["abort_max_kl_ref"])
        if cb_window > 0 and (cb_min_acc > 0.0 or cb_min_end > 0.0 or cb_max_kl > 0.0):
            print(
                f"[SelfLoop-RL] circuit_breaker ACTIVE window={cb_window} "
                f"min_acc={cb_min_acc} min_end_think={cb_min_end} max_kl_ref={cb_max_kl} "
                f"seeded={len(cb_history)}",
                flush=True,
            )
        else:
            print("[SelfLoop-RL] circuit_breaker DISABLED", flush=True)

    for step in range(init_step + 1, int(args_dict["total_steps"]) + 1):
        t0 = time.perf_counter()
        if fdr_sampler is not None:
            batch_indices = fdr_sampler.sample(rng, p_per_rep, step)
        else:
            batch_indices = [rng.randrange(len(prompts)) for _ in range(p_per_rep)]
        batch_items = [prompts[idx] for idx in batch_indices]

        prompt_ids_list: List[List[int]] = []
        group_passes: List[int] = []
        for it in batch_items:
            msg = build_prompt_for_item(it, task="auto")
            msgs = [{"role": "user", "content": msg}]
            kw: Dict[str, Any] = {"enable_thinking": True}
            if args_dict["reasoning_effort"]:
                kw["reasoning_effort"] = args_dict["reasoning_effort"]
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            prompt_ids_list.append(tok.encode(p_txt, add_special_tokens=False))
            g_t = mix_val if (mix_prob > 0.0 and mix_rng.random() < mix_prob) else ut_s
            group_passes.append(g_t)

        # 1. Rollout per prompt-group depth `g_t`
        actor.eval()
        samples_by_prompt: List[List[Any]] = [[] for _ in range(len(prompt_ids_list))]
        for unique_t in sorted(set(group_passes)):
            p_indices = [idx for idx, gt in enumerate(group_passes) if gt == unique_t]
            expanded_pids = [prompt_ids_list[idx] for idx in p_indices for _ in range(group_sz)]
            if rollout_mb > 0 and len(expanded_pids) > rollout_mb:
                flat_smps = []
                for mb0 in range(0, len(expanded_pids), rollout_mb):
                    flat_smps.extend(
                        gen.generate_batch(
                            expanded_pids[mb0 : mb0 + rollout_mb],
                            num_passes=unique_t,
                            control_t1=is_ctrl,
                            max_new_tokens=args_dict["max_new_tokens"],
                            temperature=args_dict["temperature"],
                            top_p=args_dict["top_p"],
                            top_k=args_dict["top_k"],
                            seed=seed + step * 37 + unique_t * 11 + mb0,
                        )
                    )
            else:
                flat_smps = gen.generate_batch(
                    expanded_pids,
                    num_passes=unique_t,
                    control_t1=is_ctrl,
                    max_new_tokens=args_dict["max_new_tokens"],
                    temperature=args_dict["temperature"],
                    top_p=args_dict["top_p"],
                    top_k=args_dict["top_k"],
                    seed=seed + step * 37 + unique_t * 11,
                )
            for pos, orig_p_idx in enumerate(p_indices):
                samples_by_prompt[orig_p_idx] = flat_smps[pos * group_sz : (pos + 1) * group_sz]
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Grade & compute SelfLoop-RL group advantages
        rollout_rows: List[Dict[str, Any]] = []
        local_corr = 0
        local_total = 0
        local_think = 0
        local_end = 0
        local_masked_trunc = 0
        all_pairs: List[Tuple[Dict[str, Any], str]] = []
        all_decoded: List[List[Tuple[Any, str]]] = []
        for it, sub in zip(batch_items, samples_by_prompt):
            sub_dec: List[Tuple[Any, str]] = []
            for smp in sub:
                txt = clean_decoded_text(tok.decode(smp.token_ids, skip_special_tokens=False))
                all_pairs.append((it, txt))
                sub_dec.append((smp, txt))
            all_decoded.append(sub_dec)

        graded_all = verify_rollouts_batch(all_pairs, max_workers=16) if all_pairs else []
        grade_cursor = 0
        for p_idx, (it, p_ids, g_t) in enumerate(zip(batch_items, prompt_ids_list, group_passes)):
            group = []
            grp_corr = 0
            grp_tot = 0
            for smp, txt in all_decoded[p_idx]:
                score, _ = graded_all[grade_cursor]
                grade_cursor += 1
                ok = score > 0.5
                grp_corr += int(ok)
                grp_tot += 1
                stats = compute_think_stats(smp.token_ids, txt, end_think_id)
                local_total += 1
                local_corr += int(ok)
                local_think += stats["think_tokens"]
                local_end += int(stats["has_end_think"])
                row_extra: Dict[str, int] = {}
                if "target_think_tokens" in it and isinstance(it["target_think_tokens"], (int, float)):
                    row_extra["target_think_tokens"] = int(it["target_think_tokens"])
                if "len_ramp_tokens" in it and isinstance(it["len_ramp_tokens"], (int, float)):
                    row_extra["len_ramp_tokens"] = int(it["len_ramp_tokens"])
                if (
                    isinstance(it.get("passed_tests"), (int, float))
                    and not isinstance(it.get("passed_tests"), bool)
                    and isinstance(it.get("total_tests"), (int, float))
                    and not isinstance(it.get("total_tests"), bool)
                ):
                    row_extra["passed_tests"] = int(it["passed_tests"])
                    row_extra["total_tests"] = int(it["total_tests"])
                group.append(
                    {
                        "correct": float(score),
                        "think_tokens": stats["think_tokens"],
                        "has_end_think": stats["has_end_think"],
                        "difficulty": it.get("difficulty", ""),
                        "suite": it.get("suite", ""),
                        **row_extra,
                        "token_ids": smp.token_ids,
                        "prompt_ids": p_ids,
                    }
                )
            if fdr_sampler is not None:
                fdr_sampler.update(batch_indices[p_idx], grp_corr, grp_tot, step)
            corr_closed_lens = [int(x["think_tokens"]) for x in group if x["correct"] > 0.5 and x["has_end_think"]]
            grp_t_ref = min(corr_closed_lens) if corr_closed_lens else 0
            scored = compute_selfloop_rewards(
                group,
                is_short=args_dict["is_short"],
                target_think_tokens=args_dict["target_think_tokens"],
                len_ramp_tokens=args_dict["len_ramp_tokens"],
                len_alpha=args_dict["len_alpha"],
                len_beta=args_dict["len_beta"],
                min_correct_reward=args_dict["min_correct_reward"],
                max_correct_reward=args_dict["max_correct_reward"],
                unclosed_correct_reward=args_dict["unclosed_correct_reward"],
                adv_norm=args_dict["adv_norm"],
                use_adaptive_length=bool(args_dict["adaptive_length"]),
                length_mode=str(args_dict["length_mode"]),
                use_spr=bool(args_dict["use_spr"]),
            )
            for r in scored:
                if len(r["prompt_ids"]) >= max_seq_len - 1:
                    continue
                raw_resp_len = len(r["token_ids"])
                seq_truncated = (len(r["prompt_ids"]) + raw_resp_len) > max_seq_len
                full = (r["prompt_ids"] + list(r["token_ids"]))[:max_seq_len]
                if len(full) <= len(r["prompt_ids"]) + 1:
                    continue
                if _should_mask_truncated_neg(
                    resp_tokens=raw_resp_len,
                    max_new_tokens=max_new_toks,
                    seq_truncated=seq_truncated,
                    advantage=float(r["advantage"]),
                    correct=float(r["correct"]),
                    enabled=mask_trunc_neg,
                ):
                    local_masked_trunc += 1
                    continue
                keep_for_aes = bool(
                    aes_beta > 0.0
                    and r["correct"] > 0.5
                    and r["has_end_think"]
                    and grp_t_ref > 0
                    and int(r["think_tokens"]) > grp_t_ref
                )
                if abs(r["advantage"]) < 1e-4 and (not keep_for_aes) and (
                    skip_zero_adv_dcsd or not (distill_w > 0.0 and ut_t > g_t and r["correct"] > 0.5)
                ):
                    continue
                rollout_rows.append(
                    {
                        "full_ids": full,
                        "resp_start": len(r["prompt_ids"]),
                        "adv": float(r["advantage"]),
                        "correct": float(r["correct"]),
                        "num_passes": int(g_t),
                        "t_ref": int(grp_t_ref),
                        "think_tokens": int(r["think_tokens"]),
                    }
                )

        # 3. Precompute detached anchors + old_logp + ref_logp + optional conditional T=ut_t teacher hidden states
        actor.eval()
        prepared: List[Dict[str, Any]] = []
        with torch.no_grad():
            for row in rollout_rows:
                ids_t = torch.tensor(row["full_ids"], dtype=torch.long).unsqueeze(0)
                attn = torch.ones_like(ids_t)
                anchor_h, cmm, cm, pe0, pe1 = actor.produce_boundary_anchor(ids_t, attention_mask=attn)
                row_t = int(row["num_passes"])
                out_old = actor.forward_from_anchor(
                    anchor_h, cmm, cm, pe0, pe1, num_passes=row_t, control_t1=is_ctrl
                )
                old_logp, _, old_ent = _chunked_resp_logprob_and_kl(
                    actor.lm_head,
                    out_old.last_hidden_state,
                    ids_t.to(head_dev),
                    row["resp_start"],
                    return_entropy=(aes_beta > 0.0),
                )
                if aes_beta > 0.0 and old_ent is not None:
                    adv_tok = _compute_aes_token_advantages(
                        row["adv"],
                        old_ent,
                        is_correct=(row["correct"] > 0.5),
                        t_ref=int(row["t_ref"]),
                        beta_aes=aes_beta,
                        q_quantile=aes_q,
                        think_end_pos=int(row["think_tokens"]),
                    )
                else:
                    adv_tok = None
                h_teacher = None
                if distill_w > 0.0 and ut_t > row_t and row["correct"] > 0.5 and not is_ctrl:
                    out_t = actor.forward_from_anchor(anchor_h, cmm, cm, pe0, pe1, num_passes=ut_t)
                    if cond_dcsd:
                        t_logp, _, _ = _chunked_resp_logprob_and_kl(
                            actor.lm_head, out_t.last_hidden_state, ids_t.to(head_dev), row["resp_start"]
                        )
                        if float(t_logp.mean().item()) > float(old_logp.mean().item()):
                            h_teacher = out_t.last_hidden_state.detach()
                    else:
                        h_teacher = out_t.last_hidden_state.detach()
                    del out_t
                prepared.append(
                    {
                        "ids_head": ids_t.to(head_dev),
                        "resp_start": row["resp_start"],
                        "adv": row["adv"],
                        "adv_tok": adv_tok,
                        "num_passes": row_t,
                        "anchor_h": _move_to_device(anchor_h, "cpu") if offload_prepared else anchor_h,
                        "cmm": _move_to_device(cmm, "cpu") if offload_prepared else cmm,
                        "cm": _move_to_device(cm, "cpu") if offload_prepared else cm,
                        "pe0": _move_to_device(pe0, "cpu") if offload_prepared else pe0,
                        "pe1": _move_to_device(pe1, "cpu") if offload_prepared else pe1,
                        "old_logp": old_logp.detach(),
                        "ref_logp": old_logp.detach(),
                        "h_teacher": _move_to_device(h_teacher, "cpu") if offload_prepared else h_teacher,
                    }
                )
                del anchor_h, cmm, cm, pe0, pe1, out_old, h_teacher
            if offload_prepared:
                torch.cuda.empty_cache()

            if beta_kl > 0.0 and prepared:
                cur_sd_backup = _swap_actor_state(actor, ref_tensors, zero_missing_lora_b=True)
                try:
                    for item in prepared:
                        a_h = _move_to_device(item["anchor_h"], actor.dev0) if offload_prepared else item["anchor_h"]
                        a_cmm = _move_to_device(item["cmm"], actor.dev0) if offload_prepared else item["cmm"]
                        a_cm = _move_to_device(item["cm"], actor.dev0) if offload_prepared else item["cm"]
                        a_pe0 = _move_to_device(item["pe0"], actor.dev0) if offload_prepared else item["pe0"]
                        a_pe1 = _move_to_device(item["pe1"], actor.dev0) if offload_prepared else item["pe1"]
                        out_ref = actor.forward_from_anchor(
                            a_h,
                            a_cmm,
                            a_cm,
                            a_pe0,
                            a_pe1,
                            num_passes=item["num_passes"],
                            control_t1=is_ctrl,
                        )
                        r_logp, _, _ = _chunked_resp_logprob_and_kl(
                            actor.lm_head, out_ref.last_hidden_state, item["ids_head"], item["resp_start"]
                        )
                        item["ref_logp"] = r_logp.detach()
                        del a_h, a_cmm, a_cm, a_pe0, a_pe1, out_ref, r_logp
                finally:
                    _swap_actor_state(actor, cur_sd_backup, zero_missing_lora_b=False)
                if offload_prepared:
                    torch.cuda.empty_cache()

        # 4. Backward pass over trainable loop/LoRA parameters (`ppo_epochs` updates)
        actor.train()
        local_toks = sum(x["old_logp"].shape[1] for x in prepared)
        local_seqs = len(prepared)
        has_any_t = torch.tensor([1 if prepared else 0], dtype=torch.int64)
        if world_size > 1:
            dist.all_reduce(has_any_t, op=dist.ReduceOp.MAX)
            t_cnt = torch.tensor([float(local_toks), float(local_seqs)], dtype=torch.float64)
            dist.all_reduce(t_cnt, op=dist.ReduceOp.SUM)
            global_tok_mean = max(1.0, t_cnt[0].item() / world_size)
            global_seq_mean = max(1.0, t_cnt[1].item() / world_size)
        else:
            global_tok_mean = max(1.0, float(local_toks))
            global_seq_mean = max(1.0, float(local_seqs))
        global_has_any = int(has_any_t.item()) > 0

        pg_sum = 0.0
        kl_sum = 0.0
        dist_sum = 0.0
        gnorm = 0.0
        if loss_per_depth:
            known_depths = sorted({ut_s, mix_val} if mix_prob > 0.0 else {ut_s})
            tok_vec = torch.zeros(len(known_depths), dtype=torch.float64)
            d_to_i = {d: i for i, d in enumerate(known_depths)}
            for item in prepared:
                d_key = int(item["num_passes"])
                if d_key in d_to_i:
                    tok_vec[d_to_i[d_key]] += 1.0 if loss_agg == "seq_mean" else float(item["old_logp"].shape[1])
            if world_size > 1:
                dist.all_reduce(tok_vec, op=dist.ReduceOp.SUM)
            g_tok_by_d = {d: float(tok_vec[i].item()) for i, d in enumerate(known_depths)}
            depth_weights = _compute_depth_loss_weights(
                prepared, global_tok_by_depth=g_tok_by_d, loss_agg=loss_agg
            )
        else:
            depth_weights = [1.0] * len(prepared)
        for _ppo_ep in range(ppo_epochs):
            opt.zero_grad(set_to_none=True)
            ep_pg = 0.0
            ep_kl = 0.0
            ep_dist = 0.0
            for item, d_weight in zip(prepared, depth_weights):
                a_h = _move_to_device(item["anchor_h"], actor.dev0) if offload_prepared else item["anchor_h"]
                a_cmm = _move_to_device(item["cmm"], actor.dev0) if offload_prepared else item["cmm"]
                a_cm = _move_to_device(item["cm"], actor.dev0) if offload_prepared else item["cm"]
                a_pe0 = _move_to_device(item["pe0"], actor.dev0) if offload_prepared else item["pe0"]
                a_pe1 = _move_to_device(item["pe1"], actor.dev0) if offload_prepared else item["pe1"]
                a_ht = _move_to_device(item["h_teacher"], head_dev) if offload_prepared else item["h_teacher"]
                out_new = actor.forward_from_anchor(
                    a_h,
                    a_cmm,
                    a_cm,
                    a_pe0,
                    a_pe1,
                    num_passes=item["num_passes"],
                    control_t1=is_ctrl,
                )
                new_logp, dcsd_kl, _ = _chunked_resp_logprob_and_kl(
                    actor.lm_head,
                    out_new.last_hidden_state,
                    item["ids_head"],
                    item["resp_start"],
                    h_teacher=a_ht,
                )
                ratio = torch.exp((new_logp - item["old_logp"]).clamp(-5.0, 5.0))
                adv = item["adv_tok"].to(new_logp.device) if item["adv_tok"] is not None else item["adv"]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
                pg_tok = -torch.min(surr1, surr2)
                loss_tok = pg_tok * d_weight

                if beta_kl > 0.0:
                    log_r = torch.clamp(item["ref_logp"] - new_logp, -10.0, 10.0)
                    kl_ref = torch.clamp(torch.exp(log_r) - log_r - 1.0, 0.0, 10.0)
                    loss_tok = loss_tok + beta_kl * kl_ref
                    ep_kl += float(kl_ref.mean().item() if loss_agg == "seq_mean" else kl_ref.sum().item())

                if dcsd_kl is not None and distill_w > 0.0:
                    loss_tok = loss_tok + distill_w * dcsd_kl
                    ep_dist += float(dcsd_kl.mean().item() if loss_agg == "seq_mean" else dcsd_kl.sum().item())

                seq_len = int(new_logp.shape[1])
                scale = _compute_rollout_loss_scale(
                    seq_len=seq_len,
                    loss_agg=loss_agg,
                    global_tok_mean=global_tok_mean,
                    global_seq_mean=global_seq_mean,
                )
                loss = loss_tok.sum() * scale
                loss.backward()
                ep_pg += float(pg_tok.mean().item() if loss_agg == "seq_mean" else pg_tok.sum().item())
                del a_h, a_cmm, a_cm, a_pe0, a_pe1, a_ht, out_new, new_logp, dcsd_kl, loss_tok, loss

            if world_size > 1 and global_has_any:
                for p in all_trainable:
                    g_cpu = torch.zeros_like(p, device="cpu") if p.grad is None else p.grad.detach().cpu()
                    dist.all_reduce(g_cpu, op=dist.ReduceOp.SUM)
                    g_cpu.div_(world_size)
                    p.grad = g_cpu.to(p.device)

            if global_has_any:
                gnorm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
                opt.step()
            pg_sum = ep_pg
            kl_sum = ep_kl
            dist_sum = ep_dist

        # Gather metrics across replicas
        metrics_vec = torch.tensor(
            [
                float(local_corr),
                float(local_total),
                float(local_think),
                float(local_end),
                float(pg_sum),
                float(kl_sum),
                float(dist_sum),
                float(local_toks),
                float(local_seqs),
                float(local_masked_trunc),
            ],
            dtype=torch.float64,
        )
        if world_size > 1:
            dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)

        tot_r = max(1.0, metrics_vec[1].item())
        tot_denom = max(1.0, metrics_vec[8].item() if loss_agg == "seq_mean" else metrics_vec[7].item())
        rec = {
            "step": step,
            "freeze_lora": freeze_lora,
            "loss_agg": loss_agg,
            "masked_trunc": int(metrics_vec[9].item()),
            "acc": round(100.0 * metrics_vec[0].item() / tot_r, 2),
            "avg_think_toks": round(metrics_vec[2].item() / tot_r, 1),
            "end_think_rate": round(100.0 * metrics_vec[3].item() / tot_r, 1),
            "pg_loss": round(metrics_vec[4].item() / tot_denom, 5),
            "kl_ref": round(metrics_vec[5].item() / tot_denom, 5),
            "dcsd_kl": round(metrics_vec[6].item() / tot_denom, 5),
            "grad_norm": round(gnorm, 4),
            "zero_grad_step": not global_has_any,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        if global_has_any:
            cb_history.append(
                {
                    "acc": float(rec["acc"]),
                    "end_think_rate": float(rec["end_think_rate"]),
                    "kl_ref": float(rec["kl_ref"]),
                }
            )
        trip_reason = _check_rl_circuit_breaker(
            cb_history,
            window=int(args_dict["abort_rolling_window"]),
            min_rolling_acc=float(args_dict["abort_min_rolling_acc"]),
            min_end_think=float(args_dict["abort_min_end_think"]),
            max_kl_ref=float(args_dict["abort_max_kl_ref"]),
        )
        if rank == 0:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if trip_reason is not None:
                alert = {"step": step, "event": "CIRCUIT_BREAKER_TRIPPED", "reason": trip_reason}
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(alert) + "\n")
                print(json.dumps(alert), flush=True)
            elif step % int(args_dict["save_every"]) == 0 or step == int(args_dict["total_steps"]):
                ckpt_p = out_dir / f"ckpt_step_{step:03d}.safetensors"
                actor.save_alesha_v3_checkpoint(ckpt_p, step=step, extra_meta=rec)
                if fdr_sampler is not None:
                    fdr_state_path.write_text(json.dumps(fdr_sampler.state_dict()), encoding="utf-8")

        gc.collect()
        torch.cuda.empty_cache()
        if trip_reason is not None:
            if world_size > 1:
                dist.destroy_process_group()
            raise RuntimeError(f"RL circuit breaker tripped at step {step}: {trip_reason}")

    if world_size > 1:
        dist.destroy_process_group()


def _terminate_workers(procs: List[mp.Process], timeout_s: float = 5.0) -> None:
    for q in procs:
        if q.is_alive():
            q.terminate()
    deadline = time.monotonic() + timeout_s
    for q in procs:
        q.join(timeout=max(0.0, deadline - time.monotonic()))
    for q in procs:
        if q.is_alive():
            q.kill()
    for q in procs:
        q.join(timeout=2.0)


def main() -> None:
    mp.set_start_method("spawn", force=True)
    ap = argparse.ArgumentParser(description="SelfLoop-RL trainer for Looped Qwen4-35B-A3B")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--ref_ckpt", default="")
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--gpus_per_replica", type=int, default=2, choices=[1, 2])
    ap.add_argument("--master_addr", default="127.0.0.1")
    ap.add_argument("--master_port", type=int, default=0)
    ap.add_argument("--rank_offset", type=int, default=0)
    ap.add_argument("--global_world_size", type=int, default=0)
    ap.add_argument("--split_layer", type=int, default=20)
    ap.add_argument("--ple_device", default="cpu")
    ap.add_argument("--experts_impl", default="grouped_mm", choices=["eager", "grouped_mm", "batched_mm"])
    ap.add_argument("--ut_steps_student", type=int, default=3)
    ap.add_argument("--ut_steps_teacher", type=int, default=4)
    ap.add_argument("--mix_pass_prob", type=float, default=0.0)
    ap.add_argument("--mix_pass_value", type=int, default=4)
    ap.add_argument("--distill_weight", type=float, default=0.05)
    ap.add_argument("--conditional_dcsd", action="store_true", default=True)
    ap.add_argument("--no_conditional_dcsd", dest="conditional_dcsd", action="store_false")
    ap.add_argument("--skip_zero_adv_dcsd", action="store_true", default=False)
    ap.add_argument("--ppo_epochs", type=int, default=2)
    ap.add_argument("--beta_kl", type=float, default=0.005)
    ap.add_argument("--eps_low", type=float, default=0.2)
    ap.add_argument("--eps_high", type=float, default=0.28)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora_lr", type=float, default=0.0)
    ap.add_argument("--gate_lr_mult", type=float, default=10.0)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--scale_lora_by_out_dim", action="store_true", default=True)
    ap.add_argument("--no_scale_lora_by_out_dim", dest="scale_lora_by_out_dim", action="store_false")
    ap.add_argument("--max_trained_passes", type=int, default=-1)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--coda_lora_rank", type=int, default=16)
    ap.add_argument("--coda_lora_layers", type=int, default=-1)
    ap.add_argument("--gate_lora_rank", type=int, default=8)
    ap.add_argument("--control_t1", action="store_true", default=False)
    ap.add_argument(
        "--freeze_lora",
        action="store_true",
        default=False,
        help="Pure-channel RL: freeze all Core/Coda/Router LoRAs and horizon gates (train entry+mixer+gates only)",
    )
    ap.add_argument("--total_steps", type=int, default=40)
    ap.add_argument("--init_step", type=int, default=0)
    ap.add_argument("--prompts_per_replica", type=int, default=1)
    ap.add_argument("--group_size", type=int, default=6)
    ap.add_argument("--rollout_micro_batch", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--max_seq_len", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--reasoning_effort", default="")
    ap.add_argument("--is_short", action="store_true", default=True)
    ap.add_argument("--no_short", dest="is_short", action="store_false")
    ap.add_argument("--adaptive_length", action="store_true", default=False)
    ap.add_argument("--length_mode", default="legacy", choices=["legacy", "free_zone"])
    ap.add_argument("--use_spr", action="store_true", default=False)
    ap.add_argument("--aes_beta", type=float, default=0.0)
    ap.add_argument("--aes_quantile", type=float, default=0.90)
    ap.add_argument("--loss_per_depth", action="store_true", default=False)
    ap.add_argument("--use_fdr", action="store_true", default=False)
    ap.add_argument("--fdr_easy_weight", type=float, default=0.20)
    ap.add_argument("--target_think_tokens", type=int, default=700)
    ap.add_argument("--len_ramp_tokens", type=int, default=2000)
    ap.add_argument("--len_alpha", type=float, default=0.35)
    ap.add_argument("--len_beta", type=float, default=0.35)
    ap.add_argument("--min_correct_reward", type=float, default=0.55)
    ap.add_argument("--max_correct_reward", type=float, default=1.35)
    ap.add_argument("--unclosed_correct_reward", type=float, default=0.25)
    ap.add_argument("--adv_norm", default="std", choices=["none", "std"])
    ap.add_argument(
        "--loss_agg",
        default="token_mean",
        choices=["token_mean", "seq_mean"],
        help="Policy loss aggregation: token_mean (default) or seq_mean (Dr.GRPO length-unbiased)",
    )
    ap.add_argument(
        "--mask_truncated_neg",
        action="store_true",
        default=False,
        help="DAPO overlong filtering: drop failed budget-truncated rollouts from policy updates",
    )
    ap.add_argument("--save_every", type=int, default=10)
    ap.add_argument("--abort_rolling_window", type=int, default=10)
    ap.add_argument("--abort_min_rolling_acc", type=float, default=35.0)
    ap.add_argument("--abort_min_end_think", type=float, default=50.0)
    ap.add_argument("--abort_max_kl_ref", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.control_t1 and args.freeze_lora:
        raise ValueError("Cannot combine --control_t1 with --freeze_lora (0 trainable parameters)")

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpr = int(args.gpus_per_replica)
    if len(gpus) < gpr or len(gpus) % gpr != 0:
        raise ValueError(f"--gpus count ({len(gpus)}) must be divisible by --gpus_per_replica ({gpr})")
    pairs = [tuple(gpus[i : i + gpr]) for i in range(0, len(gpus), gpr)]

    prompts = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    master_addr, port, rank_offset, global_world_size = _resolve_dist_topology(
        local_world_size=len(pairs),
        master_addr=args.master_addr,
        master_port=args.master_port,
        rank_offset=args.rank_offset,
        global_world_size=args.global_world_size,
    )
    args_dict = vars(args)
    is_multinode = global_world_size > len(pairs)
    out_dir_p = Path(args.output_dir)
    abort_sentinel = out_dir_p / ".abort_multinode"
    abort_token = f"{master_addr}:{port}"
    if is_multinode:
        out_dir_p.mkdir(parents=True, exist_ok=True)
        if rank_offset == 0 and abort_sentinel.exists() and abort_sentinel.read_text(encoding="utf-8").strip() == abort_token:
            abort_sentinel.unlink(missing_ok=True)

    procs: List[mp.Process] = []
    try:
        for r, pair in enumerate(pairs):
            p = mp.Process(
                target=_train_worker,
                args=(rank_offset + r, global_world_size, pair, master_addr, port, prompts, args_dict),
            )
            p.start()
            procs.append(p)
        while any(p.is_alive() for p in procs):
            if is_multinode and abort_sentinel.exists():
                try:
                    if abort_sentinel.read_text(encoding="utf-8").strip() == abort_token:
                        _terminate_workers(procs)
                        raise RuntimeError(f"Peer node signaled multi-node abort for {abort_token}")
                except OSError:
                    pass
            for p in procs:
                if not p.is_alive() and p.exitcode not in (None, 0):
                    if is_multinode:
                        abort_sentinel.write_text(abort_token + "\n", encoding="utf-8")
                    _terminate_workers(procs)
                    raise RuntimeError(f"Training worker exited with code {p.exitcode}")
            time.sleep(0.5)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                if is_multinode:
                    abort_sentinel.write_text(abort_token + "\n", encoding="utf-8")
                _terminate_workers(procs)
                raise RuntimeError(f"Training worker exited with code {p.exitcode}")
    except BaseException:
        if is_multinode and not abort_sentinel.exists():
            try:
                abort_sentinel.write_text(abort_token + "\n", encoding="utf-8")
            except OSError:
                pass
        _terminate_workers(procs)
        raise


if __name__ == "__main__":
    main()
