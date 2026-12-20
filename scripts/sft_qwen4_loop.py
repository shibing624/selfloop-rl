#!/usr/bin/env python3
"""Two-Stage Channel-First Multi-Depth SFT trainer for Looped Qwen4-35B-A3B (`qwen4_moe`).

Supports:
  - Stage 1A (`step <= freeze_lora_steps`): train only `workspace_entry` + `cross_pass_mixers`
  - Stage 1B (`step > freeze_lora_steps`): unfreeze Core `L12..27` + Router + Early Coda `L28..35` LoRAs
    while keeping Final Readout Coda `L36..39` frozen and applying `anchor_dropout` (`force_carry`)
  - Matched `Control-NoLoop` SFT-T1 (`--control_t1`)
  - Multi-replica 2-GPU pipeline DP synced over `gloo`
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
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.distributed as dist
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfloop_rl.qwen4_adapter import chunked_head_ce_kl_stop


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < 0:
        return 0.0
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def _effective_anchor_dropout(
    step: int,
    freeze_lora_steps: int,
    target_dropout: float,
    ramp_steps: int,
    is_ctrl: bool,
) -> float:
    if is_ctrl or target_dropout <= 0.0 or (freeze_lora_steps > 0 and step <= freeze_lora_steps):
        return 0.0
    if ramp_steps <= 0:
        return float(target_dropout)
    elapsed = step - freeze_lora_steps if freeze_lora_steps > 0 else step
    scale = min(1.0, max(0.0, float(elapsed) / float(ramp_steps)))
    return float(target_dropout) * scale


def compute_think_token_mask(
    input_ids: torch.Tensor,
    think_start_id: int,
    think_end_id: int,
    prompt_len: int,
) -> torch.Tensor:
    """Mark tokens inside `<think> ... </think>` spans at next-token prediction positions."""
    ids = input_ids.tolist()
    n = len(ids)
    mask = [False] * n
    in_think = False
    for pos in range(n):
        tok = ids[pos]
        if tok == think_start_id:
            in_think = True
        elif tok == think_end_id:
            in_think = False
        if in_think and pos >= max(0, prompt_len - 1):
            mask[pos] = True
    return torch.tensor(mask, dtype=torch.bool)


def _prepare_row_tensors(
    row: Dict[str, Any],
    max_seq_len: int,
    think_start_id: int,
    end_think_id: int,
    head_dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    full_ids = list(row["full_ids"])[:max_seq_len]
    prompt_len = min(int(row["prompt_len"]), len(full_ids))
    ids_t = torch.tensor(full_ids, dtype=torch.long).unsqueeze(0)
    attn = torch.ones_like(ids_t)
    L = ids_t.shape[1]
    labels = torch.full((1, L), -100, dtype=torch.long, device=head_dev)
    if L > prompt_len and prompt_len >= 1:
        labels[0, prompt_len - 1 : L - 1] = ids_t[0, prompt_len:L].to(head_dev)
    think_mask = compute_think_token_mask(ids_t.squeeze(0), think_start_id, end_think_id, prompt_len).unsqueeze(0).to(
        head_dev
    )
    valid = labels != -100
    n_sup = int(valid.sum().item())
    ce_weights = valid.float()
    return ids_t, attn, labels, think_mask, ce_weights, n_sup


@torch.no_grad()
def _evaluate_validation(
    actor: Any,
    val_rows: List[Dict[str, Any]],
    *,
    rank: int,
    world_size: int,
    max_seq_len: int,
    think_start_id: int,
    end_think_id: int,
    stop_ids: Sequence[int],
    include_t4: bool,
) -> Dict[str, float]:
    if not val_rows:
        return {}
    was_training = actor.training
    actor.eval()
    head_dev = actor.lm_head.weight.device
    arms: List[Tuple[str, Dict[str, Any]]] = [
        ("nll_base_t1", dict(num_passes=1, anchor_only=False, control_t1=False)),
        ("nll_t2", dict(num_passes=2, anchor_only=False, control_t1=False)),
        ("nll_anchor_only_t2", dict(num_passes=2, anchor_only=True, control_t1=False)),
        ("nll_t3", dict(num_passes=3, anchor_only=False, control_t1=False)),
        ("nll_anchor_only_t3", dict(num_passes=3, anchor_only=True, control_t1=False)),
    ]
    if include_t4:
        arms.append(("nll_t4", dict(num_passes=4, anchor_only=False, control_t1=False)))
    if actor.loop_cfg.lora_rank > 0:
        arms.append(("nll_control_t1", dict(num_passes=1, anchor_only=False, control_t1=True)))

    sums = [0.0 for _ in arms]
    local_tok = 0
    shard = val_rows[rank::world_size]
    for row in shard:
        ids_t, attn, labels, _tm, _cw, n_val = _prepare_row_tensors(
            row, max_seq_len, think_start_id, end_think_id, head_dev
        )
        if n_val == 0:
            continue
        anchor_h, cmm, cm, pe0, pe1 = actor.produce_boundary_anchor(ids_t, attention_mask=attn)
        local_tok += n_val
        for idx_a, (_arm_name, kw) in enumerate(arms):
            out = actor.forward_from_anchor(anchor_h, cmm, cm, pe0, pe1, **kw)
            res = chunked_head_ce_kl_stop(
                out.last_hidden_state, actor.lm_head.weight, labels, stop_token_ids=stop_ids
            )
            sums[idx_a] += float(res["ce"].item()) * n_val

    vec = torch.tensor(sums + [float(local_tok)], dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

    tot_tok = max(1.0, float(vec[-1].item()))
    metrics = {arm_name: float(vec[idx_a].item()) / tot_tok for idx_a, (arm_name, _) in enumerate(arms)}
    metrics["loop_gain_t2"] = metrics["nll_base_t1"] - metrics["nll_t2"]
    metrics["state_gain_t2"] = metrics["nll_anchor_only_t2"] - metrics["nll_t2"]
    metrics["loop_gain_t3"] = metrics["nll_base_t1"] - metrics["nll_t3"]
    metrics["state_gain_t3"] = metrics["nll_anchor_only_t3"] - metrics["nll_t3"]
    if was_training:
        actor.train()
    return metrics


def _train_worker(
    rank: int,
    world_size: int,
    gpu_group: Tuple[int, ...],
    master_port: int,
    train_rows: List[Dict[str, Any]],
    val_rows: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if world_size > 1:
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{master_port}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(hours=2),
        )

    from transformers import AutoTokenizer
    from selfloop_rl.qwen4_adapter import LoopedQwen4Moe, LoopNextConfig, load_qwen4_moe_pipeline_2gpu

    seed = int(args_dict["seed"]) + rank * 997
    random.seed(seed)
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(args_dict["model_path"], trust_remote_code=True)
    end_think_id = tok.convert_tokens_to_ids("</think>")
    if not isinstance(end_think_id, int) or end_think_id < 0:
        end_think_id = 248069
    think_start_id = tok.convert_tokens_to_ids("<think>")
    if not isinstance(think_start_id, int) or think_start_id < 0:
        think_start_id = 248068
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248046
    stop_ids = (int(end_think_id), int(eos_id))

    dev1 = "cuda:0" if len(gpu_group) == 1 else "cuda:1"
    pipe = load_qwen4_moe_pipeline_2gpu(
        args_dict["model_path"],
        split_layer=int(args_dict["split_layer"]),
        dev0="cuda:0",
        dev1=dev1,
        ple_device=args_dict["ple_device"],
        compute_dtype=torch.bfloat16,
        experts_impl=args_dict["experts_impl"],
    )

    pass_choices = [int(x) for x in str(args_dict["train_passes"]).split(",") if x.strip()]
    pass_weights = [float(x) for x in str(args_dict["train_pass_weights"]).split(",") if x.strip()]
    if len(pass_weights) != len(pass_choices):
        pass_weights = [1.0 for _ in pass_choices]
    mixer_layers = tuple(int(x) for x in str(args_dict["mixer_layers"]).split(",") if x.strip())
    cfg = pipe.text_model.config
    is_ctrl = bool(args_dict["control_t1"])

    loop_cfg = LoopNextConfig(
        core_start=int(args_dict["core_start"]),
        core_end=int(args_dict["core_end"]),
        num_passes=1 if is_ctrl else max(pass_choices),
        max_passes=int(args_dict["max_passes"]),
        max_trained_passes=1 if is_ctrl else int(args_dict["max_trained_passes"]),
        hc_count=int(cfg.hc_count),
        hidden_size=int(cfg.hidden_size),
        entry_rank=int(args_dict["entry_rank"]),
        mixer_rank=int(args_dict["mixer_rank"]),
        mixer_layers=mixer_layers,
        lora_rank=int(args_dict["lora_rank"]),
        lora_alpha=float(args_dict["lora_alpha"]),
        coda_lora_rank=0 if int(args_dict["lora_rank"]) == 0 else int(args_dict["coda_lora_rank"]),
        coda_lora_layers=int(args_dict["coda_lora_layers"]),
        gate_lora_rank=int(args_dict["gate_lora_rank"]),
        coda_gate_lora_rank=int(args_dict["coda_gate_lora_rank"]),
        delta_rms_match=bool(args_dict["delta_rms_match"]),
        anchor_dropout=float(args_dict["anchor_dropout"]),
        grad_checkpoint=True,
    )
    actor = LoopedQwen4Moe(pipe, loop_cfg)
    if args_dict["init_ckpt"]:
        init_meta = actor.load_loop_checkpoint(
            args_dict["init_ckpt"],
            verify_sha256=True,
            strict=not bool(args_dict["allow_partial_init"]),
        )
        if rank == 0:
            print(f"[SelfLoop-SFT] Loaded init_ckpt={args_dict['init_ckpt']} step={init_meta.get('step', '?')}", flush=True)

    # For Control-NoLoop SFT-T1, freeze bridge modules so only LoRAs train.
    if is_ctrl:
        for p in actor.workspace_entry.parameters():
            p.requires_grad_(False)
        for p in actor.cross_pass_mixers.parameters():
            p.requires_grad_(False)

    groups, gate_params, lora_or_mixer_params = actor.parameter_groups(
        base_lr=float(args_dict["lr"]),
        gate_lr_mult=float(args_dict["gate_lr_mult"]),
        weight_decay=float(args_dict["weight_decay"]),
        lora_lr=float(args_dict["lora_lr"]),
        scale_lora_by_out_dim=bool(args_dict["scale_lora_by_out_dim"]),
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)

    state_gate_pg = next((pg for pg in opt.param_groups if pg.get("group_name") == "gates_state"), None)
    state_gate_set = {id(p) for p in (state_gate_pg["params"] if state_gate_pg else [])}
    state_gate_only = [p for p in gate_params if id(p) in state_gate_set]
    other_gate_only = [p for p in gate_params if id(p) not in state_gate_set]
    all_opt_params = [p for pg in opt.param_groups for p in pg["params"]]

    out_dir = Path(args_dict["output_dir"])
    log_path = out_dir / "sft_metrics.jsonl"
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        n_tr = sum(p.numel() for p in all_opt_params)
        print(f"[SelfLoop-SFT] world_size={world_size}, opt_params={n_tr:,}, control_t1={is_ctrl}", flush=True)

    total_steps = int(args_dict["total_steps"])
    freeze_lora_steps = int(args_dict["freeze_lora_steps"])
    warmup_steps = int(args_dict["warmup_steps"])
    phase_b_warmup = int(args_dict["phase_b_lora_warmup"])
    grad_accum = int(args_dict["grad_accum"])
    max_seq_len = int(args_dict["max_seq_len"])
    head_dev = actor.lm_head.weight.device

    step_rng = random.Random(int(args_dict["seed"]))
    row_rng = random.Random(int(args_dict["seed"]) + rank * 131 + 17)
    best_val_nll = float("inf")

    if val_rows:
        val0 = _evaluate_validation(
            actor,
            val_rows,
            rank=rank,
            world_size=world_size,
            max_seq_len=max_seq_len,
            think_start_id=think_start_id,
            end_think_id=end_think_id,
            stop_ids=stop_ids,
            include_t4=(4 in pass_choices),
        )
        if rank == 0:
            print("[val step 0]", json.dumps({k: round(v, 5) for k, v in val0.items()}), flush=True)
        best_val_nll = float(val0.get("nll_t3", val0.get("nll_t2", float("inf"))))

    actor.train()
    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        lora_frozen = bool(freeze_lora_steps > 0 and step <= freeze_lora_steps and not is_ctrl)
        actor.set_lora_trainable(core=not lora_frozen, coda=not lora_frozen)

        lr_mult = _cosine_lr_mult(step - 1, total_steps, warmup_steps)
        if not lora_frozen and not is_ctrl and step > freeze_lora_steps:
            lr_mult = lr_mult * float(args_dict["stage1b_bridge_scale"])
        lora_mult = (
            0.0
            if lora_frozen
            else (
                _cosine_lr_mult(
                    step - 1 - freeze_lora_steps,
                    max(1, total_steps - freeze_lora_steps),
                    max(1, phase_b_warmup),
                )
                if freeze_lora_steps > 0 and not is_ctrl
                else lr_mult
            )
        )
        for pg in opt.param_groups:
            is_lora_pg = str(pg.get("group_name", "")).startswith("lora_")
            pg["lr"] = pg["base_lr"] * (lora_mult if is_lora_pg else lr_mult)

        chosen_T = 1 if is_ctrl else step_rng.choices(pass_choices, weights=pass_weights, k=1)[0]
        opt.zero_grad(set_to_none=True)

        tot_loss = tot_ce = tot_kl = tot_stop = tot_prog = 0.0
        tot_valid = 0
        mb_batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
        for _ in range(grad_accum):
            row = train_rows[row_rng.randrange(len(train_rows))]
            ids_t, attn, labels, think_mask, ce_weights, n_sup = _prepare_row_tensors(
                row, max_seq_len, think_start_id, end_think_id, head_dev
            )
            if n_sup == 0:
                continue
            mb_batch.append((ids_t, attn, labels, think_mask, ce_weights, math.sqrt(float(n_sup))))

        denom_sqrt = max(1e-6, sum(item[5] for item in mb_batch))
        eff_anchor_drop = _effective_anchor_dropout(
            step=step,
            freeze_lora_steps=freeze_lora_steps,
            target_dropout=float(args_dict["anchor_dropout"]),
            ramp_steps=int(args_dict["anchor_dropout_ramp_steps"]),
            is_ctrl=is_ctrl,
        )
        for ids_t, attn, labels, think_mask, ce_weights, w_sqrt in mb_batch:
            mb_scale = w_sqrt / denom_sqrt
            anchor_h, cmm, cm, pe0, pe1 = actor.produce_boundary_anchor(ids_t, attention_mask=attn)
            force_carry_mb = bool(
                eff_anchor_drop > 0.0 and row_rng.random() < eff_anchor_drop
            )
            want_prog_d1 = bool((not is_ctrl) and chosen_T >= 2 and float(args_dict["prog_w_d1"]) > 0.0)
            want_prog_prev = bool((not is_ctrl) and chosen_T >= 3 and float(args_dict["prog_w_prev"]) > 0.0)
            out = actor.forward_from_anchor(
                anchor_h,
                cmm,
                cm,
                pe0,
                pe1,
                num_passes=chosen_T,
                force_carry=force_carry_mb,
                control_t1=is_ctrl,
                return_teacher_coda=(float(args_dict["lam_kl"]) > 0.0 or float(args_dict["lam_stop"]) > 0.0),
                prog_targets=labels if (want_prog_d1 or want_prog_prev) else None,
                compute_d1_ref_nll=want_prog_d1,
                compute_prev_ref_nll=want_prog_prev,
            )
            res = chunked_head_ce_kl_stop(
                out.last_hidden_state,
                actor.lm_head.weight,
                labels,
                h_teacher=out.teacher_hidden_state,
                ce_mask=ce_weights,
                lam_kl=float(args_dict["lam_kl"]),
                lam_stop=float(args_dict["lam_stop"]),
                stop_mask=think_mask,
                stop_token_ids=stop_ids,
                prog_think_mask=think_mask,
                ref_nll_d1=out.d1_valid_nll if want_prog_d1 else None,
                ref_nll_prev=out.prev_valid_nll if want_prog_prev else None,
                prog_w_d1=float(args_dict["prog_w_d1"]) if want_prog_d1 else 0.0,
                prog_m_d1=float(args_dict["prog_m_d1"]),
                prog_w_prev=float(args_dict["prog_w_prev"]) if want_prog_prev else 0.0,
                prog_m_prev=float(args_dict["prog_m_prev"]),
            )
            (res["loss"] * mb_scale).backward()
            tot_loss += float(res["loss"].item()) * mb_scale
            tot_ce += float(res["ce"].item()) * mb_scale
            tot_kl += float(res["kl"].item()) * mb_scale
            tot_stop += float(res["stop"].item()) * mb_scale
            tot_prog += float(res["prog"].item()) * mb_scale
            tot_valid += int(res["n_valid"].item())

        if world_size > 1:
            for p in all_opt_params:
                if not p.requires_grad:
                    continue
                g_cpu = torch.zeros_like(p, device="cpu") if p.grad is None else p.grad.detach().cpu()
                dist.all_reduce(g_cpu, op=dist.ReduceOp.SUM)
                g_cpu.div_(world_size)
                p.grad = g_cpu.to(p.device)

        # Per-group gradient norm clipping (state_gate, other_gate, lora_or_mixer) to keep gate updates bounded.
        active_sg = [p for p in state_gate_only if p.requires_grad and p.grad is not None]
        active_og = [p for p in other_gate_only if p.requires_grad and p.grad is not None]
        active_lm = [p for p in lora_or_mixer_params if p.requires_grad and p.grad is not None]
        gn_gs = float(clip_grad_norm_(active_sg, 1.0).item()) if active_sg else 0.0
        gn_og = float(clip_grad_norm_(active_og, 1.0).item()) if active_og else 0.0
        gnorm_gates = math.hypot(gn_gs, gn_og)
        gnorm_lora = float(clip_grad_norm_(active_lm, 1.0).item()) if active_lm else 0.0
        opt.step()

        metrics_vec = torch.tensor(
            [tot_loss, tot_ce, tot_kl, tot_stop, tot_prog, float(tot_valid)],
            dtype=torch.float64,
        )
        if world_size > 1:
            dist.all_reduce(metrics_vec, op=dist.ReduceOp.SUM)
        denom_r = float(max(1, world_size))
        rec: Dict[str, Any] = {
            "step": step,
            "T": chosen_T,
            "lora_frozen": lora_frozen,
            "anchor_dropout": round(eff_anchor_drop, 4),
            "loss": round(metrics_vec[0].item() / denom_r, 5),
            "ce": round(metrics_vec[1].item() / denom_r, 5),
            "kl": round(metrics_vec[2].item() / denom_r, 5),
            "stop_bern_kl": round(metrics_vec[3].item() / denom_r, 6),
            "prog": round(metrics_vec[4].item() / denom_r, 5),
            "valid_tokens": int(metrics_vec[5].item()),
            "gnorm_gates": round(gnorm_gates, 4),
            "gnorm_lora": round(gnorm_lora, 4),
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        if step % 10 == 0 or step == 1 or step == total_steps:
            rec.update(actor.gate_diagnostics())

        is_phase_a_end = bool(freeze_lora_steps > 0 and step == freeze_lora_steps)
        should_eval = (
            step % int(args_dict["save_every"]) == 0
            or is_phase_a_end
            or step == int(args_dict["abort_check_step"])
            or step == total_steps
        )
        if should_eval:
            gc.collect()
            torch.cuda.empty_cache()
            val_m = _evaluate_validation(
                actor,
                val_rows,
                rank=rank,
                world_size=world_size,
                max_seq_len=max_seq_len,
                think_start_id=think_start_id,
                end_think_id=end_think_id,
                stop_ids=stop_ids,
                include_t4=(4 in pass_choices),
            )
            rec.update({k: round(v, 5) for k, v in val_m.items()})
            if rank == 0:
                actor.save_alesha_v3_checkpoint(out_dir / f"ckpt_step_{step:03d}.safetensors", step=step, extra_meta=rec)
                cur_nll = float(val_m.get("nll_t3", val_m.get("nll_t2", float("inf"))))
                if val_m and cur_nll < best_val_nll:
                    best_val_nll = cur_nll
                    actor.save_alesha_v3_checkpoint(out_dir / "ckpt_best.safetensors", step=step, extra_meta=rec)
                if step == total_steps:
                    actor.save_alesha_v3_checkpoint(out_dir / "ckpt_final.safetensors", step=step, extra_meta=rec)

            if (
                bool(args_dict["strict_gates"])
                and not is_ctrl
                and val_m
                and step == int(args_dict["abort_check_step"])
                and val_m.get("loop_gain_t2", 0.0) < float(args_dict["abort_min_loop_gain"])
            ):
                if rank == 0:
                    with log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                raise SystemExit(
                    f"[GATE ABORT] Step {step}: loop_gain_t2={val_m.get('loop_gain_t2', 0.0):.5f} "
                    f"< {args_dict['abort_min_loop_gain']}"
                )

        if rank == 0:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)

        gc.collect()
        torch.cuda.empty_cache()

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
    ap = argparse.ArgumentParser(description="Two-Stage Channel-First Multi-Depth SFT for Looped Qwen4-35B-A3B")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--allow_partial_init", action="store_true", default=False)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", default="")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--gpus_per_replica", type=int, default=2, choices=[1, 2])
    ap.add_argument("--split_layer", type=int, default=20)
    ap.add_argument("--ple_device", default="cpu")
    ap.add_argument("--experts_impl", default="grouped_mm", choices=["eager", "grouped_mm", "batched_mm"])
    ap.add_argument("--core_start", type=int, default=12)
    ap.add_argument("--core_end", type=int, default=28)
    ap.add_argument("--mixer_layers", default="15,19,23,27")
    ap.add_argument("--entry_rank", type=int, default=128)
    ap.add_argument("--mixer_rank", type=int, default=128)
    ap.add_argument("--lora_rank", type=int, default=16)
    ap.add_argument("--lora_alpha", type=float, default=32.0)
    ap.add_argument("--coda_lora_rank", type=int, default=16)
    ap.add_argument("--coda_lora_layers", type=int, default=8)
    ap.add_argument("--gate_lora_rank", type=int, default=8)
    ap.add_argument("--coda_gate_lora_rank", type=int, default=0)
    ap.add_argument("--max_passes", type=int, default=8)
    ap.add_argument("--max_trained_passes", type=int, default=4)
    ap.add_argument("--train_passes", default="2,3,4")
    ap.add_argument("--train_pass_weights", default="0.2,0.5,0.3")
    ap.add_argument("--control_t1", action="store_true", default=False)
    ap.add_argument("--delta_rms_match", action="store_true", default=True)
    ap.add_argument("--no_delta_rms_match", dest="delta_rms_match", action="store_false")
    ap.add_argument("--total_steps", type=int, default=450)
    ap.add_argument("--freeze_lora_steps", type=int, default=150)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--phase_b_lora_warmup", type=int, default=15)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_seq_len", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--stage1b_bridge_scale", type=float, default=0.6)
    ap.add_argument("--lora_lr", type=float, default=3e-5)
    ap.add_argument("--gate_lr_mult", type=float, default=12.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--scale_lora_by_out_dim", action="store_true", default=True)
    ap.add_argument("--no_scale_lora_by_out_dim", dest="scale_lora_by_out_dim", action="store_false")
    ap.add_argument("--anchor_dropout", type=float, default=0.25)
    ap.add_argument("--anchor_dropout_ramp_steps", type=int, default=80)
    ap.add_argument("--lam_kl", type=float, default=0.15)
    ap.add_argument("--lam_stop", type=float, default=0.10)
    ap.add_argument("--prog_w_d1", type=float, default=0.25)
    ap.add_argument("--prog_m_d1", type=float, default=0.015)
    ap.add_argument("--prog_w_prev", type=float, default=0.15)
    ap.add_argument("--prog_m_prev", type=float, default=0.008)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--abort_check_step", type=int, default=75)
    ap.add_argument("--abort_min_loop_gain", type=float, default=0.008)
    ap.add_argument("--strict_gates", action="store_true", default=False)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpr = int(args.gpus_per_replica)
    if len(gpus) < gpr or len(gpus) % gpr != 0:
        raise ValueError(f"--gpus count ({len(gpus)}) must be divisible by --gpus_per_replica ({gpr})")
    pairs = [tuple(gpus[i : i + gpr]) for i in range(0, len(gpus), gpr)]

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = (
        [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.val_jsonl
        else []
    )
    if not train_rows:
        raise ValueError(f"Empty training dataset: {args.train_jsonl}")

    port = _find_free_port()
    args_dict = vars(args)
    procs: List[mp.Process] = []
    try:
        for r, pair in enumerate(pairs):
            p = mp.Process(target=_train_worker, args=(r, len(pairs), pair, port, train_rows, val_rows, args_dict))
            p.start()
            procs.append(p)
        while any(p.is_alive() for p in procs):
            for p in procs:
                if not p.is_alive() and p.exitcode not in (None, 0):
                    _terminate_workers(procs)
                    raise RuntimeError(f"SFT worker exited with code {p.exitcode}")
            time.sleep(0.5)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                _terminate_workers(procs)
                raise RuntimeError(f"SFT worker exited with code {p.exitcode}")
    except BaseException:
        _terminate_workers(procs)
        raise


if __name__ == "__main__":
    main()
