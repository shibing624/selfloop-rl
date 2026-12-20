#!/usr/bin/env python3
"""Evaluate Looped Qwen4-35B-A3B (qwen4_moe) across depths (e.g. T=1, 3, 5) via 2-GPU pipeline replicas.

Example (8x H20 -> 4 parallel 2-GPU pipeline workers):
  python scripts/eval_qwen4_loop.py \
    --model_path /path/to/Qwen4-35B-A3B \
    --ckpt /path/to/ckpt_best_alesha_v3.safetensors \
    --eval_jsonl data/eval_240.jsonl \
    --out_json results/qwen4_eval.json \
    --arms t1:1:0.0,t3:3:0.0,t5:5:0.0 \
    --gpus 0,1,2,3,4,5,6,7
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from selfloop_rl.rewards import build_prompt_for_item, clean_decoded_text, compute_think_stats, verify_rollouts_batch


def _mcnemar_exact(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci(flags: List[bool], n_resamples: int = 1000, seed: int = 42) -> Tuple[float, float]:
    n = len(flags)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    vals = [100.0 if f else 0.0 for f in flags]
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[max(0, int(0.025 * n_resamples))]
    hi = means[min(n_resamples - 1, int(0.975 * n_resamples))]
    return round(lo, 2), round(hi, 2)


def _parse_arms(spec: str, *, require_explicit_mode: bool = True) -> List[Tuple[str, int, float, str]]:
    arms: List[Tuple[str, int, float, str]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) in (2, 3) and require_explicit_mode:
            raise ValueError(
                f"Arm spec {part!r} missing explicit 4th mode field (normal|control|anchor_only) "
                "with --require_explicit_mode"
            )
        if len(bits) == 2:
            arms.append((bits[0], int(bits[1]), 0.0, "normal"))
        elif len(bits) == 3:
            arms.append((bits[0], int(bits[1]), float(bits[2]), "normal"))
        elif len(bits) == 4:
            mode = bits[3].strip().lower()
            if mode not in ("normal", "control", "anchor_only"):
                raise ValueError(f"Invalid arm mode {mode!r}; expected normal|control|anchor_only")
            arms.append((bits[0], int(bits[1]), float(bits[2]), mode))
        else:
            raise ValueError(f"Invalid arm spec {part!r}; expected name:passes[:cd_omega[:mode]]")
    if not arms:
        raise ValueError(f"Empty --arms specification: {spec!r}")
    return arms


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


def _worker_fn(
    worker_idx: int,
    n_workers: int,
    gpu_group: Tuple[int, ...],
    items: List[Dict[str, Any]],
    arms: List[Tuple[str, int, float, str]],
    args_dict: Dict[str, Any],
    shard_dir: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from transformers import AutoTokenizer
    from selfloop_rl.qwen4_adapter import (
        BatchedLoopedQwen4MoeGenerator,
        LoopedQwen4Moe,
        LoopNextConfig,
        load_qwen4_moe_pipeline_2gpu,
    )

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

    if args_dict["ckpt"]:
        actor = LoopedQwen4Moe.from_checkpoint(pipe, args_dict["ckpt"], verify_sha256=True)
    else:
        cfg = pipe.text_model.config
        lcfg = LoopNextConfig(
            core_start=12,
            core_end=28,
            num_passes=3,
            hc_count=int(cfg.hc_count),
            hidden_size=int(cfg.hidden_size),
            mixer_layers=(15, 19, 23, 27),
        )
        actor = LoopedQwen4Moe(pipe, lcfg)

    gen = BatchedLoopedQwen4MoeGenerator(actor, pad_token_id=pad_id, eos_token_ids=eos_ids)
    adapter_diag = actor.gate_diagnostics()

    shard = items[worker_idx::n_workers]
    task = str(args_dict["task"])
    prompt_ids: List[List[int]] = []
    for it in shard:
        msg = build_prompt_for_item(it, task=task)
        msgs = [{"role": "user", "content": msg}]
        kw: Dict[str, Any] = {"enable_thinking": True}
        if args_dict["reasoning_effort"]:
            kw["reasoning_effort"] = args_dict["reasoning_effort"]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        prompt_ids.append(tok.encode(p_txt, add_special_tokens=False))

    bsz = int(args_dict["batch_size"])
    n_samples = max(1, int(args_dict["n_samples"]))
    for arm_name, num_passes, cd_omega, arm_mode in arms:
        is_ctrl = arm_mode == "control"
        is_anchor_only = arm_mode == "anchor_only"
        lora_active = is_ctrl or num_passes > 1
        if worker_idx == 0:
            print(
                f"[eval:start] arm={arm_name} T={num_passes} mode={arm_mode} "
                f"control_t1={is_ctrl} anchor_only={is_anchor_only} lora_active={lora_active} "
                f"ckpt_lora_b_rms={adapter_diag['mean_lora_b_rms']} "
                f"ckpt_mean_abs_tanh_gs={adapter_diag['mean_abs_tanh_gs']}",
                flush=True,
            )
        t0 = time.perf_counter()
        records: List[Dict[str, Any]] = []
        for b0 in range(0, len(shard), bsz):
            sub_items = shard[b0 : b0 + bsz]
            sub_pids = prompt_ids[b0 : b0 + bsz]
            for rep_i in range(n_samples):
                samples = gen.generate_batch(
                    sub_pids,
                    num_passes=num_passes,
                    loop_cd_omega=cd_omega,
                    control_t1=is_ctrl,
                    anchor_only=is_anchor_only,
                    max_new_tokens=args_dict["max_new_tokens"],
                    temperature=args_dict["temperature"],
                    top_p=args_dict["top_p"],
                    seed=args_dict["seed"] + b0 + rep_i * 10007,
                )
                decoded = [clean_decoded_text(tok.decode(smp.token_ids, skip_special_tokens=False)) for smp in samples]
                graded = verify_rollouts_batch(list(zip(sub_items, decoded)), max_workers=8, task=task)
                for it, smp, txt, (score, reason) in zip(sub_items, samples, decoded, graded):
                    stats = compute_think_stats(smp.token_ids, txt, end_think_id)
                    records.append(
                        {
                            "id": it.get("id", ""),
                            "suite": it.get("suite", "default"),
                            "difficulty": it.get("difficulty", ""),
                            "sample_idx": rep_i,
                            "correct": bool(score > 0.5),
                            "grade_status": reason,
                            "finish_reason": smp.finish_reason,
                            **stats,
                            "text_tail": txt[-500:],
                        }
                    )
            if worker_idx == 0:
                print(
                    f"[eval:{arm_name}] worker 0 progress {min(b0 + bsz, len(shard))}/{len(shard)} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        out_p = Path(shard_dir) / f"{arm_name}_rank{worker_idx}.json"
        out_p.write_text(
            json.dumps(
                {
                    "wall_s": time.perf_counter() - t0,
                    "control_t1": is_ctrl,
                    "anchor_only": is_anchor_only,
                    "lora_active": lora_active,
                    "checkpoint_adapter_diagnostics": adapter_diag,
                    "records": records,
                }
            ),
            encoding="utf-8",
        )


def _summarize(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0, "acc": 0.0}
    acc = 100.0 * sum(1 for r in records if r["correct"]) / n
    avg_tot = sum(r["total_tokens"] for r in records) / n
    avg_th = sum(r["think_tokens"] for r in records) / n
    end_rate = 100.0 * sum(1 for r in records if r["has_end_think"]) / n
    by_suite: Dict[str, Any] = {}
    for s in sorted({r["suite"] for r in records}):
        sub = [r for r in records if r["suite"] == s]
        sn = len(sub)
        by_suite[s] = {
            "n": sn,
            "acc": round(100.0 * sum(1 for r in sub if r["correct"]) / sn, 2),
            "avg_total_toks": round(sum(r["total_tokens"] for r in sub) / sn, 1),
            "avg_think_toks": round(sum(r["think_tokens"] for r in sub) / sn, 1),
            "end_think_rate": round(100.0 * sum(1 for r in sub if r["has_end_think"]) / sn, 1),
        }
    return {
        "n": n,
        "acc": round(acc, 2),
        "bootstrap_95_ci": list(_bootstrap_ci([bool(r["correct"]) for r in records])),
        "avg_total_toks": round(avg_tot, 1),
        "avg_think_toks": round(avg_th, 1),
        "end_think_rate": round(end_rate, 1),
        "by_suite": by_suite,
    }


def main() -> None:
    mp.set_start_method("spawn", force=True)
    ap = argparse.ArgumentParser(description="Multi-depth evaluator for Looped Qwen4-35B-A3B")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--ckpt", default="", help="Path or HF repo:file to alesha_v3 safetensors adapter")
    ap.add_argument("--eval_jsonl", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--task", default="auto", choices=["auto", "math", "code", "mcq"])
    ap.add_argument("--arms", default="t1:1:0.0:normal,t3:3:0.0:normal,t5:5:0.0:normal")
    ap.add_argument("--require_explicit_mode", action="store_true", default=True)
    ap.add_argument("--allow_implicit_mode", dest="require_explicit_mode", action="store_false")
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--gpus_per_replica", type=int, default=2, choices=[1, 2])
    ap.add_argument("--split_layer", type=int, default=20)
    ap.add_argument("--ple_device", default="cpu")
    ap.add_argument("--experts_impl", default="grouped_mm", choices=["eager", "grouped_mm", "batched_mm"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--n_samples", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--reasoning_effort", default="")
    ap.add_argument("--suite", default="", help="Optional comma-separated suite filter (e.g. aime)")
    ap.add_argument("--item_start", type=int, default=0)
    ap.add_argument("--item_end", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpr = int(args.gpus_per_replica)
    if len(gpus) < gpr or len(gpus) % gpr != 0:
        raise ValueError(f"--gpus count ({len(gpus)}) must be divisible by --gpus_per_replica ({gpr})")
    pairs = [tuple(gpus[i : i + gpr]) for i in range(0, len(gpus), gpr)]

    items = [json.loads(l) for l in Path(args.eval_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.suite:
        wanted = {s.strip() for s in args.suite.split(",") if s.strip()}
        items = [it for it in items if it.get("suite", "default") in wanted]
    if args.item_start > 0 or args.item_end > 0:
        end_i = args.item_end if args.item_end > 0 else len(items)
        items = items[args.item_start : end_i]
    if args.limit > 0:
        items = items[: args.limit]
    arms = _parse_arms(args.arms, require_explicit_mode=bool(args.require_explicit_mode))

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.stem}_shards_", dir=str(out_path.parent)))

    args_dict = vars(args)
    procs: List[mp.Process] = []
    try:
        for idx, pair in enumerate(pairs):
            p = mp.Process(
                target=_worker_fn,
                args=(idx, len(pairs), pair, items, arms, args_dict, str(shard_dir)),
            )
            p.start()
            procs.append(p)
        while any(p.is_alive() for p in procs):
            for p in procs:
                if not p.is_alive() and p.exitcode not in (None, 0):
                    _terminate_workers(procs)
                    raise RuntimeError(f"Worker exited with code {p.exitcode}")
            time.sleep(0.5)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                _terminate_workers(procs)
                raise RuntimeError(f"Worker exited with code {p.exitcode}")

        report: Dict[str, Any] = {
            "model_path": args.model_path,
            "ckpt": args.ckpt,
            "eval_jsonl": args.eval_jsonl,
            "n_items": len(items),
            "arms": {},
        }
        arm_records: Dict[str, List[Dict[str, Any]]] = {}
        for arm_name, num_passes, cd_omega, arm_mode in arms:
            # Interleave shard records back to original order
            by_rank = [
                json.loads((shard_dir / f"{arm_name}_rank{r}.json").read_text(encoding="utf-8"))
                for r in range(len(pairs))
            ]
            merged: List[Dict[str, Any]] = []
            max_len = max(len(x["records"]) for x in by_rank)
            for j in range(max_len):
                for r in range(len(pairs)):
                    if j < len(by_rank[r]["records"]):
                        merged.append(by_rank[r]["records"][j])
            arm_records[arm_name] = merged
            summary = _summarize(merged)
            summary["num_passes"] = num_passes
            summary["cd_omega"] = cd_omega
            summary["mode"] = arm_mode
            summary["control_t1"] = bool(by_rank[0]["control_t1"])
            summary["anchor_only"] = bool(by_rank[0]["anchor_only"])
            summary["lora_active"] = bool(by_rank[0]["lora_active"])
            summary["wall_s"] = round(max(x["wall_s"] for x in by_rank), 1)
            if "checkpoint_adapter_diagnostics" not in report:
                report["checkpoint_adapter_diagnostics"] = by_rank[0]["checkpoint_adapter_diagnostics"]
            report["arms"][arm_name] = summary
    except BaseException:
        _terminate_workers(procs)
        raise
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)

    if arms:
        ref_name = arms[0][0]
        ref_recs = arm_records[ref_name]
        for arm_name, _, _, _ in arms[1:]:
            recs = arm_records[arm_name]
            wins = sum(1 for a, b in zip(ref_recs, recs) if (not a["correct"]) and b["correct"])
            losses = sum(1 for a, b in zip(ref_recs, recs) if a["correct"] and (not b["correct"]))
            report["arms"][arm_name][f"vs_{ref_name}"] = {
                "wins": wins,
                "losses": losses,
                "mcnemar_p": round(_mcnemar_exact(wins, losses), 5),
            }

    report["records_by_arm"] = arm_records
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    compact = {k: v for k, v in report.items() if k != "records_by_arm"}
    print(json.dumps(compact, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
