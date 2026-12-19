#!/usr/bin/env python3
"""Construct compact Math + Coding + General SFT distillation set and RL hard-problem pool via Rejection Sampling.

Supports both fast `vLLM` T=1 generation (recommended for native Qwen4-35B-A3B sampling)
and `BatchedLoopedQwen4MoeGenerator` fallback (e.g., when re-sampling with a looped checkpoint).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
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

from selfloop_rl.rewards import (
    build_prompt_for_item,
    clean_decoded_text,
    compute_think_stats,
    is_code_item,
    verify_rollouts_batch,
)


def _load_records(paths_csv: str, default_suite: str, max_items: int, seed: int) -> List[Dict[str, Any]]:
    if not paths_csv.strip():
        return []
    rows: List[Dict[str, Any]] = []
    for raw_p in paths_csv.split(","):
        p_str = raw_p.strip()
        if not p_str:
            continue
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Dataset input not found: {p}")
        if p.suffix == ".parquet":
            import pyarrow.parquet as pq

            recs = pq.read_table(str(p)).to_pylist()
        else:
            recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for idx, it in enumerate(recs):
            item = dict(it)
            if "suite" not in item or not item["suite"]:
                item["suite"] = default_suite
            if "id" not in item or not item["id"]:
                item["id"] = f"{default_suite}_{p.stem}_{idx}"
            rows.append(item)
    if max_items > 0 and len(rows) > max_items:
        rng = random.Random(seed)
        rng.shuffle(rows)
        rows = rows[:max_items]
    return rows


def _is_hard_item(it: Dict[str, Any]) -> bool:
    diff = str(it.get("difficulty", "")).lower()
    suite = str(it.get("suite", "")).lower()
    return any(tok in diff or tok in suite for tok in ("hard", "aime", "dapo", "lcb", "livecodebench", "taco"))


def _worker_vllm(
    worker_idx: int,
    n_workers: int,
    gpu_group: Tuple[int, ...],
    items: List[Dict[str, Any]],
    args_dict: Dict[str, Any],
    shard_dir: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_group)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args_dict["model_path"], trust_remote_code=True)
    end_think_id = tok.convert_tokens_to_ids("</think>")
    if not isinstance(end_think_id, int) or end_think_id < 0:
        end_think_id = 248069
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 248046

    shard = items[worker_idx::n_workers]
    if not shard:
        (Path(shard_dir) / f"rank{worker_idx}.json").write_text("[]", encoding="utf-8")
        return

    llm = LLM(
        model=args_dict["model_path"],
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=len(gpu_group),
        gpu_memory_utilization=float(args_dict["gpu_mem_util"]),
        max_model_len=int(args_dict["max_model_len"]),
    )

    k_samples = int(args_dict["k_samples"])
    normal_indices: List[int] = []
    hard_indices: List[int] = []
    prompt_texts: List[str] = []
    prompt_ids_list: List[List[int]] = []

    for i, it in enumerate(shard):
        msg = build_prompt_for_item(it, task="auto")
        msgs = [{"role": "user", "content": msg}]
        kw: Dict[str, Any] = {"enable_thinking": True}
        if args_dict["reasoning_effort"]:
            kw["reasoning_effort"] = args_dict["reasoning_effort"]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        prompt_texts.append(p_txt)
        prompt_ids_list.append(tok.encode(p_txt, add_special_tokens=False))
        if _is_hard_item(it):
            hard_indices.append(i)
        else:
            normal_indices.append(i)

    raw_outputs: Dict[int, List[Tuple[List[int], str, str]]] = {}
    for bucket_idxs, max_tok in (
        (normal_indices, int(args_dict["max_new_tokens"])),
        (hard_indices, int(args_dict["hard_max_new_tokens"])),
    ):
        if not bucket_idxs:
            continue
        sp = SamplingParams(
            n=k_samples,
            temperature=float(args_dict["temperature"]),
            top_p=float(args_dict["top_p"]),
            top_k=int(args_dict["top_k"]),
            max_tokens=max_tok,
            skip_special_tokens=False,
            seed=int(args_dict["seed"]) + worker_idx * 997,
        )
        outs = llm.generate([prompt_texts[i] for i in bucket_idxs], sp, use_tqdm=(worker_idx == 0))
        for i, out in zip(bucket_idxs, outs):
            cands: List[Tuple[List[int], str, str]] = []
            for o in out.outputs:
                tids = list(o.token_ids)
                fin = str(o.finish_reason or "stop")
                if fin == "stop" and (not tids or tids[-1] != eos_id):
                    tids.append(int(eos_id))
                txt = clean_decoded_text(tok.decode(tids, skip_special_tokens=False))
                cands.append((tids, fin, txt))
            raw_outputs[i] = cands

    results = _grade_and_select_shard(shard, prompt_ids_list, raw_outputs, end_think_id)
    (Path(shard_dir) / f"rank{worker_idx}.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


def _worker_pytorch(
    worker_idx: int,
    n_workers: int,
    gpu_group: Tuple[int, ...],
    items: List[Dict[str, Any]],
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

    shard = items[worker_idx::n_workers]
    if not shard:
        (Path(shard_dir) / f"rank{worker_idx}.json").write_text("[]", encoding="utf-8")
        return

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
    if args_dict["init_ckpt"]:
        actor = LoopedQwen4Moe.from_checkpoint(pipe, args_dict["init_ckpt"], verify_sha256=True)
    else:
        cfg = pipe.text_model.config
        actor = LoopedQwen4Moe(
            pipe,
            LoopNextConfig(
                core_start=12,
                core_end=28,
                num_passes=int(args_dict["num_passes"]),
                hc_count=int(cfg.hc_count),
                hidden_size=int(cfg.hidden_size),
                mixer_layers=(15, 19, 23, 27),
            ),
        )
    gen = BatchedLoopedQwen4MoeGenerator(actor, pad_token_id=pad_id, eos_token_ids=eos_ids)

    prompt_ids_list: List[List[int]] = []
    for it in shard:
        msg = build_prompt_for_item(it, task="auto")
        msgs = [{"role": "user", "content": msg}]
        kw: Dict[str, Any] = {"enable_thinking": True}
        if args_dict["reasoning_effort"]:
            kw["reasoning_effort"] = args_dict["reasoning_effort"]
        p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        prompt_ids_list.append(tok.encode(p_txt, add_special_tokens=False))

    k_samples = int(args_dict["k_samples"])
    bsz = int(args_dict["batch_size"])
    num_passes = int(args_dict["num_passes"])
    raw_outputs: Dict[int, List[Tuple[List[int], str, str]]] = {i: [] for i in range(len(shard))}

    for bucket_idxs, max_tok in (
        ([i for i, it in enumerate(shard) if not _is_hard_item(it)], int(args_dict["max_new_tokens"])),
        ([i for i, it in enumerate(shard) if _is_hard_item(it)], int(args_dict["hard_max_new_tokens"])),
    ):
        if not bucket_idxs:
            continue
        t_b = time.perf_counter()
        for b0 in range(0, len(bucket_idxs), bsz):
            sub_idxs = bucket_idxs[b0 : b0 + bsz]
            sub_pids = [prompt_ids_list[i] for i in sub_idxs for _ in range(k_samples)]
            samples = gen.generate_batch(
                sub_pids,
                num_passes=num_passes,
                max_new_tokens=max_tok,
                temperature=float(args_dict["temperature"]),
                top_p=float(args_dict["top_p"]),
                top_k=int(args_dict["top_k"]),
                seed=int(args_dict["seed"]) + worker_idx * 997 + b0,
            )
            for local_pos, idx_i in enumerate(sub_idxs):
                cands = samples[local_pos * k_samples : (local_pos + 1) * k_samples]
                for smp in cands:
                    txt = clean_decoded_text(tok.decode(smp.token_ids, skip_special_tokens=False))
                    raw_outputs[idx_i].append((list(smp.token_ids), smp.finish_reason, txt))
            done = b0 + len(sub_idxs)
            if worker_idx == 0 or done == len(bucket_idxs):
                print(
                    f"[build] worker {worker_idx} max_tok={max_tok} progress {done}/{len(bucket_idxs)} "
                    f"elapsed={time.perf_counter() - t_b:.1f}s",
                    flush=True,
                )
            gc.collect()
            torch.cuda.empty_cache()

    results = _grade_and_select_shard(shard, prompt_ids_list, raw_outputs, end_think_id)
    (Path(shard_dir) / f"rank{worker_idx}.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


def _grade_and_select_shard(
    shard: List[Dict[str, Any]],
    prompt_ids_list: List[List[int]],
    raw_outputs: Dict[int, List[Tuple[List[int], str, str]]],
    end_think_id: int,
) -> List[Dict[str, Any]]:
    pairs: List[Tuple[Dict[str, Any], str]] = []
    pair_map: List[Tuple[int, int]] = []
    for i, it in enumerate(shard):
        is_verifiable = (
            "answer" in it
            or is_code_item(it)
        )
        for j, (_tids, _fin, txt) in enumerate(raw_outputs[i]):
            if is_verifiable:
                pairs.append((it, txt))
                pair_map.append((i, j))

    graded_map: Dict[Tuple[int, int], Tuple[float, str]] = {}
    if pairs:
        graded_vals = verify_rollouts_batch(pairs, max_workers=16)
        for key, res in zip(pair_map, graded_vals):
            graded_map[key] = res

    results: List[Dict[str, Any]] = []
    for i, (it, p_ids) in enumerate(zip(shard, prompt_ids_list)):
        cands = raw_outputs[i]
        is_verifiable = (
            "answer" in it
            or is_code_item(it)
        )
        valid_candidates: List[Dict[str, Any]] = []
        n_correct = 0
        n_truncated = 0
        think_lens: List[int] = []
        for j, (tids, fin, txt) in enumerate(cands):
            stats = compute_think_stats(tids, txt, end_think_id)
            think_lens.append(stats["think_tokens"])
            if fin != "stop":
                n_truncated += 1
            score, reason = graded_map.get((i, j), (1.0 if fin == "stop" else 0.0, "general"))
            passed = score > 0.5
            if passed:
                n_correct += 1
            if passed and fin == "stop" and (not is_verifiable or stats["has_end_think"]):
                valid_candidates.append(
                    {
                        "token_ids": tids,
                        "text": txt,
                        "reason": reason,
                        **stats,
                    }
                )

        best = min(valid_candidates, key=lambda c: c["think_tokens"]) if valid_candidates else None
        results.append(
            {
                "item": it,
                "prompt_ids": p_ids,
                "k": len(cands),
                "pass_rate": round(n_correct / max(1, len(cands)), 4),
                "all_truncated": bool(len(cands) > 0 and n_truncated == len(cands)),
                "mean_think_tokens": round(sum(think_lens) / max(1, len(think_lens)), 1),
                "selected": best,
            }
        )
    return results


def _split_and_write_outputs(
    all_results: List[Dict[str, Any]],
    *,
    out_sft: Path,
    out_val: Path,
    out_hard_rl: Path,
    out_stats: Path,
    val_per_domain: int,
    max_hard_per_domain: int,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    sft_rows: List[Dict[str, Any]] = []
    math_sft: List[Dict[str, Any]] = []
    code_sft: List[Dict[str, Any]] = []
    other_sft: List[Dict[str, Any]] = []

    hard_math: List[Dict[str, Any]] = []
    hard_code: List[Dict[str, Any]] = []
    stats_rows: List[Dict[str, Any]] = []

    for orig_idx, res in enumerate(all_results):
        it = res["item"]
        suite = str(it.get("suite", "default")).lower()
        is_code = is_code_item(it)
        is_math = (not is_code) and ("answer" in it or "math" in suite or "gsm8k" in suite or "aime" in suite or "dapo" in suite)

        stats_rows.append(
            {
                "id": it.get("id", ""),
                "suite": it.get("suite", ""),
                "difficulty": it.get("difficulty", ""),
                "k": res["k"],
                "pass_rate": res["pass_rate"],
                "all_truncated": res["all_truncated"],
                "mean_think_tokens": res["mean_think_tokens"],
                "has_selected": res["selected"] is not None,
            }
        )

        sel = res["selected"]
        if sel is not None:
            p_ids = res["prompt_ids"]
            r_ids = sel["token_ids"]
            row = {
                "_orig_idx": orig_idx,
                "id": it.get("id", ""),
                "suite": it.get("suite", ""),
                "difficulty": it.get("difficulty", ""),
                "domain": "code" if is_code else ("math" if is_math else "general"),
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "full_ids": p_ids + r_ids,
                "prompt_len": len(p_ids),
                "think_tokens": sel["think_tokens"],
                "answer_tokens": sel["answer_tokens"],
                "total_tokens": sel["total_tokens"],
                "text": sel["text"],
            }
            if is_code:
                code_sft.append(row)
            elif is_math:
                math_sft.append(row)
            else:
                other_sft.append(row)

    rng.shuffle(math_sft)
    rng.shuffle(code_sft)
    n_val_m = min(val_per_domain, len(math_sft) // 5 if len(math_sft) > 0 else 0)
    n_val_c = min(val_per_domain, len(code_sft) // 5 if len(code_sft) > 0 else 0)
    val_rows = math_sft[:n_val_m] + code_sft[:n_val_c]
    val_orig_indices = {int(r["_orig_idx"]) for r in val_rows}
    sft_rows = math_sft[n_val_m:] + code_sft[n_val_c:] + other_sft
    for r in val_rows + sft_rows:
        r.pop("_orig_idx", None)
    rng.shuffle(sft_rows)

    # Hard RL filtering excluding held-out validation items (RFC Step 2.1.4)
    for orig_idx, res in enumerate(all_results):
        if orig_idx in val_orig_indices:
            continue
        it = res["item"]
        suite = str(it.get("suite", "default")).lower()
        is_code = is_code_item(it)
        is_math = (not is_code) and ("answer" in it or "math" in suite or "gsm8k" in suite or "aime" in suite or "dapo" in suite)
        pr = float(res["pass_rate"])
        m_th = float(res["mean_think_tokens"])
        keep_rl = ((0.0 < pr < 1.0) or (pr == 1.0 and m_th >= 600.0)) and not (pr == 0.0 and res["all_truncated"])
        if keep_rl:
            rl_item = dict(it)
            rl_item["pass_rate"] = pr
            rl_item["mean_think_tokens"] = m_th
            if is_code:
                hard_code.append(rl_item)
            elif is_math:
                hard_math.append(rl_item)

    rng.shuffle(hard_math)
    rng.shuffle(hard_code)
    hard_rl_rows = hard_math[:max_hard_per_domain] + hard_code[:max_hard_per_domain]
    rng.shuffle(hard_rl_rows)

    for path, data in (
        (out_sft, sft_rows),
        (out_val, val_rows),
        (out_hard_rl, hard_rl_rows),
        (out_stats, stats_rows),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in data) + ("\n" if data else ""), encoding="utf-8")

    return {
        "total_prompts": len(all_results),
        "sft_train_rows": len(sft_rows),
        "val_rows": len(val_rows),
        "hard_rl_rows": len(hard_rl_rows),
        "hard_rl_math": min(len(hard_math), max_hard_per_domain),
        "hard_rl_code": min(len(hard_code), max_hard_per_domain),
    }


def _terminate_workers(procs: List[mp.Process], timeout_s: float = 5.0) -> List[int]:
    for q in procs:
        if q.is_alive():
            q.terminate()
    deadline = time.monotonic() + timeout_s
    for q in procs:
        rem = max(0.0, deadline - time.monotonic())
        q.join(timeout=rem)
    for q in procs:
        if q.is_alive():
            q.kill()
    for q in procs:
        q.join(timeout=2.0)
    return [q.pid for q in procs if q.is_alive() and q.pid is not None]


def main() -> None:
    mp.set_start_method("spawn", force=True)
    ap = argparse.ArgumentParser(description="Build Math+Coding compact SFT dataset and RL hard pool via rejection sampling")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--math_inputs", default="")
    ap.add_argument("--code_inputs", default="")
    ap.add_argument("--general_inputs", default="")
    ap.add_argument("--out_sft_jsonl", required=True)
    ap.add_argument("--out_val_jsonl", required=True)
    ap.add_argument("--out_hard_rl_jsonl", required=True)
    ap.add_argument("--out_stats_jsonl", required=True)
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "pytorch"])
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--gpus_per_replica", type=int, default=1, choices=[1, 2])
    ap.add_argument("--split_layer", type=int, default=20)
    ap.add_argument("--ple_device", default="cpu")
    ap.add_argument("--experts_impl", default="grouped_mm", choices=["eager", "grouped_mm", "batched_mm"])
    ap.add_argument("--gpu_mem_util", type=float, default=0.88)
    ap.add_argument("--max_model_len", type=int, default=12288)
    ap.add_argument("--num_passes", type=int, default=1)
    ap.add_argument("--k_samples", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=6144)
    ap.add_argument("--hard_max_new_tokens", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--reasoning_effort", default="")
    ap.add_argument("--max_math", type=int, default=12000)
    ap.add_argument("--max_code", type=int, default=11000)
    ap.add_argument("--max_general", type=int, default=1000)
    ap.add_argument("--val_per_domain", type=int, default=250)
    ap.add_argument("--max_hard_per_domain", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    items = (
        _load_records(args.math_inputs, "math", args.max_math, args.seed)
        + _load_records(args.code_inputs, "code", args.max_code, args.seed + 1)
        + _load_records(args.general_inputs, "general", args.max_general, args.seed + 2)
    )
    if not items:
        raise ValueError("No input prompts loaded from --math_inputs / --code_inputs / --general_inputs")

    use_vllm = args.backend == "vllm" or (
        args.backend == "auto"
        and not args.init_ckpt
        and int(args.num_passes) == 1
        and importlib.util.find_spec("vllm") is not None
    )
    worker_target = _worker_vllm if use_vllm else _worker_pytorch

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    gpr = int(args.gpus_per_replica)
    if len(gpus) < gpr or len(gpus) % gpr != 0:
        raise ValueError(f"--gpus count ({len(gpus)}) must be divisible by --gpus_per_replica ({gpr})")
    pairs = [tuple(gpus[i : i + gpr]) for i in range(0, len(gpus), gpr)]

    out_sft = Path(args.out_sft_jsonl)
    out_sft.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(tempfile.mkdtemp(prefix=f".{out_sft.stem}_shards_", dir=str(out_sft.parent)))
    args_dict = vars(args)

    procs: List[mp.Process] = []
    try:
        for idx, pair in enumerate(pairs):
            p = mp.Process(target=worker_target, args=(idx, len(pairs), pair, items, args_dict, str(shard_dir)))
            p.start()
            procs.append(p)
        while any(p.is_alive() for p in procs):
            for p in procs:
                if not p.is_alive() and p.exitcode not in (None, 0):
                    stuck = _terminate_workers(procs)
                    raise RuntimeError(
                        f"Dataset worker exited with code {p.exitcode} (shards kept at {shard_dir}, stuck={stuck})"
                    )
            time.sleep(0.5)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                stuck = _terminate_workers(procs)
                raise RuntimeError(
                    f"Dataset worker exited with code {p.exitcode} (shards kept at {shard_dir}, stuck={stuck})"
                )
    except BaseException:
        _terminate_workers(procs)
        raise

    by_rank = [json.loads((shard_dir / f"rank{r}.json").read_text(encoding="utf-8")) for r in range(len(pairs))]
    merged: List[Dict[str, Any]] = []
    max_len = max((len(x) for x in by_rank), default=0)
    for j in range(max_len):
        for r in range(len(pairs)):
            if j < len(by_rank[r]):
                merged.append(by_rank[r][j])
    shutil.rmtree(shard_dir, ignore_errors=True)

    summary = _split_and_write_outputs(
        merged,
        out_sft=out_sft,
        out_val=Path(args.out_val_jsonl),
        out_hard_rl=Path(args.out_hard_rl_jsonl),
        out_stats=Path(args.out_stats_jsonl),
        val_per_domain=int(args.val_per_domain),
        max_hard_per_domain=int(args.max_hard_per_domain),
        seed=int(args.seed),
    )
    summary["backend"] = "vllm" if use_vllm else "pytorch"
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
