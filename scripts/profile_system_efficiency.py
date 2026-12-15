import argparse
import json
import os
import time
from typing import Any

import torch
from transformers import AutoConfig, AutoTokenizer


def pick_stratified_subset(eval_jsonl: str, per_suite: int = 20) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in open(eval_jsonl, encoding="utf-8") if l.strip()]
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_suite.setdefault(r["suite"], []).append(r)
    picked = []
    for s in sorted(by_suite.keys()):
        picked.extend(by_suite[s][:per_suite])
    return picked


def analytical_cost(cfg_dict: dict[str, Any], ut_steps: int, avg_in: float, avg_out: float) -> dict[str, float]:
    """Compute exact per-token KV cache (KB) and analytical forward FLOPs (GFLOPs/request)."""
    n_layers = int(cfg_dict["num_hidden_layers"])
    h = int(cfg_dict["hidden_size"])
    inter = int(cfg_dict["intermediate_size"])
    n_heads = int(cfg_dict["num_attention_heads"])
    n_kv = int(cfg_dict.get("num_key_value_heads", n_heads))
    head_dim = int(cfg_dict.get("head_dim", h // n_heads))
    vocab = int(cfg_dict["vocab_size"])
    is_ouro = cfg_dict.get("model_type") == "ouro"
    T = ut_steps if is_ouro else 1

    # KV cache per token in bf16 (2 bytes): 2 (K,V) * layers * n_kv * head_dim * 2B * T
    kv_bytes_per_tok = 2 * n_layers * n_kv * head_dim * 2 * T
    kv_kb_per_tok = kv_bytes_per_tok / 1024.0
    kv_mb_per_req = (avg_in + avg_out) * kv_bytes_per_tok / (1024.0 * 1024.0)

    # Non-embedding linear params per layer (SwiGLU MLP + QKV + O):
    # Q: h * (n_heads*head_dim), K/V: 2 * h * (n_kv*head_dim), O: (n_heads*head_dim) * h
    # MLP (gate, up, down): 3 * h * inter
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    layer_params = 2 * h * q_dim + 2 * h * kv_dim + 3 * h * inter
    active_non_emb_params = T * n_layers * layer_params
    lm_head_params = h * vocab

    # Forward FLOPs ~ 2 * active_params_per_tok * S + 4 * T * n_layers * n_heads * head_dim * (S^2 / 2)
    S = avg_in + avg_out
    linear_flops = 2.0 * (active_non_emb_params + lm_head_params) * S
    attn_flops = 2.0 * T * n_layers * q_dim * (S * S)
    total_gflops = (linear_flops + attn_flops) / 1e9

    return {
        "effective_layers_per_tok": T * n_layers,
        "kv_kb_per_tok": round(kv_kb_per_tok, 1),
        "kv_mb_per_req": round(kv_mb_per_req, 2),
        "active_params_per_tok_B": round((active_non_emb_params + lm_head_params) / 1e9, 3),
        "total_tflops_per_req": round(total_gflops / 1000.0, 3),
    }


def profile_one(
    label: str,
    model_path: str,
    ut_steps: int,
    no_think: bool,
    items_batch: list[dict[str, Any]],
    items_b1: list[dict[str, Any]],
    max_new_tokens: int = 4096,
    max_model_len: int = 8192,
    gpu_mem_util: float = 0.80,
) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    cfg_dict = cfg.to_dict()
    is_ouro = "ouro" in model_path.lower() or cfg_dict.get("model_type") == "ouro"
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)

    prompts_batch = []
    in_lens_batch = []
    for it in items_batch:
        msg = (
            "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
            + it["problem"]
        )
        msgs = [{"role": "user", "content": msg}]
        try:
            p = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=not no_think
            )
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_batch.append(p)
        in_lens_batch.append(len(tok.encode(p, add_special_tokens=False)))

    prompts_b1 = prompts_batch[: len(items_b1)]

    llm_kwargs = dict(
        model=model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        enable_prefix_caching=False,
    )
    if is_ouro:
        llm_kwargs["hf_overrides"] = {"total_ut_steps": ut_steps}

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens, skip_special_tokens=False)

    # Warmup 2 prompts
    _ = llm.generate(prompts_b1[:2], sp, use_tqdm=False)

    # Batch=1 sequential latency
    b1_latencies = []
    b1_out_toks = []
    for p in prompts_b1:
        t0 = time.perf_counter()
        outs = llm.generate([p], sp, use_tqdm=False)
        dt = time.perf_counter() - t0
        b1_latencies.append(dt)
        b1_out_toks.append(len(outs[0].outputs[0].token_ids))

    # Full batch throughput (N=60)
    t0 = time.perf_counter()
    outs_b = llm.generate(prompts_batch, sp, use_tqdm=False)
    batch_wall_s = time.perf_counter() - t0
    out_lens = [len(o.outputs[0].token_ids) for o in outs_b]
    avg_in = sum(in_lens_batch) / len(in_lens_batch)
    avg_out = sum(out_lens) / len(out_lens)
    total_out = sum(out_lens)

    cost = analytical_cost(cfg_dict, ut_steps, avg_in, avg_out)
    res = {
        "label": label,
        "model_path": model_path,
        "ut_steps": ut_steps if is_ouro else 1,
        "no_think": no_think,
        "n_batch": len(items_batch),
        "n_b1": len(items_b1),
        "avg_prompt_toks": round(avg_in, 1),
        "avg_out_toks_batch": round(avg_out, 1),
        "batch_wall_s": round(batch_wall_s, 2),
        "batch_sec_per_problem": round(batch_wall_s / len(items_batch), 3),
        "batch_problems_per_min": round(60.0 * len(items_batch) / batch_wall_s, 2),
        "batch_out_toks_per_sec": round(total_out / batch_wall_s, 1),
        "b1_avg_out_toks": round(sum(b1_out_toks) / len(b1_out_toks), 1),
        "b1_mean_latency_s": round(sum(b1_latencies) / len(b1_latencies), 2),
        "b1_out_toks_per_sec": round(sum(b1_out_toks) / sum(b1_latencies), 1),
        **cost,
    }

    del llm
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--per_suite", type=int, default=20)
    parser.add_argument("--b1_n", type=int, default=12)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--specs_json", required=True, help="JSON list of {label, model_path, ut_steps, no_think}")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    items_batch = pick_stratified_subset(args.eval_jsonl, per_suite=args.per_suite)
    # Stratified 12 items for B=1 (4 per suite)
    by_s: dict[str, list[dict[str, Any]]] = {}
    for it in items_batch:
        by_s.setdefault(it["suite"], []).append(it)
    items_b1 = []
    per_b1 = max(1, args.b1_n // len(by_s))
    for s in sorted(by_s.keys()):
        items_b1.extend(by_s[s][:per_b1])

    specs = json.loads(args.specs_json)
    results = []
    for sp in specs:
        print(f"[PROFILE] {sp['label']} ...", flush=True)
        r = profile_one(
            label=sp["label"],
            model_path=sp["model_path"],
            ut_steps=int(sp.get("ut_steps", 4)),
            no_think=bool(sp.get("no_think", False)),
            items_batch=items_batch,
            items_b1=items_b1,
        )
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
