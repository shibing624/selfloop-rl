import argparse
import json
import os
import re
import sys
import time
from typing import Any

import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer

_BOXED_RE = re.compile(r"\\boxed\{")
_STRIP_SPECIAL_RE = re.compile(r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_of_text\|>")


def clean_decoded_text(txt: str) -> str:
    return _STRIP_SPECIAL_RE.sub("", txt or "")


def check_math_main(solution_str: str, ground_truth: str) -> tuple[bool, str]:
    from math_verify import parse as mv_parse, verify as mv_verify

    text = solution_str or ""
    if "</think>" in text:
        body = text.split("</think>")[-1].strip()
    else:
        body = text.strip()
    if not body:
        return False, "empty"
    if len(body) > 20000:
        body = body[-20000:]
    if not _BOXED_RE.search(body) and _BOXED_RE.search(text):
        body = text[-20000:]
    try:
        gold_str = f"\\boxed{{{ground_truth}}}" if "\\boxed" not in str(ground_truth) else str(ground_truth)
        gold = mv_parse(gold_str, parsing_timeout=5)
        pred = mv_parse(body, parsing_timeout=5)
        return bool(mv_verify(gold, pred, timeout_seconds=5)), "ok"
    except Exception as e:
        return False, f"err:{type(e).__name__}"


def split_think_stats(text: str, tok) -> dict[str, Any]:
    if "</think>" in text:
        think_part, ans_part = text.split("</think>", 1)
        think_part = think_part.replace("<think>", "").strip()
        has_end_think = True
    else:
        think_part = text.replace("<think>", "").strip()
        ans_part = ""
        has_end_think = False
    think_toks = len(tok.encode(think_part, add_special_tokens=False)) if think_part else 0
    ans_toks = len(tok.encode(ans_part, add_special_tokens=False)) if ans_part else 0
    return {
        "has_end_think": has_end_think,
        "think_tokens": think_toks,
        "answer_tokens": ans_toks,
    }


def register_ouro_custom_vllm(mode: str, cd_ref_loop: int, cd_omega: float, damp_eta: float, damp_start: int):
    """Register custom OuroForCausalLM in vLLM 0.11.2 supporting LoopCD and Damped extrapolation."""
    from vllm import ModelRegistry
    from vllm.model_executor.models import ouro as vouro
    from vllm.model_executor.models.utils import maybe_prefix

    arch_name = f"OuroCustom_{mode}"

    class OuroExtModel(vouro.OuroModel):
        def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)

            ref_hidden = None
            last_hidden = None
            prev_delta = None
            eta = torch.full(
                (hidden_states.shape[0], 1),
                damp_eta,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            for current_ut in range(self.total_ut_steps):
                prev_h = hidden_states
                residual = None
                for layer in self.layers[self.start_layer : self.end_layer]:
                    hidden_states, residual = layer(positions, hidden_states, current_ut, residual)
                hidden_states, _ = self.norm(hidden_states, residual)

                if mode == "damped" and current_ut >= damp_start:
                    delta = torch.norm((hidden_states - prev_h).float(), dim=-1)
                    if prev_delta is not None:
                        grow = (delta > prev_delta).unsqueeze(-1)
                        eta = torch.where(grow, torch.clamp(eta * damp_eta, min=0.25), eta)
                    prev_delta = delta
                    hidden_states = (1.0 - eta) * prev_h + eta * hidden_states

                if current_ut == (cd_ref_loop - 1):
                    ref_hidden = hidden_states
                last_hidden = hidden_states

            if mode == "loopcd":
                assert ref_hidden is not None and last_hidden is not None
                return torch.cat([last_hidden, ref_hidden], dim=-1)
            return last_hidden

    class OuroExtForCausalLM(vouro.OuroForCausalLM):
        def __init__(self, *, vllm_config, prefix: str = "") -> None:
            torch.nn.Module.__init__(self)
            config = vllm_config.model_config.hf_config
            self.config = config
            self.quant_config = vllm_config.quant_config
            self.model = OuroExtModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = vouro.ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
            self.logits_processor = vouro.LogitsProcessor(config.vocab_size)
            self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

        def compute_logits(self, hidden_states: torch.Tensor):
            if mode != "loopcd":
                return super().compute_logits(hidden_states)
            hdim = self.config.hidden_size
            z_s = self.logits_processor(self.lm_head, hidden_states[..., :hdim].contiguous())
            z_r = self.logits_processor(self.lm_head, hidden_states[..., hdim:].contiguous())
            if z_s is None:
                return None
            lp_s = torch.log_softmax(z_s.float(), dim=-1)
            lp_r = torch.log_softmax(z_r.float(), dim=-1)
            return lp_s + cd_omega * (lp_s - lp_r)

    ModelRegistry.register_model(arch_name, OuroExtForCausalLM)
    return arch_name


def worker_fn(rank: int, world_size: int, items: list[dict], args, out_shard_dir: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    is_ouro = "ouro" in args.model_path.lower()
    from vllm import LLM, SamplingParams

    hf_overrides = {}
    extra_llm_kwargs = {}
    if is_ouro:
        hf_overrides["total_ut_steps"] = args.ut_steps
        if args.mode in ("loopcd", "damped"):
            arch = register_ouro_custom_vllm(
                args.mode, args.cd_ref_loop, args.cd_omega, args.damp_eta, args.damp_start
            )
            hf_overrides["architectures"] = [arch]
            extra_llm_kwargs["enforce_eager"] = True

    llm_kwargs = dict(
        model=args.model_path,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        enable_prefix_caching=False,
    )
    if hf_overrides:
        llm_kwargs["hf_overrides"] = hf_overrides
    llm_kwargs.update(extra_llm_kwargs)

    llm = LLM(**llm_kwargs)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)

    shard = items[rank::world_size]
    prompts = []
    for it in shard:
        msg_content = (
            "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
            + it["problem"]
        )
        if args.concise_prompt:
            msg_content = (
                "Solve the following math problem concisely with minimal intermediate steps, and put your final answer within \\boxed{}.\n\n"
                + it["problem"]
            )
        msgs = [{"role": "user", "content": msg_content}]
        try:
            p = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=not args.no_think
            )
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    expanded_prompts = []
    expanded_meta = []
    for it, p in zip(shard, prompts):
        for s_idx in range(args.n_samples):
            expanded_prompts.append(p)
            expanded_meta.append((it, s_idx))

    first_max = args.think_budget if args.think_budget > 0 else args.max_new_tokens
    sp1 = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p if args.temperature > 0 else 1.0,
        max_tokens=first_max,
        skip_special_tokens=False,
    )
    outs1 = llm.generate(expanded_prompts, sp1, use_tqdm=(rank == 0))

    final_texts = []
    final_tok_counts = []
    need_cont_indices = []
    need_cont_prompts = []
    need_cont_suffixes = []

    close_suffix = "\n</think>\nTherefore, the final answer is \\boxed{"
    for idx, o in enumerate(outs1):
        txt1 = clean_decoded_text(o.outputs[0].text)
        n1 = len(o.outputs[0].token_ids)
        final_texts.append(txt1)
        final_tok_counts.append(n1)
        if args.think_budget > 0 and o.outputs[0].finish_reason == "length":
            suffix = "" if "</think>" in txt1 else close_suffix
            need_cont_indices.append(idx)
            need_cont_prompts.append(expanded_prompts[idx] + txt1 + suffix)
            need_cont_suffixes.append(suffix)

    if need_cont_prompts:
        sp2 = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p if args.temperature > 0 else 1.0,
            max_tokens=128,
            skip_special_tokens=False,
        )
        outs2 = llm.generate(need_cont_prompts, sp2, use_tqdm=False)
        for idx, suffix, o2 in zip(need_cont_indices, need_cont_suffixes, outs2):
            txt2 = clean_decoded_text(o2.outputs[0].text)
            n2 = len(o2.outputs[0].token_ids)
            final_texts[idx] = final_texts[idx] + suffix + txt2
            final_tok_counts[idx] += n2 + (len(tok.encode(suffix, add_special_tokens=False)) if suffix else 0)

    records = []
    for (it, s_idx), txt, n_toks in zip(expanded_meta, final_texts, final_tok_counts):
        st = split_think_stats(txt, tok)
        records.append(
            {
                "id": it["id"],
                "sample_idx": s_idx,
                "suite": it["suite"],
                "difficulty": it.get("difficulty", ""),
                "answer": it["answer"],
                "text": txt,
                "total_tokens": n_toks,
                **st,
            }
        )

    out_p = os.path.join(out_shard_dir, f"rank_{rank}.jsonl")
    with open(out_p, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--mode", default="standard", choices=["standard", "loopcd", "damped"])
    parser.add_argument("--ut_steps", type=int, default=4)
    parser.add_argument("--cd_ref_loop", type=int, default=1)
    parser.add_argument("--cd_omega", type=float, default=0.5)
    parser.add_argument("--damp_eta", type=float, default=0.5)
    parser.add_argument("--damp_start", type=int, default=4)
    parser.add_argument("--think_budget", type=int, default=0)
    parser.add_argument("--concise_prompt", action="store_true")
    parser.add_argument("--no_think", action="store_true")
    parser.add_argument("--n_samples", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_mem_util", type=float, default=0.80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--world_size", type=int, default=8)
    args = parser.parse_args()

    with open(args.eval_jsonl, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]

    shard_dir = args.out_json + ".shards"
    os.makedirs(shard_dir, exist_ok=True)
    t_start = time.time()
    mp.spawn(worker_fn, args=(args.world_size, items, args, shard_dir), nprocs=args.world_size, join=True)

    all_recs = []
    for r in range(args.world_size):
        with open(os.path.join(shard_dir, f"rank_{r}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    all_recs.append(json.loads(line))

    err_cnt = 0
    for rec in all_recs:
        ok, status = check_math_main(rec["text"], rec["answer"])
        rec["correct"] = ok
        rec["verify_status"] = status
        if status.startswith("err:"):
            err_cnt += 1

    def agg(sub):
        n = len(sub)
        if n == 0:
            return {}
        return {
            "n": n,
            "acc": round(100.0 * sum(x["correct"] for x in sub) / n, 2),
            "avg_total_toks": round(sum(x["total_tokens"] for x in sub) / n, 1),
            "avg_think_toks": round(sum(x["think_tokens"] for x in sub) / n, 1),
            "end_think_rate": round(100.0 * sum(x["has_end_think"] for x in sub) / n, 1),
        }

    summary = {
        "config": vars(args),
        "elapsed_s": round(time.time() - t_start, 1),
        "math_verify_errors": err_cnt,
        "overall": agg(all_recs),
        "by_suite": {
            s: agg([r for r in all_recs if r["suite"] == s])
            for s in sorted({r["suite"] for r in all_recs})
        },
        "by_difficulty": {
            d: agg([r for r in all_recs if r["difficulty"] == d])
            for d in sorted({r["difficulty"] for r in all_recs})
        },
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": all_recs}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
