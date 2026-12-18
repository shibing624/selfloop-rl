import argparse
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pyarrow.parquet as pq
import torch.multiprocessing as mp
from transformers import AutoTokenizer

SENTINEL = "__CODE_OOD_OK__"
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_STRIP_SPECIAL_RE = re.compile(r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_of_text\|>")


def clean_decoded_text(txt: str) -> str:
    return _STRIP_SPECIAL_RE.sub("", txt or "")


def extract_python_code(solution_str: str) -> str:
    txt = solution_str or ""
    body = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
    matches = _CODE_BLOCK_RE.findall(body)
    if matches:
        return matches[-1].strip()
    return ""


def _set_limits():
    mem_bytes = 8192 * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))


def _run_python_test(script: str, timeout_s: float = 6.0) -> bool:
    full_script = f"{script}\nprint('{SENTINEL}')\n"
    try:
        compile(full_script, "<code_ood>", "exec")
    except SyntaxError:
        return False
    with tempfile.TemporaryDirectory(prefix="code_ood_") as tmpdir:
        sp = os.path.join(tmpdir, "run_test.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(full_script)
        sub_env = os.environ.copy()
        sub_env["OPENBLAS_NUM_THREADS"] = "1"
        sub_env["OMP_NUM_THREADS"] = "1"
        sub_env["MKL_NUM_THREADS"] = "1"
        try:
            proc = subprocess.run(
                [sys.executable, sp],
                cwd=tmpdir,
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_set_limits,
            )
            return proc.returncode == 0 and SENTINEL in proc.stdout
        except subprocess.TimeoutExpired:
            return False


def eval_humaneval_item(args: tuple[str, str, str, str]) -> bool:
    resp, prompt_prefix, test_code, entry_point = args
    code = extract_python_code(resp)
    if not code:
        return False
    for sc in [
        f"from typing import *\nimport math, collections, itertools, heapq, bisect, re\n\n{code}\n\n{test_code}\n\ncheck({entry_point})\n",
        f"{prompt_prefix}\n{code}\n\n{test_code}\n\ncheck({entry_point})\n",
    ]:
        if _run_python_test(sc, timeout_s=5.0):
            return True
    return False


def eval_mbppplus_item(args: tuple[str, list[str], str]) -> bool:
    resp, test_imports, test_code = args
    code = extract_python_code(resp)
    if not code:
        return False
    imp_lines = "\n".join(test_imports) if isinstance(test_imports, list) else ""
    body = f"from typing import *\nimport math, collections, itertools, heapq, bisect, re\n{imp_lines}\n{code}\n\n{test_code}\n"
    return _run_python_test(body, timeout_s=8.0)


def worker(rank: int, world_size: int, args_dict: dict[str, Any], items: list[dict[str, Any]], ret_q):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args_dict["model_path"], trust_remote_code=True, local_files_only=True)
    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = end_think_ids[0] if len(end_think_ids) == 1 else None
    is_ouro = "ouro" in args_dict["model_path"].lower()

    shard = [it for i, it in enumerate(items) if i % world_size == rank]
    prompts = []
    for it in shard:
        msgs = [{"role": "user", "content": it["prompt_text"]}]
        try:
            p = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=not args_dict["no_think"]
            )
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    llm_kwargs = dict(
        model=args_dict["model_path"],
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=args_dict["gpu_mem_util"],
        max_model_len=args_dict["max_model_len"],
        enable_prefix_caching=False,
    )
    if is_ouro:
        llm_kwargs["hf_overrides"] = {"total_ut_steps": args_dict["ut_steps"]}

    llm = LLM(**llm_kwargs)
    sp = SamplingParams(
        temperature=args_dict["temperature"],
        top_p=args_dict["top_p"],
        max_tokens=args_dict["max_new_tokens"],
        skip_special_tokens=False,
    )
    outs = llm.generate(prompts, sp, use_tqdm=(rank == 0))

    recs = []
    for it, o in zip(shard, outs):
        out0 = o.outputs[0]
        t_ids = list(out0.token_ids)
        txt = clean_decoded_text(tok.decode(t_ids, skip_special_tokens=False))
        has_end = "</think>" in txt
        if end_think_id is not None and end_think_id in t_ids:
            idx = t_ids.index(end_think_id)
            think_toks = idx
            ans_toks = max(0, len(t_ids) - idx - 1)
        elif has_end:
            parts = txt.split("</think>", 1)
            think_toks = len(tok.encode(parts[0], add_special_tokens=False))
            ans_toks = len(tok.encode(parts[1], add_special_tokens=False))
        else:
            think_toks = len(t_ids)
            ans_toks = 0
        recs.append(
            {
                "id": it["id"],
                "suite": it["suite"],
                "text": txt,
                "total_tokens": len(t_ids),
                "think_tokens": think_toks,
                "answer_tokens": ans_toks,
                "has_end_think": has_end,
                "eval_meta": it["eval_meta"],
            }
        )
    ret_q.put(recs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--ut_steps", type=int, default=4)
    parser.add_argument("--no_think", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--max_model_len", type=int, default=8192)
    parser.add_argument("--gpu_mem_util", type=float, default=0.80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--world_size", type=int, default=4)
    parser.add_argument("--data_dir", default="./data")
    args = parser.parse_args()

    t0 = time.time()
    he_rows = pq.read_table(os.path.join(args.data_dir, "humaneval_test.parquet")).to_pylist()
    mb_rows = pq.read_table(os.path.join(args.data_dir, "mbppplus_test.parquet")).to_pylist()

    items = []
    for r in he_rows:
        prompt_text = (
            "Complete the following Python function. Put the complete self-contained Python implementation "
            f"(including function signature `{r['entry_point']}` and required imports) inside a single ```python ... ``` block.\n\n"
            f"```python\n{r['prompt']}\n```"
        )
        items.append(
            {
                "id": str(r["task_id"]),
                "suite": "humaneval",
                "prompt_text": prompt_text,
                "eval_meta": {"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]},
            }
        )
    for r in mb_rows:
        tlist = list(r.get("test_list") or [])
        ex_assert = tlist[0] if tlist else ""
        prompt_text = (
            "Write a Python function to solve the following task. Make sure the function name matches the assertions below. "
            "Put your complete executable code inside a single ```python ... ``` block.\n\n"
            f"{r['prompt']}\nExample assertion:\n```python\n{ex_assert}\n```"
        )
        items.append(
            {
                "id": f"mbpp_{r['task_id']}",
                "suite": "mbppplus",
                "prompt_text": prompt_text,
                "eval_meta": {"test_imports": list(r.get("test_imports") or []), "test": r["test"]},
            }
        )

    mp.set_start_method("spawn", force=True)
    ret_q = mp.Queue()
    procs = [mp.Process(target=worker, args=(r, args.world_size, vars(args), items, ret_q)) for r in range(args.world_size)]
    for p in procs:
        p.start()
    all_recs = []
    for _ in procs:
        all_recs.extend(ret_q.get())
    for p in procs:
        p.join()

    he_args = []
    he_idx = []
    mb_args = []
    mb_idx = []
    for i, r in enumerate(all_recs):
        m = r.pop("eval_meta")
        if r["suite"] == "humaneval":
            he_args.append((r["text"], m["prompt"], m["test"], m["entry_point"]))
            he_idx.append(i)
        else:
            mb_args.append((r["text"], m["test_imports"], m["test"]))
            mb_idx.append(i)

    with ProcessPoolExecutor(max_workers=32) as ex:
        he_oks = list(ex.map(eval_humaneval_item, he_args))
        mb_oks = list(ex.map(eval_mbppplus_item, mb_args))

    for i, ok in zip(he_idx, he_oks):
        all_recs[i]["correct"] = bool(ok)
    for i, ok in zip(mb_idx, mb_oks):
        all_recs[i]["correct"] = bool(ok)

    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        return {
            "n": n,
            "acc": round(100.0 * sum(bool(x["correct"]) for x in sub) / max(1, n), 2),
            "avg_total_toks": round(sum(x["total_tokens"] for x in sub) / max(1, n), 1),
            "avg_think_toks": round(sum(x["think_tokens"] for x in sub) / max(1, n), 1),
            "end_think_rate": round(100.0 * sum(bool(x["has_end_think"]) for x in sub) / max(1, n), 1),
        }

    summary = {
        "config": vars(args),
        "elapsed_s": round(time.time() - t0, 1),
        "overall": agg(all_recs),
        "by_suite": {s: agg([r for r in all_recs if r["suite"] == s]) for s in ("humaneval", "mbppplus")},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": all_recs}, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
