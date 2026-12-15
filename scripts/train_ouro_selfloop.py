import argparse
import json
import math
import multiprocessing as mp
import os
import random
import re
import shutil
import socket
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer

_BOXED_RE = re.compile(r"\\boxed\{")
_STRIP_SPECIAL_RE = re.compile(r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_of_text\|>")


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def compute_think_stats(resp_ids: list[int], text: str, end_think_id: int | None) -> dict[str, Any]:
    if end_think_id is not None and end_think_id in resp_ids:
        idx = resp_ids.index(end_think_id)
        return {
            "has_end_think": True,
            "think_tokens": idx,
            "answer_tokens": len(resp_ids) - idx - 1,
            "total_tokens": len(resp_ids),
        }
    has_end = "</think>" in text
    return {
        "has_end_think": has_end,
        "think_tokens": len(resp_ids),
        "answer_tokens": 0,
        "total_tokens": len(resp_ids),
    }


def build_prompt(tok, problem: str, no_think: bool = False) -> str:
    msg_content = (
        "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
        + problem
    )
    msgs = [{"role": "user", "content": msg_content}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=not no_think
        )
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def rollout_worker(
    worker_idx: int,
    gpu_id: int,
    sync_dir: str,
    is_ouro: bool,
    ut_steps: int,
    max_model_len: int,
    gpu_mem_util: float,
    cmd_q: mp.Queue,
    res_q: mp.Queue,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from vllm import LLM, SamplingParams

    hf_overrides = {"total_ut_steps": ut_steps} if is_ouro else {}
    llm_kwargs = dict(
        model=sync_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        enable_prefix_caching=False,
    )
    if hf_overrides:
        llm_kwargs["hf_overrides"] = hf_overrides
    llm = LLM(**llm_kwargs)
    res_q.put((worker_idx, "ready"))

    while True:
        msg = cmd_q.get()
        cmd = msg[0]
        if cmd == "stop":
            break
        elif cmd == "reload":
            llm.collective_rpc("reload_weights")
            res_q.put((worker_idx, "reloaded"))
        elif cmd == "generate":
            _, prompt_token_ids_list, sp_dict = msg
            sp_list = [
                SamplingParams(
                    **{
                        **sp_dict,
                        "max_tokens": max(1, min(sp_dict["max_tokens"], max_model_len - len(p))),
                    }
                )
                for p in prompt_token_ids_list
            ]
            outs = llm.generate(
                prompts=[{"prompt_token_ids": p} for p in prompt_token_ids_list],
                sampling_params=sp_list,
                use_tqdm=False,
            )
            results = []
            for o in outs:
                out0 = o.outputs[0]
                results.append(
                    (
                        clean_decoded_text(out0.text),
                        list(out0.token_ids),
                        out0.finish_reason,
                    )
                )
            res_q.put((worker_idx, results))


def forward_hidden_states(
    unwrapped_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    is_ouro: bool,
    ut_student: int,
    ut_teacher: int,
    teacher_damp_eta: float,
    need_teacher: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not is_ouro:
        out = unwrapped_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return out.last_hidden_state, None

    base = unwrapped_model.model
    base.total_ut_steps = ut_student

    captured: dict[str, Any] = {}
    hook_handle = None
    if need_teacher and ut_teacher > ut_student:

        def _pre_hook(mod, args, kwargs):
            if not captured:
                captured["attention_mask"] = kwargs.get("attention_mask")
                captured["position_ids"] = kwargs.get("position_ids")
                captured["cache_position"] = kwargs.get("cache_position")
                captured["position_embeddings"] = kwargs.get("position_embeddings")

        hook_handle = base.layers[0].register_forward_pre_hook(_pre_hook, with_kwargs=True)

    try:
        out = base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    # OuroModel.forward returns (BaseModelOutputWithPast, hidden_states_list, gate_list)
    h_student = out[0].last_hidden_state

    h_teacher = None
    if need_teacher and ut_teacher > ut_student:
        h_t = h_student.detach()
        prev_delta = None
        eta = torch.full(
            (h_t.shape[0], h_t.shape[1], 1),
            teacher_damp_eta,
            device=h_t.device,
            dtype=h_t.dtype,
        )
        with torch.no_grad():
            for current_ut in range(ut_student, ut_teacher):
                step_in = h_t
                for layer in base.layers[: base.config.num_hidden_layers]:
                    h_t = layer(
                        h_t,
                        attention_mask=captured["attention_mask"],
                        position_ids=captured["position_ids"],
                        past_key_value=None,
                        use_cache=False,
                        cache_position=captured["cache_position"],
                        position_embeddings=captured["position_embeddings"],
                        current_ut=current_ut,
                    )
                h_t = base.norm(h_t)
                if teacher_damp_eta > 0.0:
                    delta = torch.norm((h_t - step_in).float(), dim=-1)
                    if prev_delta is not None:
                        grow = (delta > prev_delta).unsqueeze(-1)
                        eta = torch.where(
                            grow,
                            torch.clamp(eta * teacher_damp_eta, min=0.25),
                            eta,
                        )
                    prev_delta = delta
                    h_t = (1.0 - eta) * step_in + eta * h_t
        h_teacher = h_t

    return h_student, h_teacher


def chunked_token_stats(
    lm_head,
    h_student: torch.Tensor,
    target_ids: torch.Tensor,
    resp_start: int,
    h_teacher: torch.Tensor | None = None,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute per-response-token logprobs (and optional teacher->student forward KL) in chunks."""
    # Predict position t using hidden state at t-1, for targets starting at resp_start.
    h_s_resp = h_student[:, resp_start - 1 : -1, :]
    t_resp = target_ids[:, resp_start:]
    L = t_resp.shape[1]
    h_t_resp = h_teacher[:, resp_start - 1 : -1, :] if h_teacher is not None else None

    logp_chunks = []
    kl_chunks = []
    for s in range(0, L, chunk_size):
        e = min(s + chunk_size, L)
        logits_s = lm_head(h_s_resp[:, s:e, :]).float()
        log_probs_s = F.log_softmax(logits_s, dim=-1)
        tok_logp = log_probs_s.gather(-1, t_resp[:, s:e].unsqueeze(-1)).squeeze(-1)
        logp_chunks.append(tok_logp)
        if h_t_resp is not None:
            with torch.no_grad():
                logits_t = lm_head(h_t_resp[:, s:e, :]).float()
                log_probs_t = F.log_softmax(logits_t, dim=-1)
                probs_t = log_probs_t.exp()
            # Forward KL: KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s)
            kl_tok = torch.clamp((probs_t * (log_probs_t - log_probs_s)).sum(dim=-1), 0.0, 10.0)
            kl_chunks.append(kl_tok)

    logp = torch.cat(logp_chunks, dim=1)
    kl = torch.cat(kl_chunks, dim=1) if kl_chunks else None
    return logp, kl


def train_worker(
    rank: int,
    world_size: int,
    gpu_id: int,
    master_port: int,
    args_dict: dict[str, Any],
    sync_dir: str,
    cmd_q: mp.Queue,
    res_q: mp.Queue,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )

    is_ouro = args_dict["is_ouro"]
    ut_student = args_dict["ut_steps_student"]
    ut_teacher = args_dict["ut_steps_teacher"]
    teacher_damp_eta = args_dict["teacher_damp_eta"]
    beta_kl = args_dict["beta_kl"]
    distill_weight = args_dict["distill_weight"]
    eps_low = args_dict["eps_low"]
    eps_high = args_dict["eps_high"]

    model = AutoModelForCausalLM.from_pretrained(
        args_dict["model_path"],
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(device)

    if is_ouro:
        import inspect
        ouro_cls = type(model.model)
        if "input_ids" not in inspect.signature(ouro_cls.forward).parameters and getattr(
            ouro_cls.forward, "__closure__", None
        ):
            ouro_cls.forward = ouro_cls.forward.__closure__[0].cell_contents
        model.model.total_ut_steps = ut_student
        for name, param in model.named_parameters():
            if "early_exit_gate" in name:
                param.requires_grad_(False)

    model.gradient_checkpointing_enable()
    model.train()
    ddp_model = DDP(model, device_ids=[0], find_unused_parameters=False)

    ref_model = None
    if beta_kl > 0.0:
        ref_model = AutoModelForCausalLM.from_pretrained(
            args_dict["model_path"],
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(device)
        if is_ouro:
            import inspect
            ref_cls = type(ref_model.model)
            if "input_ids" not in inspect.signature(ref_cls.forward).parameters and getattr(
                ref_cls.forward, "__closure__", None
            ):
                ref_cls.forward = ref_cls.forward.__closure__[0].cell_contents
            ref_model.model.total_ut_steps = ut_student
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [p for p in ddp_model.parameters() if p.requires_grad],
        lr=args_dict["lr"],
        betas=(0.9, 0.99),
        weight_decay=0.01,
    )

    if rank == 0:
        os.makedirs(sync_dir, exist_ok=True)
        for fn in os.listdir(sync_dir):
            if fn.endswith(".safetensors") or fn.endswith(".bin") or fn.endswith(".index.json"):
                os.remove(os.path.join(sync_dir, fn))
        tmp_init = sync_dir + "_init_tmp"
        shutil.rmtree(tmp_init, ignore_errors=True)
        ddp_model.module.save_pretrained(tmp_init, safe_serialization=True, max_shard_size="20GB")
        os.replace(
            os.path.join(tmp_init, "model.safetensors"),
            os.path.join(sync_dir, "model.safetensors"),
        )
        shutil.rmtree(tmp_init, ignore_errors=True)
    dist.barrier()
    res_q.put((rank, "ready"))

    while True:
        msg = cmd_q.get()
        cmd = msg[0]
        if cmd == "stop":
            break
        elif cmd == "save_ckpt":
            _, ckpt_dir = msg
            if rank == 0:
                os.makedirs(ckpt_dir, exist_ok=True)
                ddp_model.module.save_pretrained(ckpt_dir, safe_serialization=True, max_shard_size="20GB")
            dist.barrier()
            res_q.put((rank, "saved"))
        elif cmd == "train_step":
            _, minibatches = msg
            # Precompute old_logprobs & ref_logprobs once per rollout batch before optimizer updates
            ddp_model.eval()
            prepared_mbs = []
            with torch.no_grad():
                for mb in minibatches:
                    shard = mb[rank::world_size]
                    prep_shard = []
                    for item in shard:
                        full_ids = torch.tensor(item["full_ids"], dtype=torch.long, device=device).unsqueeze(0)
                        attn = torch.ones_like(full_ids)
                        resp_start = item["resp_start"]
                        h_old, _ = forward_hidden_states(
                            ddp_model.module,
                            full_ids,
                            attn,
                            is_ouro,
                            ut_student,
                            ut_student,
                            0.0,
                            need_teacher=False,
                        )
                        old_logp, _ = chunked_token_stats(
                            ddp_model.module.lm_head, h_old, full_ids, resp_start, None
                        )
                        ref_logp = None
                        if ref_model is not None:
                            h_ref, _ = forward_hidden_states(
                                ref_model,
                                full_ids,
                                attn,
                                is_ouro,
                                ut_student,
                                ut_student,
                                0.0,
                                need_teacher=False,
                            )
                            ref_logp, _ = chunked_token_stats(
                                ref_model.lm_head, h_ref, full_ids, resp_start, None
                            )
                        prep_shard.append(
                            {
                                "full_ids": full_ids,
                                "resp_start": resp_start,
                                "adv": item["adv"],
                                "do_distill": item["do_distill"],
                                "old_logp": old_logp.detach(),
                                "ref_logp": ref_logp.detach() if ref_logp is not None else None,
                            }
                        )
                    prepared_mbs.append(prep_shard)

            ddp_model.train()
            step_stats = {"pg_loss": 0.0, "kl_loss": 0.0, "distill_loss": 0.0, "clip_frac": 0.0, "grad_norm": 0.0}
            n_mbs = len(prepared_mbs)

            for prep_shard in prepared_mbs:
                optimizer.zero_grad(set_to_none=True)
                n_items = max(1, len(prep_shard))
                local_tok_total = sum(x["old_logp"].shape[1] for x in prep_shard)
                tok_tensor = torch.tensor([float(local_tok_total)], device=device)
                dist.all_reduce(tok_tensor, op=dist.ReduceOp.SUM)
                global_tok_mean = max(1.0, tok_tensor.item() / world_size)

                mb_pg = 0.0
                mb_kl = 0.0
                mb_dist = 0.0
                mb_clip = 0.0

                for idx_it, x in enumerate(prep_shard):
                    sync_ctx = ddp_model.no_sync() if idx_it < n_items - 1 else torch.enable_grad()
                    with sync_ctx:
                        attn = torch.ones_like(x["full_ids"])
                        need_t = (distill_weight > 0.0) and x["do_distill"] and is_ouro and (ut_teacher > ut_student)
                        # Use unwrapped module inside forward_hidden_states only if we still trigger DDP grads?
                        # IMPORTANT: Calling ddp_model.module bypasses DDP forward hooks; trigger DDP bucket sync on last item
                        # by using a trivial DDP wrapper OR registering grads via ddp_model when not using custom UT teacher.
                        h_s, h_t = forward_hidden_states(
                            ddp_model.module,
                            x["full_ids"],
                            attn,
                            is_ouro,
                            ut_student,
                            ut_teacher,
                            teacher_damp_eta,
                            need_teacher=need_t,
                        )
                        new_logp, distill_kl = chunked_token_stats(
                            ddp_model.module.lm_head, h_s, x["full_ids"], x["resp_start"], h_t
                        )

                        ratio = torch.exp(new_logp - x["old_logp"])
                        adv = x["adv"]
                        surr1 = ratio * adv
                        surr2 = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high) * adv
                        pg_tok = -torch.min(surr1, surr2)
                        clipped = ((ratio < 1.0 - eps_low) & (adv < 0)) | ((ratio > 1.0 + eps_high) & (adv > 0))

                        loss_tok = pg_tok
                        if x["ref_logp"] is not None and beta_kl > 0.0:
                            log_r = torch.clamp(x["ref_logp"] - new_logp, -10.0, 10.0)
                            kl_ref = torch.clamp(torch.exp(log_r) - log_r - 1.0, 0.0, 10.0)
                            loss_tok = loss_tok + beta_kl * kl_ref
                            mb_kl += kl_ref.sum().item()

                        if distill_kl is not None and distill_weight > 0.0:
                            loss_tok = loss_tok + distill_weight * distill_kl
                            mb_dist += distill_kl.sum().item()

                        loss = loss_tok.sum() / global_tok_mean
                        loss.backward()

                        mb_pg += pg_tok.sum().item()
                        mb_clip += clipped.float().sum().item()

                # Manually all-reduce grads cleanly when bypassing ddp_model.__call__
                for p in ddp_model.module.parameters():
                    if p.requires_grad:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(world_size)

                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in ddp_model.module.parameters() if p.requires_grad],
                    max_norm=1.0,
                ).item()
                optimizer.step()

                denom = max(1, local_tok_total)
                st_t = torch.tensor(
                    [mb_pg, mb_kl, mb_dist, mb_clip, float(local_tok_total), grad_norm],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(st_t, op=dist.ReduceOp.SUM)
                g_denom = max(1.0, st_t[4].item())
                step_stats["pg_loss"] += (st_t[0].item() / g_denom) / n_mbs
                step_stats["kl_loss"] += (st_t[1].item() / g_denom) / n_mbs
                step_stats["distill_loss"] += (st_t[2].item() / g_denom) / n_mbs
                step_stats["clip_frac"] += (st_t[3].item() / g_denom) / n_mbs
                step_stats["grad_norm"] += (st_t[5].item() / world_size) / n_mbs

            if rank == 0:
                tmp_sync = sync_dir + "_step_tmp"
                shutil.rmtree(tmp_sync, ignore_errors=True)
                ddp_model.module.save_pretrained(tmp_sync, safe_serialization=True, max_shard_size="20GB")
                os.replace(
                    os.path.join(tmp_sync, "model.safetensors"),
                    os.path.join(sync_dir, "model.safetensors"),
                )
                shutil.rmtree(tmp_sync, ignore_errors=True)
            dist.barrier()
            res_q.put((rank, step_stats))

    dist.destroy_process_group()


def main():
    mp.set_start_method("spawn", force=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--train_jsonl", required=True)
    parser.add_argument("--eval_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--algo", required=True, choices=["grpo", "short_grpo", "elpo", "elpo_short"])
    parser.add_argument("--train_gpus", default="0,1,2,3")
    parser.add_argument("--rollout_gpus", default="4,5,6,7")
    parser.add_argument("--ut_steps_student", type=int, default=4)
    parser.add_argument("--ut_steps_teacher", type=int, default=6)
    parser.add_argument("--teacher_damp_eta", type=float, default=0.5)
    parser.add_argument("--distill_weight", type=float, default=0.05)
    parser.add_argument("--distill_scope", default="correct", choices=["correct", "all"])
    parser.add_argument("--len_alpha", type=float, default=0.22)
    parser.add_argument("--len_beta", type=float, default=0.15)
    parser.add_argument("--target_think_tokens", type=int, default=700)
    parser.add_argument("--min_correct_reward", type=float, default=0.55)
    parser.add_argument("--max_correct_reward", type=float, default=1.35)
    parser.add_argument("--len_ramp_tokens", type=int, default=0)
    parser.add_argument("--unclosed_correct_reward", type=float, default=0.5)
    parser.add_argument("--adv_norm", default="none", choices=["none", "std"])
    parser.add_argument("--beta_kl", type=float, default=0.005)
    parser.add_argument("--eps_low", type=float, default=0.2)
    parser.add_argument("--eps_high", type=float, default=0.28)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--total_steps", type=int, default=60)
    parser.add_argument("--prompts_per_step", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--num_minibatches", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=2560)
    parser.add_argument("--max_model_len", type=int, default=4608)
    parser.add_argument("--gpu_mem_util", type=float, default=0.78)
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--save_every", type=int, default=30)
    parser.add_argument("--skip_init_eval", action="store_true")
    parser.add_argument("--skip_final_eval", action="store_true")
    parser.add_argument("--eval_max_tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    is_ouro = "ouro" in args.model_path.lower()
    if args.algo in ("grpo", "short_grpo"):
        args.distill_weight = 0.0

    train_gpus = [int(x) for x in args.train_gpus.split(",") if x.strip()]
    rollout_gpus = [int(x) for x in args.rollout_gpus.split(",") if x.strip()]

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    end_think_ids = tok.encode("</think>", add_special_tokens=False)
    end_think_id = end_think_ids[0] if len(end_think_ids) == 1 else None

    with open(args.train_jsonl, encoding="utf-8") as f:
        train_items = [json.loads(l) for l in f if l.strip()]
    with open(args.eval_jsonl, encoding="utf-8") as f:
        eval_items = [json.loads(l) for l in f if l.strip()]

    for it in train_items:
        p_txt = build_prompt(tok, it["problem"])
        it["prompt_ids"] = tok.encode(p_txt, add_special_tokens=False)
    for it in eval_items:
        p_txt = build_prompt(tok, it["problem"])
        it["prompt_ids"] = tok.encode(p_txt, add_special_tokens=False)

    run_tag = f"{os.path.basename(args.output_dir)}_{int(time.time())}"
    sync_dir = f"/dev/shm/loop_rl_sync_{run_tag}"
    shutil.copytree(args.model_path, sync_dir, dirs_exist_ok=True)

    master_port = find_free_port()
    t_cmd_qs = [mp.Queue() for _ in train_gpus]
    t_res_q = mp.Queue()
    t_procs = []
    args_dict = {**vars(args), "is_ouro": is_ouro}
    for r, gid in enumerate(train_gpus):
        p = mp.Process(
            target=train_worker,
            args=(r, len(train_gpus), gid, master_port, args_dict, sync_dir, t_cmd_qs[r], t_res_q),
        )
        p.start()
        t_procs.append(p)
    for _ in train_gpus:
        t_res_q.get()

    r_cmd_qs = [mp.Queue() for _ in rollout_gpus]
    r_res_q = mp.Queue()
    r_procs = []
    for i, gid in enumerate(rollout_gpus):
        p = mp.Process(
            target=rollout_worker,
            args=(
                i,
                gid,
                sync_dir,
                is_ouro,
                args.ut_steps_student,
                args.max_model_len,
                args.gpu_mem_util,
                r_cmd_qs[i],
                r_res_q,
            ),
        )
        p.start()
        r_procs.append(p)
    for _ in rollout_gpus:
        r_res_q.get()

    def run_vllm_generate(prompt_ids_batch: list[list[int]], sp_dict: dict[str, Any]):
        n_w = len(rollout_gpus)
        chunks = [prompt_ids_batch[i::n_w] for i in range(n_w)]
        for i in range(n_w):
            r_cmd_qs[i].put(("generate", chunks[i], sp_dict))
        worker_outs = [None] * n_w
        for _ in range(n_w):
            w_idx, res = r_res_q.get()
            worker_outs[w_idx] = res
        merged = [None] * len(prompt_ids_batch)
        for i in range(n_w):
            for local_j, val in enumerate(worker_outs[i]):
                merged[local_j * n_w + i] = val
        return merged

    def run_eval(step_idx: int):
        sp_eval = {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": args.eval_max_tokens,
            "skip_special_tokens": False,
        }
        outs = run_vllm_generate([x["prompt_ids"] for x in eval_items], sp_eval)
        recs = []
        for it, (txt, r_ids, _) in zip(eval_items, outs):
            ok, st_verify = check_math_main(txt, it["answer"])
            ts = compute_think_stats(r_ids, txt, end_think_id)
            recs.append(
                {
                    "id": it["id"],
                    "suite": it["suite"],
                    "difficulty": it["difficulty"],
                    "correct": ok,
                    "verify_status": st_verify,
                    **ts,
                }
            )
        n = len(recs)
        summary = {
            "step": step_idx,
            "acc": round(100.0 * sum(r["correct"] for r in recs) / n, 2),
            "avg_total_toks": round(sum(r["total_tokens"] for r in recs) / n, 1),
            "avg_think_toks": round(sum(r["think_tokens"] for r in recs) / n, 1),
            "end_think_rate": round(100.0 * sum(r["has_end_think"] for r in recs) / n, 1),
            "by_difficulty": {
                d: round(
                    100.0
                    * sum(r["correct"] for r in recs if r["difficulty"] == d)
                    / max(1, sum(1 for r in recs if r["difficulty"] == d)),
                    2,
                )
                for d in sorted({r["difficulty"] for r in recs})
            },
        }
        with open(os.path.join(args.output_dir, f"eval_step_{step_idx:03d}.json"), "w") as f:
            json.dump({"summary": summary, "records": recs}, f, ensure_ascii=False, indent=2)
        print(f"[EVAL step={step_idx}] {json.dumps(summary)}", flush=True)
        return summary

    rng = random.Random(args.seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    cursor = 0
    metrics_log = []

    try:
        if not args.skip_init_eval:
            run_eval(0)
        for step in range(1, args.total_steps + 1):
            t0 = time.time()
            batch_items = []
            for _ in range(args.prompts_per_step):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_items.append(train_items[order[cursor]])
                cursor += 1

            expanded_prompt_ids = []
            expanded_meta = []
            for g_idx, it in enumerate(batch_items):
                for _ in range(args.group_size):
                    expanded_prompt_ids.append(it["prompt_ids"])
                    expanded_meta.append((g_idx, it))

            sp_train = {
                "temperature": 1.0,
                "top_p": 0.95,
                "max_tokens": args.max_new_tokens,
                "skip_special_tokens": False,
            }
            rollouts = run_vllm_generate(expanded_prompt_ids, sp_train)
            t_gen = time.time() - t0

            # Group scoring in controller main thread (safe for math_verify signal.alarm)
            groups: list[list[dict[str, Any]]] = [[] for _ in range(args.prompts_per_step)]
            for (g_idx, it), p_ids, (txt, r_ids, _) in zip(expanded_meta, expanded_prompt_ids, rollouts):
                ok, _ = check_math_main(txt, it["answer"])
                ts = compute_think_stats(r_ids, txt, end_think_id)
                # Ensure max_model_len safety
                full_ids = p_ids + r_ids
                if len(full_ids) > args.max_model_len:
                    full_ids = full_ids[: args.max_model_len]
                groups[g_idx].append(
                    {
                        "full_ids": full_ids,
                        "resp_start": len(p_ids),
                        "correct": 1.0 if ok else 0.0,
                        **ts,
                    }
                )

            all_rollouts = []
            is_short = args.algo in ("short_grpo", "elpo_short")
            for grp in groups:
                corr_lens = [x["think_tokens"] for x in grp if x["correct"] > 0.5 and x["has_end_think"]]
                mu_l = sum(corr_lens) / len(corr_lens) if corr_lens else 0.0
                var_l = (
                    sum((l - mu_l) ** 2 for l in corr_lens) / len(corr_lens) if len(corr_lens) >= 2 else 0.0
                )
                std_l = math.sqrt(var_l)
                for x in grp:
                    if not is_short:
                        r_val = x["correct"]
                    else:
                        if x["correct"] < 0.5:
                            r_val = 0.0
                        elif not x["has_end_think"]:
                            r_val = args.unclosed_correct_reward
                        else:
                            rel = (
                                max(-1.5, min(1.5, (x["think_tokens"] - mu_l) / (std_l + 50.0)))
                                if len(corr_lens) >= 2
                                else 0.0
                            )
                            ramp = float(args.len_ramp_tokens if args.len_ramp_tokens > 0 else args.target_think_tokens)
                            abs_pen = min(
                                1.0,
                                max(0.0, x["think_tokens"] - args.target_think_tokens)
                                / max(1.0, ramp),
                            )
                            r_val = max(
                                args.min_correct_reward,
                                min(args.max_correct_reward, 1.0 - args.len_alpha * rel - args.len_beta * abs_pen),
                            )
                    x["reward"] = r_val

                mean_r = sum(x["reward"] for x in grp) / len(grp)
                std_r = math.sqrt(sum((x["reward"] - mean_r) ** 2 for x in grp) / len(grp))
                for x in grp:
                    if len(x["full_ids"]) <= x["resp_start"]:
                        continue
                    adv = x["reward"] - mean_r
                    if args.adv_norm == "std":
                        adv = adv / (std_r + 1e-4)
                    do_distill = (x["correct"] > 0.5) if args.distill_scope == "correct" else True
                    all_rollouts.append(
                        {
                            "full_ids": x["full_ids"],
                            "resp_start": x["resp_start"],
                            "adv": float(adv),
                            "do_distill": bool(do_distill),
                            "correct": x["correct"],
                            "reward": x["reward"],
                            "think_tokens": x["think_tokens"],
                            "total_tokens": x["total_tokens"],
                            "has_end_think": x["has_end_think"],
                        }
                    )

            rng.shuffle(all_rollouts)
            mb_size = max(len(train_gpus), math.ceil(len(all_rollouts) / args.num_minibatches))
            minibatches = [
                all_rollouts[i : i + mb_size] for i in range(0, len(all_rollouts), mb_size)
            ]

            t_tr0 = time.time()
            for q in t_cmd_qs:
                q.put(("train_step", minibatches))
            train_stats = None
            for _ in train_gpus:
                r, st = t_res_q.get()
                if r == 0:
                    train_stats = st
            t_train = time.time() - t_tr0

            t_rel0 = time.time()
            for q in r_cmd_qs:
                q.put(("reload",))
            for _ in rollout_gpus:
                r_res_q.get()
            t_rel = time.time() - t_rel0

            n_r = max(1, len(all_rollouts))
            step_log = {
                "step": step,
                "acc": round(100.0 * sum(x["correct"] for x in all_rollouts) / n_r, 2),
                "mean_reward": round(sum(x["reward"] for x in all_rollouts) / n_r, 4),
                "avg_think_toks": round(sum(x["think_tokens"] for x in all_rollouts) / n_r, 1),
                "avg_total_toks": round(sum(x["total_tokens"] for x in all_rollouts) / n_r, 1),
                "end_think_rate": round(100.0 * sum(x["has_end_think"] for x in all_rollouts) / n_r, 1),
                "pg_loss": round(train_stats["pg_loss"], 5),
                "kl_loss": round(train_stats["kl_loss"], 5),
                "distill_loss": round(train_stats["distill_loss"], 5),
                "clip_frac": round(train_stats["clip_frac"], 4),
                "grad_norm": round(train_stats["grad_norm"], 3),
                "t_gen": round(t_gen, 1),
                "t_train": round(t_train, 1),
                "t_reload": round(t_rel, 2),
            }
            metrics_log.append(step_log)
            with open(os.path.join(args.output_dir, "train_metrics.jsonl"), "a") as f:
                f.write(json.dumps(step_log) + "\n")
            print(f"[STEP {step:03d}/{args.total_steps}] {json.dumps(step_log)}", flush=True)

            if step % args.eval_every == 0 or (step == args.total_steps and not args.skip_final_eval):
                run_eval(step)
            if step % args.save_every == 0 or step == args.total_steps:
                ckpt_dir = os.path.join(args.output_dir, f"ckpt_step_{step:03d}")
                for q in t_cmd_qs:
                    q.put(("save_ckpt", ckpt_dir))
                for _ in train_gpus:
                    t_res_q.get()
                tok.save_pretrained(ckpt_dir)
    finally:
        for q in t_cmd_qs:
            try:
                q.put(("stop",))
            except Exception:
                pass
        for q in r_cmd_qs:
            try:
                q.put(("stop",))
            except Exception:
                pass
        for p in t_procs + r_procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
        shutil.rmtree(sync_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
