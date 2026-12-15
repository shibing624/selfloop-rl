import argparse
import asyncio
import glob
import json
import os
import re
import time
from collections import Counter, defaultdict
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

_DISCOURSE_PATTERNS = {
    "wait": re.compile(r"\bwait\b", re.I),
    "hold_on": re.compile(r"\bhold on\b", re.I),
    "hmm": re.compile(r"\bhmm+\b", re.I),
    "actually": re.compile(r"\bactually\b", re.I),
    "alternatively": re.compile(r"\balternatively\b", re.I),
    "double_check": re.compile(r"\b(double[- ]?check|re[- ]?check|let me check|let's check|let me verify|let's verify)\b", re.I),
    "verify": re.compile(r"\bverify\b", re.I),
    "mistake": re.compile(r"\b(mistake|oops|wrong|error)\b", re.I),
    "but_contrast": re.compile(r"\b(but wait|however|instead)\b", re.I),
}


def analyze_single_result(path: str) -> dict[str, Any]:
    d = json.load(open(path, encoding="utf-8"))
    recs = d.get("records", [])
    s = d.get("summary", {})
    overall = s.get("overall", {})

    def agg_records(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        n = len(sub)
        tot_thk_toks = sum(max(1, r.get("think_tokens", 0)) for r in sub)
        marker_totals = {k: 0 for k in _DISCOURSE_PATTERNS}
        total_markers = 0
        total_para_breaks = 0
        for r in sub:
            txt = r.get("text", "")
            think_txt = txt.split("</think>", 1)[0] if "</think>" in txt else txt
            total_para_breaks += think_txt.count("\n\n")
            for k, pat in _DISCOURSE_PATTERNS.items():
                c = len(pat.findall(think_txt))
                marker_totals[k] += c
                total_markers += c
        per_1k = {k: round(1000.0 * v / tot_thk_toks, 2) for k, v in marker_totals.items()}
        return {
            "n": n,
            "acc": round(100.0 * sum(bool(r.get("correct")) for r in sub) / n, 2),
            "avg_total_toks": round(sum(r.get("total_tokens", 0) for r in sub) / n, 1),
            "avg_think_toks": round(sum(r.get("think_tokens", 0) for r in sub) / n, 1),
            "avg_ans_toks": round(sum(r.get("answer_tokens", 0) for r in sub) / n, 1),
            "end_think_rate": round(100.0 * sum(bool(r.get("has_end_think")) for r in sub) / n, 1),
            "markers_per_resp": round(total_markers / n, 2),
            "markers_per_1k_think_toks": round(1000.0 * total_markers / tot_thk_toks, 2),
            "para_breaks_per_resp": round(total_para_breaks / n, 2),
            "by_marker_per_1k": per_1k,
        }

    return {
        "file": os.path.basename(path),
        "summary_overall": overall,
        "all": agg_records(recs),
        "correct": agg_records([r for r in recs if r.get("correct")]),
        "incorrect": agg_records([r for r in recs if not r.get("correct")]),
        "by_difficulty": {
            diff: agg_records([r for r in recs if r.get("difficulty") == diff])
            for diff in sorted({r.get("difficulty", "") for r in recs if r.get("difficulty")})
        },
    }


def run_taxonomy(results_glob: str, out_json: str) -> None:
    files = sorted(glob.glob(results_glob))
    out = []
    for p in files:
        res = analyze_single_result(p)
        out.append(res)
        a = res["all"]
        if a:
            print(
                f"{res['file']:50s} acc={a['acc']:5.2f} tot={a['avg_total_toks']:6.1f} "
                f"thk={a['avg_think_toks']:6.1f} mk/resp={a['markers_per_resp']:5.2f} "
                f"mk/1k={a['markers_per_1k_think_toks']:5.2f} para={a['para_breaks_per_resp']:5.2f}"
            )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"models": out}, f, ensure_ascii=False, indent=2)


def run_loop_probe(
    specs_json: str,
    ref_eval_json: str,
    eval_jsonl: str,
    out_json: str,
    max_items: int = 40,
    max_seq_len: int = 1536,
    gpu_id: int = 0,
) -> None:
    """Measure inter-loop hidden-state drift, cosine similarity, and logit KL across Ouro loops t=0..T-1."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda:0")

    # Build a common set of prompt+response sequences from ref_eval_json (e.g., base Ouro-1.4B outputs)
    eval_map = {r["id"]: r for r in (json.loads(l) for l in open(eval_jsonl, encoding="utf-8") if l.strip())}
    ref_recs = json.load(open(ref_eval_json, encoding="utf-8"))["records"]
    # Pick stratified 40 records with valid </think> and moderate length
    by_suite: dict[str, list[dict[str, Any]]] = {}
    for r in ref_recs:
        if r.get("has_end_think") and r.get("think_tokens", 9999) <= 1200:
            by_suite.setdefault(r["suite"], []).append(r)
    chosen = []
    for s in sorted(by_suite.keys()):
        chosen.extend(by_suite[s][: max(1, max_items // max(1, len(by_suite)))])
    if len(chosen) < max_items:
        used = {r["id"] for r in chosen}
        for r in ref_recs:
            if r["id"] not in used:
                chosen.append(r)
                if len(chosen) >= max_items:
                    break

    specs = json.loads(specs_json)
    probe_results = []
    for sp in specs:
        label = sp["label"]
        model_path = sp["model_path"]
        ut_steps = int(sp.get("ut_steps", 4))
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to(device)
        # Unwrap @check_model_inputs if present in transformers 4.57.3
        import inspect
        ouro_cls = type(model.model)
        if "input_ids" not in inspect.signature(ouro_cls.forward).parameters and getattr(
            ouro_cls.forward, "__closure__", None
        ):
            ouro_cls.forward = ouro_cls.forward.__closure__[0].cell_contents
        model.model.total_ut_steps = ut_steps
        model.eval()

        drift_sum = [0.0] * (ut_steps - 1)
        cos_sum = [0.0] * (ut_steps - 1)
        kl_to_final_sum = [0.0] * (ut_steps - 1)
        top1_agree_sum = [0.0] * (ut_steps - 1)
        tok_count = 0

        with torch.no_grad():
            for rec in chosen:
                prob = eval_map[rec["id"]]["problem"]
                msg = (
                    "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
                    + prob
                )
                p_txt = tok.apply_chat_template(
                    [{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True
                )
                p_ids = tok.encode(p_txt, add_special_tokens=False)
                r_ids = tok.encode(rec["text"], add_special_tokens=False)
                full_ids = (p_ids + r_ids)[:max_seq_len]
                if len(full_ids) <= len(p_ids) + 4:
                    continue
                inp = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
                attn = torch.ones_like(inp)
                out = model.model(input_ids=inp, attention_mask=attn, use_cache=False)
                hs_list = out[1]  # list of T tensors [1, L, H]

                resp_slice = slice(len(p_ids) - 1, len(full_ids) - 1)
                h_final = hs_list[-1][:, resp_slice, :].float()
                logits_final = model.lm_head(hs_list[-1][:, resp_slice, :]).float()
                lp_final = F.log_softmax(logits_final, dim=-1)
                p_final = lp_final.exp()
                pred_final = logits_final.argmax(dim=-1)
                n_toks = h_final.shape[1]

                for t in range(ut_steps - 1):
                    ht = hs_list[t][:, resp_slice, :].float()
                    ht1 = hs_list[t + 1][:, resp_slice, :].float()
                    rel_drift = (torch.norm(ht1 - ht, dim=-1) / (torch.norm(ht1, dim=-1) + 1e-8)).sum().item()
                    cos = F.cosine_similarity(ht, ht1, dim=-1).sum().item()
                    drift_sum[t] += rel_drift
                    cos_sum[t] += cos

                    logits_t = model.lm_head(hs_list[t][:, resp_slice, :]).float()
                    lp_t = F.log_softmax(logits_t, dim=-1)
                    kl = torch.clamp((p_final * (lp_final - lp_t)).sum(dim=-1), 0.0, 20.0).sum().item()
                    agree = (logits_t.argmax(dim=-1) == pred_final).float().sum().item()
                    kl_to_final_sum[t] += kl
                    top1_agree_sum[t] += agree

                tok_count += n_toks

        res = {
            "label": label,
            "model_path": model_path,
            "ut_steps": ut_steps,
            "n_seqs": len(chosen),
            "n_resp_toks": tok_count,
            "rel_drift_t_to_t1": [round(x / max(1, tok_count), 4) for x in drift_sum],
            "cos_sim_t_to_t1": [round(x / max(1, tok_count), 4) for x in cos_sum],
            "kl_final_to_t": [round(x / max(1, tok_count), 4) for x in kl_to_final_sum],
            "top1_agree_with_final": [round(100.0 * x / max(1, tok_count), 2) for x in top1_agree_sum],
        }
        probe_results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        del model
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"probe_results": probe_results}, f, ensure_ascii=False, indent=2)


_LLM_SYSTEM = """You are an expert mathematical reasoning analyst evaluating LLM Chain-of-Thought (CoT) trajectories.
Analyze the trajectory semantically — DO NOT rely on superficial keyword counting (e.g., presence/absence of "Wait").
Return ONLY a valid JSON object matching the schema below, with no markdown fences or extra text."""

_PAIRED_SYSTEM = """You are an expert comparative analyst of LLM reasoning trajectories.
Compare how different models solve the EXACT SAME math problem, distinguishing: (a) eliminating post-solution overchecking, (b) pruning redundant phrasing/scaffolding, (c) genuine implicit step-folding (skipping explicit intermediate algebra while remaining correct), vs (d) failure to compress in dense models.
Return ONLY a valid JSON object, no markdown fences."""


class _RequestPacer:
    def __init__(self, qpm: int) -> None:
        self.interval = 60.0 / qpm * 1.05
        self.lock = asyncio.Lock()
        self.next_start = 0.0

    async def wait(self) -> None:
        async with self.lock:
            loop = asyncio.get_running_loop()
            delay = self.next_start - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            self.next_start = max(loop.time(), self.next_start) + self.interval


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
    try:
        obj = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
    if "productive_self_correction" in obj and "productive_self_corrections" not in obj:
        obj["productive_self_corrections"] = obj.pop("productive_self_correction")
    if "superfical_verifications" in obj and "superficial_verifications" not in obj:
        obj["superficial_verifications"] = obj.pop("superfical_verifications")
    return obj


def _make_traj_prompt(prob_text: str, gold_ans: str, rec: dict[str, Any]) -> str:
    txt = rec["text"]
    if len(txt) > 22000:
        txt = txt[:11000] + "\n...[TRUNCATED_MIDDLE]...\n" + txt[-11000:]
    return f"""Problem:
{prob_text}

Gold Answer: {gold_ans}
Model Metadata: correct={rec['correct']}, think_tokens={rec['think_tokens']}, total_tokens={rec['total_tokens']}, has_end_think={rec['has_end_think']}

Model Trajectory:
{txt}

Analyze the reasoning trajectory and return a JSON object with these exact keys:
{{
  "dominant_mode": "<one of: direct_concise | exploratory_productive | overthinking_redundant | indecisive_thrashing | pathological_repetition | premature_under_reasoning>",
  "forward_steps": <int: count of distinct meaningful forward reasoning/calculation steps>,
  "productive_self_corrections": <int: times model caught a real error or dead end and genuinely fixed/redirected>,
  "superficial_verifications": <int: redundant re-checks/re-derivations of an already valid result or empty 'let me verify' loops>,
  "stalled_backtracks": <int: abandoned/flipped branches or doubts that fail to converge or loop back without progress>,
  "repetition_loop_events": <int: blocks of verbatim or near-verbatim repetitive looping (>=2 consecutive repeats)>,
  "implicit_step_jumps": <int: times model skips verbose intermediate algebra/arithmetic and jumps directly to a valid derived intermediate result or answer>,
  "implicit_folding_level": <int 0-3: 0=verbose step-by-step, 1=normal concise explicit, 2=noticeably compressed with multi-step mental folding, 3=heavily folded/telegraphic skeleton>,
  "token_alloc_pct": {{
    "core_derivation": <int 0-100>,
    "verification_hesitation": <int 0-100>,
    "redundant_scaffolding": <int 0-100>,
    "pathological_loop": <int 0-100>
  }},
  "hesitation_trigger": "<one of: none | arithmetic_uncertainty | strategy_doubt | post_solution_overchecking | degeneration_loop | capacity_mismatch>",
  "diagnosis_zh": "<1-2 concise sentences in Simplified Chinese explaining what happened cognitively in this trace and why it succeeded or failed>"
}}
Ensure token_alloc_pct sums to 100."""


def _agg_llm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if r.get("analysis")]
    if not valid:
        return {}
    n = len(valid)
    mode_counts = Counter(r["analysis"]["dominant_mode"] for r in valid)
    trig_counts = Counter(r["analysis"]["hesitation_trigger"] for r in valid)
    return {
        "n": n,
        "acc": round(100.0 * sum(bool(r["correct"]) for r in valid) / n, 2),
        "avg_think_toks": round(sum(r["think_tokens"] for r in valid) / n, 1),
        "forward_steps": round(sum(r["analysis"]["forward_steps"] for r in valid) / n, 2),
        "productive_self_corrections": round(sum(r["analysis"]["productive_self_corrections"] for r in valid) / n, 2),
        "superficial_verifications": round(sum(r["analysis"]["superficial_verifications"] for r in valid) / n, 2),
        "stalled_backtracks": round(sum(r["analysis"]["stalled_backtracks"] for r in valid) / n, 2),
        "repetition_loop_events": round(sum(r["analysis"]["repetition_loop_events"] for r in valid) / n, 2),
        "implicit_step_jumps": round(sum(r["analysis"]["implicit_step_jumps"] for r in valid) / n, 2),
        "implicit_folding_level": round(sum(r["analysis"]["implicit_folding_level"] for r in valid) / n, 2),
        "token_alloc_pct": {
            k: round(sum(r["analysis"]["token_alloc_pct"].get(k, 0) for r in valid) / n, 1)
            for k in ("core_derivation", "verification_hesitation", "redundant_scaffolding", "pathological_loop")
        },
        "dominant_mode_pct": {k: round(100.0 * v / n, 1) for k, v in mode_counts.items()},
        "hesitation_trigger_counts": dict(trig_counts),
    }


def run_llm_taxonomy(
    results_glob: str,
    results_files: str,
    eval_jsonl: str,
    out_json: str,
    n_per_diff: int = 6,
    model: str = "gpt-4o-mini",
    base_url: str = "https://api.openai.com/v1",
    api_key_env: str = "OPENAI_API_KEY",
    qpm: int = 95,
    concurrency: int = 8,
    paired_models: str = "",
) -> None:
    from openai import AsyncOpenAI

    files = [p.strip() for p in results_files.split(",") if p.strip()] if results_files else sorted(glob.glob(results_glob))
    if not files:
        raise ValueError("No result JSON files matched for llm_taxonomy.")

    eval_rows = [json.loads(l) for l in open(eval_jsonl, encoding="utf-8") if l.strip()]
    eval_map = {r["id"]: r for r in eval_rows}

    by_diff: dict[str, list[dict[str, Any]]] = {}
    for r in eval_rows:
        by_diff.setdefault(r["difficulty"], []).append(r)

    sampled_ids: list[str] = []
    for diff in sorted(by_diff.keys()):
        arr = by_diff[diff]
        k = min(n_per_diff, len(arr))
        for i in range(k):
            sampled_ids.append(arr[int(i * len(arr) / k)]["id"])

    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for p in files:
        d = json.load(open(p, encoding="utf-8"))
        loaded[os.path.basename(p)] = {r["id"]: r for r in d["records"]}

    api_key = os.environ[api_key_env]

    async def _run() -> dict[str, Any]:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0, max_retries=0)
        pacer = _RequestPacer(qpm)
        sem = asyncio.Semaphore(concurrency)
        stats = {"calls": 0, "ok": 0, "err_429": 0, "err_other": 0, "parse_fail": 0}

        async def call_one(system: str, prompt: str) -> dict[str, Any] | None:
            for attempt in range(3):
                async with sem:
                    await pacer.wait()
                    stats["calls"] += 1
                    try:
                        resp = await client.chat.completions.create(
                            model=model,
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                            max_tokens=1024,
                            reasoning_effort="no_think",
                        )
                        obj = _parse_json_obj(resp.choices[0].message.content or "")
                        if obj is not None:
                            stats["ok"] += 1
                            return obj
                        stats["parse_fail"] += 1
                    except Exception as e:
                        if "429" in str(e):
                            stats["err_429"] += 1
                            await asyncio.sleep(2.0 * (attempt + 1))
                        else:
                            if stats["err_other"] == 0:
                                print(f"[llm_taxonomy] API error sample: {type(e).__name__}: {e}", flush=True)
                            stats["err_other"] += 1
                            await asyncio.sleep(1.0)
            return None

        tasks = []
        meta = []
        for mf, rec_map in loaded.items():
            for pid in sampled_ids:
                prob = eval_map[pid]
                rec = rec_map[pid]
                tasks.append(call_one(_LLM_SYSTEM, _make_traj_prompt(prob["problem"], prob["answer"], rec)))
                meta.append(("traj", mf, pid, prob["difficulty"], rec["correct"], rec["think_tokens"], rec["has_end_think"]))

        pm_list = [x.strip() for x in paired_models.split(",") if x.strip()]
        if len(pm_list) == 3:
            m_a, m_b, m_c = pm_list
            for pid in sampled_ids:
                prob = eval_map[pid]
                ra, rb, rc = loaded[m_a][pid], loaded[m_b][pid], loaded[m_c][pid]
                def clip(t: str) -> str:
                    return t if len(t) <= 7000 else t[:3500] + "\n...[MID]...\n" + t[-3500:]
                pprompt = f"""Problem ({prob['difficulty']}):
{prob['problem']}
Gold Answer: {prob['answer']}

=== Trace A: {m_a} (correct={ra['correct']}, think_tok={ra['think_tokens']}) ===
{clip(ra['text'])}

=== Trace B: {m_b} (correct={rb['correct']}, think_tok={rb['think_tokens']}) ===
{clip(rb['text'])}

=== Trace C: {m_c} (correct={rc['correct']}, think_tok={rc['think_tokens']}) ===
{clip(rc['text'])}

Compare A -> B and A/B vs C and return JSON:
{{
  "what_B_removed_vs_A": ["<1-3 items: post_solution_overchecking | mid_solve_hesitation | verbose_scaffolding | algebraic_intermediate_steps | wrong_branch>"],
  "evidence_of_latent_step_folding": <bool>,
  "step_folding_detail_zh": "<1-2 sentences in Simplified Chinese>",
  "why_C_stayed_long_zh": "<1-2 sentences in Simplified Chinese>"
}}"""
                tasks.append(call_one(_PAIRED_SYSTEM, pprompt))
                meta.append(("paired", f"{m_a}|{m_b}|{m_c}", pid, prob["difficulty"], True, 0, True))

        t0 = time.time()
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - t0

        traj_rows: list[dict[str, Any]] = []
        paired_rows: list[dict[str, Any]] = []
        for m, res in zip(meta, results):
            kind, mf, pid, diff, corr, thk, end_thk = m
            if kind == "paired":
                paired_rows.append({"models": mf, "pid": pid, "difficulty": diff, "analysis": res})
            else:
                traj_rows.append({
                    "model_file": mf,
                    "pid": pid,
                    "difficulty": diff,
                    "correct": corr,
                    "think_tokens": thk,
                    "has_end_think": end_thk,
                    "analysis": res,
                })

        by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in traj_rows:
            by_model[r["model_file"]].append(r)

        summary = []
        for mf in loaded:
            rows = by_model[mf]
            summary.append({
                "file": mf,
                "all": _agg_llm_rows(rows),
                "correct": _agg_llm_rows([r for r in rows if r["correct"]]),
                "incorrect": _agg_llm_rows([r for r in rows if not r["correct"]]),
                "by_difficulty": {
                    d: _agg_llm_rows([r for r in rows if r["difficulty"] == d])
                    for d in sorted({r["difficulty"] for r in rows})
                },
            })

        return {
            "meta": {
                "model": model,
                "n_sampled_ids": len(sampled_ids),
                "sampled_ids": sampled_ids,
                "stats": stats,
                "elapsed_s": round(elapsed, 1),
                "actual_qpm": round(stats["calls"] / max(1e-6, elapsed / 60.0), 1),
            },
            "models": summary,
            "paired": paired_rows,
            "records": traj_rows,
        }

    out_obj = asyncio.run(_run())
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)
    print(
        f"llm_taxonomy done: calls={out_obj['meta']['stats']} elapsed={out_obj['meta']['elapsed_s']}s "
        f"qpm={out_obj['meta']['actual_qpm']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["taxonomy", "loop_probe", "llm_taxonomy"])
    parser.add_argument("--results_glob", default="")
    parser.add_argument("--results_files", default="")
    parser.add_argument("--specs_json", default="[]")
    parser.add_argument("--ref_eval_json", default="")
    parser.add_argument("--eval_jsonl", default="")
    parser.add_argument("--out_json", required=True)
    parser.add_argument("--max_items", type=int, default=40)
    parser.add_argument("--max_seq_len", type=int, default=1536)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--n_per_diff", type=int, default=6)
    parser.add_argument("--llm_model", default="gpt-4o-mini")
    parser.add_argument("--llm_base_url", default="https://api.openai.com/v1")
    parser.add_argument("--api_key_env", default="OPENAI_API_KEY")
    parser.add_argument("--qpm", type=int, default=95)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--paired_models", default="")
    args = parser.parse_args()

    if args.mode == "taxonomy":
        run_taxonomy(args.results_glob, args.out_json)
    elif args.mode == "llm_taxonomy":
        run_llm_taxonomy(
            results_glob=args.results_glob,
            results_files=args.results_files,
            eval_jsonl=args.eval_jsonl,
            out_json=args.out_json,
            n_per_diff=args.n_per_diff,
            model=args.llm_model,
            base_url=args.llm_base_url,
            api_key_env=args.api_key_env,
            qpm=args.qpm,
            concurrency=args.concurrency,
            paired_models=args.paired_models,
        )
    else:
        run_loop_probe(
            args.specs_json,
            args.ref_eval_json,
            args.eval_jsonl,
            args.out_json,
            max_items=args.max_items,
            max_seq_len=args.max_seq_len,
            gpu_id=args.gpu_id,
        )


if __name__ == "__main__":
    main()
