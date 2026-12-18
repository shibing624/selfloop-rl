"""SelfLoop-RL verifiable Math & Coding rewards, adaptive length shaping, and bounded DCSD KL."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ast
import math
import os
import re
import secrets
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_BOXED_RE = re.compile(r"\\boxed\{")
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_STRIP_SPECIAL_RE = re.compile(r"<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|<\|end_of_text\|>")

_STANDARD_DIFFICULTY_KEYS = frozenset(
    {"math_standard", "code_standard", "standard", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "mbppplus", "gsm8k"}
)
_HARD_DIFFICULTY_KEYS = frozenset(
    {"math_hard", "code_hard", "hard", "aime", "aime24", "aime25", "dapo_hard", "lcb", "livecodebench", "taco_hard"}
)
_CODE_SUITE_KEYS = frozenset(
    {"code", "humaneval", "humaneval_plus", "mbpp", "mbppplus", "mbpp_plus", "lcb", "livecodebench", "taco", "kodcode", "apps"}
)


_RLIMIT_PREAMBLE = """import resource as _res
for _lim, _val in ((_res.RLIMIT_AS, 8 * 1024 * 1024 * 1024), (_res.RLIMIT_CPU, 6), (_res.RLIMIT_FSIZE, 16 * 1024 * 1024), (_res.RLIMIT_CORE, 0)):
    try:
        _res.setrlimit(_lim, (_val, _val))
    except (ValueError, OSError):
        pass
del _res, _lim, _val
"""


def is_code_item(item: dict[str, Any]) -> bool:
    suite = str(item.get("suite", "")).lower()
    return (
        "code" in suite
        or suite in _CODE_SUITE_KEYS
        or "test_code" in item
        or "test_cases" in item
        or "test_list" in item
    )


def clean_decoded_text(txt: str) -> str:
    return _STRIP_SPECIAL_RE.sub("", txt or "")


def build_prompt_for_item(item: dict[str, Any], task: str = "auto") -> str:
    """Build the canonical user prompt text for Math, Coding, or General items."""
    if item.get("prompt_text"):
        return str(item["prompt_text"])
    eff_task = str(task).lower()
    if eff_task == "auto":
        suite = str(item.get("suite", "")).lower()
        if (
            "code" in suite
            or suite in _CODE_SUITE_KEYS
            or "test_code" in item
            or "test_cases" in item
            or "test_list" in item
        ):
            eff_task = "code"
        elif "answer" in item or "math" in suite or suite in ("gsm8k", "aime", "aime24", "aime25", "dapo"):
            eff_task = "math"
        else:
            eff_task = "general"
    if eff_task == "math":
        return (
            "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
            + str(item.get("problem") or item.get("question") or item.get("prompt") or "")
        )
    if eff_task == "code":
        io_mode = str(item.get("io_mode", "")).lower()
        problem = str(item.get("problem") or item.get("prompt") or "")
        if io_mode == "stdio" or "test_cases" in item:
            return (
                "Solve the following programming problem in Python. Read from standard input and write to standard output. "
                "Put your complete self-contained executable Python code inside a single ```python ... ``` block.\n\n"
                + problem
            )
        ep = str(item.get("entry_point") or "").strip()
        if ep:
            return (
                "Complete the following Python function. Put the complete self-contained Python implementation "
                f"(including function signature `{ep}` and required imports) inside a single ```python ... ``` block.\n\n"
                + problem
            )
        return (
            "Write a Python function to solve the following task. Put your complete executable code inside a single "
            "```python ... ``` block.\n\n" + problem
        )
    return str(item.get("problem") or item.get("prompt") or item.get("question") or "")


def extract_python_code(solution_str: str) -> str:
    txt = solution_str or ""
    body = txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()
    matches = _CODE_BLOCK_RE.findall(body)
    if matches:
        return matches[-1].strip()
    return ""


def _run_python_sandbox(
    script: str,
    *,
    stdin_data: str | None = None,
    timeout_s: float = 6.0,
    pass_fds: tuple[int, ...] = (),
) -> tuple[bool, str, str]:
    """Run Python snippet in an env-sanitized tempdir subprocess with RLIMIT_{AS,CPU,FSIZE,CORE}.

    Note: sanitizes env vars and caps memory/CPU/disk output; not a container/netns boundary.
    """
    try:
        compile(script, "<selfloop_sandbox>", "exec")
    except SyntaxError:
        return False, "", "syntax_error"

    with tempfile.TemporaryDirectory(prefix="selfloop_code_") as tmpdir:
        sp = os.path.join(tmpdir, "run_test.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(_RLIMIT_PREAMBLE + script)
        sub_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONNOUSERSITE": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
        if "PYTHONPATH" in os.environ:
            sub_env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        try:
            proc = subprocess.run(
                [sys.executable, sp],
                cwd=tmpdir,
                env=sub_env,
                input=stdin_data,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                pass_fds=pass_fds,
            )
            return proc.returncode == 0, proc.stdout, ("ok" if proc.returncode == 0 else "runtime_error")
        except subprocess.TimeoutExpired:
            return False, "", "timeout"


def _normalize_stdio(text: str) -> str:
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines())


def _build_test_runner_parts(test_code: str) -> tuple[str, str, str]:
    """Ensure `test_code` actually executes tests (supporting top-level asserts, `def test_*`, and `unittest`)."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return "", "", "invalid_test_code"

    has_top_level_exec = any(
        isinstance(node, (ast.Assert, ast.Expr, ast.If))
        for node in tree.body
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))
    )
    has_unittest = any(
        isinstance(node, ast.ClassDef)
        and any(
            (isinstance(b, ast.Attribute) and b.attr == "TestCase")
            or (isinstance(b, ast.Name) and b.id == "TestCase")
            for b in node.bases
        )
        for node in tree.body
    )
    test_fns = [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and len(node.args.args) == 0
    ]
    if not has_top_level_exec and not has_unittest and not test_fns:
        return "", "", "no_executable_tests"

    prefix = ""
    parts: list[str] = []
    if test_fns:
        parts.extend(f"{fn}()" for fn in test_fns)
    if has_unittest:
        # Neutralize `unittest.main()` inside `test_code` so `sys.exit(0)` cannot skip our runner & sentinel.
        prefix = "import unittest as _ut_pre\n_ut_pre.main = lambda *a, **kw: None\n"
        parts.append(
            "\nimport unittest as _ut\n"
            "_suite = _ut.defaultTestLoader.loadTestsFromModule(__import__('__main__'))\n"
            "_res = _ut.TextTestRunner(verbosity=0).run(_suite)\n"
            "assert _res.testsRun > 0 and _res.wasSuccessful(), 'unittest_failed'\n"
        )
    return prefix, "\n" + "\n".join(parts) + "\n", "ok"


def check_code_main(item: dict[str, Any], solution_str: str, timeout_s: float = 6.0) -> tuple[bool, str]:
    code = extract_python_code(solution_str)
    if not code:
        return False, "no_code"

    io_mode = str(item.get("io_mode", "")).lower()
    test_cases = item.get("test_cases")
    if io_mode == "stdio" or (isinstance(test_cases, list) and len(test_cases) > 0):
        if not isinstance(test_cases, list) or len(test_cases) == 0:
            return False, "missing_test_cases"
        for tc in test_cases:
            stdin_s = str(tc.get("input", ""))
            expected_s = _normalize_stdio(str(tc.get("output", "")))
            ok, stdout_s, status = _run_python_sandbox(code, stdin_data=stdin_s, timeout_s=timeout_s)
            if not ok:
                return False, status
            if _normalize_stdio(stdout_s) != expected_s:
                return False, "wrong_output"
        return True, "ok"

    raw_imports = item.get("test_imports")
    imp_lines = "\n".join(str(x) for x in raw_imports) if isinstance(raw_imports, list) else ""
    header = "from typing import *\nimport math, collections, itertools, heapq, bisect, re\n"
    test_code = str(item.get("test_code") or item.get("test") or "").strip()
    if not test_code and isinstance(item.get("test_list"), list):
        test_code = "\n".join(str(x) for x in item["test_list"])
    if not test_code:
        return False, "missing_test_code"

    entry_point = str(item.get("entry_point") or "").strip()
    sentinel = f"__SELFLOOP_OK_{secrets.token_hex(8)}__"
    candidates: list[str] = []
    if "def check(" in test_code:
        if not entry_point:
            return False, "missing_entry_point"
        prefix = (
            "import unittest as _ut_pre\n_ut_pre.main = lambda *a, **kw: None\n"
            if "unittest" in test_code
            else ""
        )
        candidates.append(
            f"{header}{imp_lines}\n{code}\n\n{prefix}{test_code}\n\ncheck({entry_point})\n"
        )
        prompt_prefix = str(item.get("prompt") or "")
        if prompt_prefix:
            candidates.append(
                f"{prompt_prefix}\n{code}\n\n{prefix}{test_code}\n\ncheck({entry_point})\n"
            )
    else:
        prefix, suffix, runner_status = _build_test_runner_parts(test_code)
        if runner_status != "ok":
            return False, runner_status
        candidates.append(f"{header}{imp_lines}\n{code}\n\n{prefix}{test_code}\n{suffix}")

    last_status = "failed"
    for sc in candidates:
        r_fd, w_fd = os.pipe()
        try:
            os.write(w_fd, sentinel.encode("utf-8"))
            os.close(w_fd)
            w_fd = -1
            sc_with_pipe = f"{sc}\nimport os as _os_end\nprint(_os_end.read({r_fd}, 64).decode('utf-8'))\n"
            ok, stdout_s, status = _run_python_sandbox(sc_with_pipe, timeout_s=timeout_s, pass_fds=(r_fd,))
            if ok and sentinel in stdout_s:
                return True, "ok"
        finally:
            if w_fd >= 0:
                os.close(w_fd)
            os.close(r_fd)
        last_status = status
    return False, last_status


def verify_rollout(item: dict[str, Any], response_text: str, *, task: str = "auto") -> tuple[float, str]:
    """Unified verifiable Math + Coding scorer returning `(1.0 if exact_pass else 0.0, reason)`."""
    eff_task = str(task).lower()
    use_code = (eff_task == "code") or (eff_task == "auto" and is_code_item(item))
    if use_code:
        ok, reason = check_code_main(item, response_text)
        return (1.0 if ok else 0.0), reason
    ans = item.get("answer")
    if ans is None or str(ans).strip() == "":
        return 0.0, "missing_answer"
    ok, reason = check_math_main(response_text, str(ans))
    return (1.0 if ok else 0.0), reason


def _verify_rollout_pair(pair: tuple[dict[str, Any], str, str]) -> tuple[float, str]:
    return verify_rollout(pair[0], pair[1], task=pair[2])


def verify_rollouts_batch(
    items_and_responses: list[tuple[dict[str, Any], str]],
    *,
    max_workers: int = 16,
    task: str = "auto",
) -> list[tuple[float, str]]:
    if not items_and_responses:
        return []
    eff_task = str(task).lower()
    triples = [(it, resp, eff_task) for it, resp in items_and_responses]
    has_code = (eff_task == "code") or (eff_task == "auto" and any(is_code_item(it) for it, _ in items_and_responses))
    if not has_code or max_workers <= 1 or len(triples) <= 1:
        return [_verify_rollout_pair(t) for t in triples]
    with ProcessPoolExecutor(max_workers=min(max_workers, len(triples))) as ex:
        return list(ex.map(_verify_rollout_pair, triples))


def resolve_length_schedule(
    item: dict[str, Any],
    default_target: int,
    default_ramp: int,
    *,
    use_adaptive_length: bool = True,
) -> tuple[int, int]:
    if "target_think_tokens" in item or "len_ramp_tokens" in item:
        t = int(item.get("target_think_tokens", default_target))
        r = int(item.get("len_ramp_tokens", default_ramp))
        return t, r
    if use_adaptive_length:
        diff = str(item.get("difficulty", "")).strip().lower()
        suite = str(item.get("suite", "")).strip().lower()
        for key in (diff, suite):
            if key in _STANDARD_DIFFICULTY_KEYS:
                return 350, 1200
            if key in _HARD_DIFFICULTY_KEYS:
                return 850, 2400
    return int(default_target), int(default_ramp)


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


def compute_selfloop_rewards(
    group: list[dict[str, Any]],
    *,
    is_short: bool = True,
    target_think_tokens: int = 600,
    len_ramp_tokens: int = 2000,
    len_alpha: float = 0.35,
    len_beta: float = 0.35,
    min_correct_reward: float = 0.55,
    max_correct_reward: float = 1.35,
    unclosed_correct_reward: float = 0.25,
    adv_norm: str = "std",
    use_adaptive_length: bool = False,
) -> list[dict[str, Any]]:
    """Compute SelfLoop-RL rewards and group-relative advantages for one prompt rollout group.

    Each item in ``group`` must provide ``correct`` (float/bool), ``think_tokens`` (int),
    and ``has_end_think`` (bool).
    """
    corr_lens = [x["think_tokens"] for x in group if float(x["correct"]) > 0.5 and x["has_end_think"]]
    mu_l = sum(corr_lens) / len(corr_lens) if corr_lens else 0.0
    var_l = sum((l - mu_l) ** 2 for l in corr_lens) / len(corr_lens) if len(corr_lens) >= 2 else 0.0
    std_l = math.sqrt(var_l)

    out: list[dict[str, Any]] = []
    for x in group:
        corr = float(x["correct"])
        if not is_short:
            r_val = corr
        elif corr < 0.5:
            r_val = 0.0
        elif not x["has_end_think"]:
            r_val = float(unclosed_correct_reward)
        else:
            item_target, item_ramp = resolve_length_schedule(
                x, target_think_tokens, len_ramp_tokens, use_adaptive_length=use_adaptive_length
            )
            ramp = float(item_ramp if item_ramp > 0 else item_target)
            rel = (
                max(-1.5, min(1.5, (x["think_tokens"] - mu_l) / (std_l + 50.0)))
                if len(corr_lens) >= 2
                else 0.0
            )
            abs_pen = min(
                1.0,
                max(0.0, x["think_tokens"] - item_target) / max(1.0, ramp),
            )
            r_val = max(
                float(min_correct_reward),
                min(float(max_correct_reward), 1.0 - float(len_alpha) * rel - float(len_beta) * abs_pen),
            )
        item = dict(x)
        item["reward"] = float(r_val)
        out.append(item)

    mean_r = sum(x["reward"] for x in out) / max(1, len(out))
    std_r = math.sqrt(sum((x["reward"] - mean_r) ** 2 for x in out) / max(1, len(out)))
    for x in out:
        adv = x["reward"] - mean_r
        if adv_norm == "std":
            adv = adv / (std_r + 1e-4)
        x["advantage"] = float(adv)
    return out


def compute_dcsd_kl(
    log_probs_teacher: "torch.Tensor",
    log_probs_student: "torch.Tensor",
    *,
    kl_clamp_max: float = 10.0,
) -> "torch.Tensor":
    """Clamped token-level forward KL(p_teacher || p_student) for Depth-Cross Self-Distillation."""
    import torch

    probs_t = log_probs_teacher.exp()
    kl_tok = (probs_t * (log_probs_teacher - log_probs_student)).sum(dim=-1)
    return torch.clamp(kl_tok, 0.0, float(kl_clamp_max))
