"""SelfLoop-RL verifiable Math & Coding rewards, adaptive length shaping, and bounded DCSD KL."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import ast
import json
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

_BOXED_RE = re.compile(r"\\boxed\{")
_MCQ_ANS_RE = re.compile(
    r"(?i:final\s+answer|answer)\s*(?::|\bis\b)\s*:?\s*(?:\*\*|__)?\s*\(?\s*([A-Z])\s*\)?(?=\s|\*\*|__|[\.,;]|$)"
)
_MCQ_LATEX_WRAP_RE = re.compile(r"\\(?:text|textbf|mathbf|mathrm|mathrm|textit|emph)\s*\{([^{}]*)\}")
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
_MCQ_SUITE_KEYS = frozenset({"mmlu_pro", "gpqa", "mcq"})


_RLIMIT_PREAMBLE = """import resource as _res
for _lim, _val in ((_res.RLIMIT_AS, 8 * 1024 * 1024 * 1024), (_res.RLIMIT_CPU, 6), (_res.RLIMIT_FSIZE, 16 * 1024 * 1024), (_res.RLIMIT_CORE, 0)):
    try:
        _res.setrlimit(_lim, (_val, _val))
    except (ValueError, OSError):
        pass
del _res, _lim, _val
"""

_RLIMIT_OUTER_PREAMBLE = """import resource as _res
for _lim, _val in ((_res.RLIMIT_AS, 8 * 1024 * 1024 * 1024), (_res.RLIMIT_FSIZE, 16 * 1024 * 1024), (_res.RLIMIT_CORE, 0)):
    try:
        _res.setrlimit(_lim, (_val, _val))
    except (ValueError, OSError):
        pass
del _res, _lim, _val
"""

_CHILD_PREEXEC_CODE = """def _child_rlimit(cpu_s):
    import resource as _res
    for _lim, _val in ((_res.RLIMIT_AS, 8 * 1024 * 1024 * 1024), (_res.RLIMIT_CPU, cpu_s), (_res.RLIMIT_FSIZE, 16 * 1024 * 1024), (_res.RLIMIT_CORE, 0)):
        try:
            _res.setrlimit(_lim, (_val, _val))
        except (ValueError, OSError):
            pass
"""


def _effective_code_io_mode(item: dict[str, Any]) -> str:
    m = str(item.get("io_mode", "")).lower()
    if m in ("stdio", "stdin"):
        return "stdio"
    if m in ("functional", "call_based"):
        return "functional"
    tc = item.get("test_cases")
    if isinstance(tc, list) and len(tc) > 0:
        return "stdio"
    return "assert"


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
            eff_task = "mcq" if suite in _MCQ_SUITE_KEYS else "math"
        else:
            eff_task = "general"
    if eff_task == "mcq":
        return (
            "Answer the following multiple-choice question. Think carefully, and put only the final option letter "
            "inside \\boxed{} (e.g., \\boxed{A}).\n\n"
            + str(item.get("problem") or item.get("question") or item.get("prompt") or "")
        )
    if eff_task == "math":
        return (
            "Solve the following math problem step by step, and put your final answer within \\boxed{}.\n\n"
            + str(item.get("problem") or item.get("question") or item.get("prompt") or "")
        )
    if eff_task == "code":
        io_mode = _effective_code_io_mode(item)
        problem = str(item.get("problem") or item.get("prompt") or "")
        if io_mode == "stdio":
            return (
                "Solve the following programming problem in Python. Read from standard input and write to standard output. "
                "Put your complete self-contained executable Python code inside a single ```python ... ``` block.\n\n"
                + problem
            )
        if io_mode == "functional":
            starter = str(item.get("starter_code") or "").strip()
            starter_block = f"\n\nStarter code:\n```python\n{starter}\n```" if starter else ""
            return (
                "Solve the following programming problem in Python by completing the given starter code. "
                "Put your complete self-contained Python code inside a single ```python ... ``` block.\n\n"
                + problem
                + starter_block
            )
        ep = str(item.get("entry_point") or "").strip()
        if ep and ep.isidentifier():
            return (
                "Complete the following Python function. Put the complete self-contained Python implementation "
                f"(including function signature `{ep}` and required imports) inside a single ```python ... ``` block.\n\n"
                + problem
            )
        tlist = item.get("test_list")
        if isinstance(tlist, list) and tlist:
            return (
                "Write a Python function to solve the following task. Make sure the function name matches the assertions below. "
                "Put your complete executable code inside a single ```python ... ``` block.\n\n"
                + problem
                + f"\nExample assertion:\n```python\n{tlist[0]}\n```"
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
    extra_files: dict[str, str] | None = None,
    outer_only_rlimit: bool = False,
    cpu_limit_s: int = 6,
) -> tuple[bool, str, str]:
    """Run Python snippet in an env-sanitized tempdir subprocess with RLIMIT_{AS,CPU,FSIZE,CORE}.

    Note: sanitizes env vars and caps memory/CPU/disk output; not a container/netns boundary.
    """
    try:
        compile(script, "<selfloop_sandbox>", "exec")
    except SyntaxError:
        return False, "", "syntax_error"

    with tempfile.TemporaryDirectory(prefix="selfloop_code_") as tmpdir:
        base_real = os.path.realpath(tmpdir)
        if extra_files:
            for rel_name, content in extra_files.items():
                dest = os.path.realpath(os.path.join(base_real, rel_name))
                if not dest.startswith(base_real + os.sep):
                    raise ValueError(f"extra_files path escapes sandbox: {rel_name!r}")
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "w", encoding="utf-8") as ef:
                    ef.write(content)
        sp = os.path.join(tmpdir, "run_test.py")
        if outer_only_rlimit:
            preamble = _RLIMIT_OUTER_PREAMBLE
        else:
            preamble = _RLIMIT_PREAMBLE.replace("(_res.RLIMIT_CPU, 6)", f"(_res.RLIMIT_CPU, {int(cpu_limit_s)})")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(preamble + script)
        sub_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "SELFLOOP_WORKER_BASE": tempfile.gettempdir(),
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
        proc = None
        try:
            run_kw: dict[str, Any] = {
                "cwd": tmpdir,
                "env": sub_env,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "pass_fds": pass_fds,
                "start_new_session": True,
            }
            if stdin_data is not None:
                run_kw["stdin"] = subprocess.PIPE
            else:
                run_kw["stdin"] = subprocess.DEVNULL
            proc = subprocess.Popen(
                [sys.executable, sp],
                **run_kw,
            )
            stdout_s, stderr_s = proc.communicate(input=stdin_data, timeout=timeout_s)
            if proc.returncode == 0:
                return True, stdout_s, "ok"
            if proc.returncode == -signal.SIGXCPU or "__SELFLOOP_TIMEOUT__" in (stderr_s or ""):
                return False, "", "timeout"
            return False, "", "runtime_error"
        except subprocess.TimeoutExpired:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.communicate(timeout=0.5)
                except subprocess.TimeoutExpired:
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        if stream is not None:
                            try:
                                stream.close()
                            except OSError:
                                pass
                    try:
                        proc.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
            return False, "", "timeout"
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass


def _normalize_stdio(text: str) -> str:
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines())


def _json_approx_eq(got: Any, exp: Any) -> bool:
    if isinstance(got, (int, float)) and isinstance(exp, (int, float)) and not isinstance(got, bool) and not isinstance(exp, bool):
        if isinstance(got, float) or isinstance(exp, float):
            return math.isclose(float(got), float(exp), rel_tol=1e-6, abs_tol=1e-6)
        return got == exp
    if isinstance(got, list) and isinstance(exp, list):
        return len(got) == len(exp) and all(_json_approx_eq(g, e) for g, e in zip(got, exp))
    if isinstance(got, dict) and isinstance(exp, dict):
        return got.keys() == exp.keys() and all(_json_approx_eq(got[k], exp[k]) for k in got)
    return got == exp


def _build_test_runner_parts(test_code: str) -> tuple[str, str, str]:
    """Ensure `test_code` actually executes tests (supporting top-level asserts, `def test_*`, and `unittest`)."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return "", "", "invalid_test_code"

    has_top_level_exec = any(
        isinstance(node, (ast.Assert, ast.Expr, ast.If, ast.For, ast.While, ast.With, ast.Try))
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
            "_suite = _ut.defaultTestLoader.loadTestsFromModule(globals().get('__selfloop_test_mod__') or __import__('__main__'))\n"
            "_res = _ut.TextTestRunner(verbosity=0).run(_suite)\n"
            "assert _res.testsRun > 0 and _res.wasSuccessful(), 'unittest_failed'\n"
        )
    return prefix, "\n" + "\n".join(parts) + "\n", "ok"


def check_code_main(item: dict[str, Any], solution_str: str, timeout_s: float = 6.0) -> tuple[bool, str]:
    code = extract_python_code(solution_str)
    if not code:
        return False, "no_code"

    try:
        compile(code, "<solution>", "exec")
    except SyntaxError:
        return False, "syntax_error"

    io_mode = _effective_code_io_mode(item)
    test_cases = item.get("test_cases")
    sentinel = f"__SELFLOOP_OK_{secrets.token_hex(8)}__"

    if io_mode == "functional":
        if not isinstance(test_cases, list) or len(test_cases) == 0:
            return False, "missing_test_cases"
        raw_fn = item.get("func_name") or item.get("entry_point") or ""
        func_name = str(raw_fn).strip()
        if not func_name.isidentifier():
            return False, "missing_func_name"
        n_cases = len(test_cases)
        cpu_budget = max(6, int(math.ceil(timeout_s)) * n_cases)
        wall_budget = max(10.0, timeout_s * n_cases + 4.0)
        inputs_only = [str(tc.get("input", "")) for tc in test_cases]
        worker_code = (
            "from typing import *\n"
            "import json as _json, math, collections, itertools, heapq, bisect, re, os as _os, sys as _sys\n"
            "_real_out = _os.fdopen(_os.dup(1), 'w', encoding='utf-8')\n"
            "_devnull_fd = _os.open(_os.devnull, _os.O_WRONLY)\n"
            "_os.dup2(_devnull_fd, 1)\n"
            "_os.close(_devnull_fd)\n"
            "with open('solution.py', 'r', encoding='utf-8') as _sf:\n"
            "    exec(compile(_sf.read(), 'solution.py', 'exec'), globals())\n"
            f"_fn = globals().get({func_name!r})\n"
            "if _fn is None and 'Solution' in globals():\n"
            "    try:\n"
            f"        _fn = getattr(Solution(), {func_name!r})\n"
            "    except Exception:\n"
            "        _fn = None\n"
            "assert _fn is not None, 'missing_function'\n"
            "with open('inputs.json', 'r', encoding='utf-8') as _cf:\n"
            "    _inputs = _json.load(_cf)\n"
            "_outs = []\n"
            "for _inp in _inputs:\n"
            "    _args = [_json.loads(line) for line in str(_inp).splitlines() if line.strip()]\n"
            "    _got = _fn(*_args)\n"
            "    if isinstance(_got, tuple):\n"
            "        _got = list(_got)\n"
            "    _outs.append(_got)\n"
            "_real_out.write(_json.dumps(_outs))\n"
            "_real_out.flush()\n"
        )
        ok, stdout_s, status = _run_python_sandbox(
            worker_code,
            timeout_s=wall_budget,
            extra_files={"solution.py": code, "inputs.json": json.dumps(inputs_only)},
            cpu_limit_s=cpu_budget,
        )
        if not ok:
            return False, status
        try:
            outs = json.loads(stdout_s)
        except Exception:
            return False, "invalid_output"
        if not isinstance(outs, list) or len(outs) != n_cases:
            return False, "incomplete_results"
        for got, tc in zip(outs, test_cases):
            try:
                exp = json.loads(str(tc["output"]))
            except Exception:
                return False, "invalid_expected"
            if not _json_approx_eq(got, exp):
                return False, "wrong_output"
        return True, "ok"

    if io_mode == "stdio":
        if not isinstance(test_cases, list) or len(test_cases) == 0:
            return False, "missing_test_cases"
        cpu_per_case = max(1, int(math.ceil(timeout_s)))
        wall_per_case = float(cpu_per_case) + 1.0
        for tc in test_cases:
            stdin_s = str(tc.get("input", ""))
            expected_s = _normalize_stdio(str(tc.get("output", "")))
            ok, stdout_s, status = _run_python_sandbox(
                code, stdin_data=stdin_s, timeout_s=wall_per_case, cpu_limit_s=cpu_per_case
            )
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
    if "def check(" in test_code:
        if not entry_point or not entry_point.isidentifier():
            return False, "missing_entry_point"
        prefix = (
            "import unittest as _ut_pre\n_ut_pre.main = lambda *a, **kw: None\n"
            if "unittest" in test_code
            else ""
        )
        test_script = f"{header}{imp_lines}\n\n{prefix}{test_code}\n\ncheck({entry_point})\n"
    else:
        prefix, suffix, runner_status = _build_test_runner_parts(test_code)
        if runner_status != "ok":
            return False, runner_status
        test_script = f"{header}{imp_lines}\n\n{prefix}{test_code}\n{suffix}"

    rpc_worker_code = (
        "import collections, contextlib, json, math, os, struct, sys\n"
        "if hasattr(sys, 'set_int_max_str_digits'):\n"
        "    sys.set_int_max_str_digits(0)\n"
        "req_fd = int(sys.argv[1])\n"
        "resp_fd = int(sys.argv[2])\n"
        "sol_file = sys.argv[3]\n"
        "def _jenc(x):\n"
        "    if x is None or isinstance(x, (bool, int, str)):\n"
        "        return x\n"
        "    if isinstance(x, float):\n"
        "        if math.isnan(x): return {'__sl__': 'float', 'v': 'nan'}\n"
        "        if math.isinf(x): return {'__sl__': 'float', 'v': 'inf' if x > 0 else '-inf'}\n"
        "        return x\n"
        "    if isinstance(x, complex):\n"
        "        return {'__sl__': 'complex', 'v': [_jenc(x.real), _jenc(x.imag)]}\n"
        "    if isinstance(x, collections.Counter):\n"
        "        return {'__sl__': 'counter', 'v': [[_jenc(k), _jenc(v)] for k, v in x.items()]}\n"
        "    if isinstance(x, list):\n"
        "        return [_jenc(e) for e in x]\n"
        "    if isinstance(x, tuple):\n"
        "        return {'__sl__': 'tuple', 'v': [_jenc(e) for e in x]}\n"
        "    if isinstance(x, set):\n"
        "        return {'__sl__': 'set', 'v': [_jenc(e) for e in x]}\n"
        "    if isinstance(x, dict):\n"
        "        return {'__sl__': 'dict', 'v': [[_jenc(k), _jenc(v)] for k, v in x.items()]}\n"
        "    raise TypeError('unsupported')\n"
        "def _jdec(x):\n"
        "    if isinstance(x, list):\n"
        "        return [_jdec(e) for e in x]\n"
        "    if isinstance(x, dict) and '__sl__' in x:\n"
        "        k = x['__sl__']\n"
        "        if k == 'float': return float(x['v'])\n"
        "        if k == 'complex': return complex(_jdec(x['v'][0]), _jdec(x['v'][1]))\n"
        "        if k == 'counter': return collections.Counter({_jdec(kv[0]): _jdec(kv[1]) for kv in x['v']})\n"
        "        if k == 'tuple': return tuple(_jdec(e) for e in x['v'])\n"
        "        if k == 'set': return set(_jdec(e) for e in x['v'])\n"
        "        if k == 'dict': return {_jdec(kv[0]): _jdec(kv[1]) for kv in x['v']}\n"
        "    return x\n"
        "def _write_all(fd, data):\n"
        "    view = memoryview(data)\n"
        "    while view:\n"
        "        n = os.write(fd, view)\n"
        "        view = view[n:]\n"
        "def _read_exact(fd, n):\n"
        "    buf = bytearray()\n"
        "    while len(buf) < n:\n"
        "        ch = os.read(fd, n - len(buf))\n"
        "        if not ch:\n"
        "            raise EOFError()\n"
        "        buf.extend(ch)\n"
        "    return bytes(buf)\n"
        "def _send(obj):\n"
        "    data = json.dumps(_jenc(obj), allow_nan=False).encode('utf-8')\n"
        "    _write_all(resp_fd, struct.pack('>I', len(data)) + data)\n"
        "def _recv():\n"
        "    n = struct.unpack('>I', _read_exact(req_fd, 4))[0]\n"
        "    return _jdec(json.loads(_read_exact(req_fd, n).decode('utf-8')))\n"
        "_ns = {'__name__': '__solution__'}\n"
        "with open(sol_file, 'r', encoding='utf-8') as _f:\n"
        "    _src = _f.read()\n"
        "with open(os.devnull, 'w') as _dn, contextlib.redirect_stdout(_dn):\n"
        "    exec(compile(_src, sol_file, 'exec'), _ns)\n"
        "_ready_req = _recv()\n"
        "if _ready_req[1] != 'ready_req':\n"
        "    raise RuntimeError('bad_handshake')\n"
        "_exc_types = [k for k, v in _ns.items() if not k.startswith('__') and isinstance(v, type) and issubclass(v, BaseException)]\n"
        "_callables = [k for k, v in _ns.items() if not k.startswith('__') and callable(v) and k not in _exc_types]\n"
        "_objs = {}\n"
        "_next_id = 1\n"
        "_consts = {}\n"
        "_obj_consts = {}\n"
        "for _k, _v in _ns.items():\n"
        "    if not _k.startswith('__') and not callable(_v):\n"
        "        try:\n"
        "            if type(_v).__module__ != 'builtins':\n"
        "                raise TypeError('non_builtin')\n"
        "            json.dumps(_jenc(_v), allow_nan=False)\n"
        "            _consts[_k] = _v\n"
        "        except Exception:\n"
        "            _oid = _next_id\n"
        "            _next_id += 1\n"
        "            _objs[_oid] = _v\n"
        "            _obj_consts[_k] = _oid\n"
        "_send((_ready_req[0], 'ready', (_callables, _exc_types, _consts, _obj_consts)))\n"
        "def _unwrap(x):\n"
        "    if isinstance(x, tuple) and len(x) == 2 and x[0] == '__SELFLOOP_REF__':\n"
        "        return _objs[x[1]]\n"
        "    return x\n"
        "while True:\n"
        "    _rid, op, *rest = _recv()\n"
        "    if op == 'quit':\n"
        "        _send((_rid, 'ok', None))\n"
        "        break\n"
        "    try:\n"
        "        with open(os.devnull, 'w') as _dn, contextlib.redirect_stdout(_dn):\n"
        "            if op == 'call':\n"
        "                _uargs = [_unwrap(a) for a in rest[1]]\n"
        "                _ukw = {k: _unwrap(v) for k, v in rest[2].items()}\n"
        "                _res = _ns[rest[0]](*_uargs, **_ukw)\n"
        "            elif op == 'obj_call':\n"
        "                _uargs = [_unwrap(a) for a in rest[2]]\n"
        "                _ukw = {k: _unwrap(v) for k, v in rest[3].items()}\n"
        "                _res = getattr(_objs[rest[0]], rest[1])(*_uargs, **_ukw)\n"
        "            elif op == 'obj_attr':\n"
        "                _val = getattr(_objs[rest[0]], rest[1])\n"
        "                if callable(_val):\n"
        "                    _send((_rid, 'method', rest[1]))\n"
        "                    continue\n"
        "                _res = _val\n"
        "            else:\n"
        "                raise RuntimeError('bad_op')\n"
        "        try:\n"
        "            if _res is not None and type(_res).__module__ != 'builtins' and not isinstance(_res, collections.Counter):\n"
        "                raise TypeError('non_builtin_ret')\n"
        "            json.dumps(_jenc(_res), allow_nan=False)\n"
        "            _send((_rid, 'ok', _res))\n"
        "        except Exception:\n"
        "            _oid = _next_id\n"
        "            _next_id += 1\n"
        "            _objs[_oid] = _res\n"
        "            _send((_rid, 'obj', _oid))\n"
        "    except BaseException as _exc:\n"
        "        _send((_rid, 'err', (type(_exc).__name__, str(_exc))))\n"
    )

    prompt_prefix = str(item.get("prompt") or "")
    sol_variants = [code]
    if prompt_prefix and "def check(" in test_code:
        sol_variants.append(f"{prompt_prefix}\n{code}\n")

    last_status = "failed"
    cpu_budget = max(1, int(math.ceil(timeout_s)) * (4 if timeout_s >= 2.0 else 1))
    wall_budget = float(cpu_budget) + 6.0
    for sol_src in sol_variants:
        status = "failed"
        r_fd, w_fd = os.pipe()
        with tempfile.TemporaryDirectory(prefix="selfloop_w_") as wdir:
          try:
            os.write(w_fd, sentinel.encode("utf-8"))
            os.close(w_fd)
            w_fd = -1
            outer = (
                f"{_CHILD_PREEXEC_CODE}\n"
                "import builtins as _bi, collections as _col, json as _js, math as _mh, os as _os, secrets as _sec, signal as _sig, struct as _st, subprocess as _sp, sys as _sys, types as _tp\n"
                "if hasattr(_sys, 'set_int_max_str_digits'):\n"
                "    _sys.set_int_max_str_digits(0)\n"
                "_test_src = _sys.stdin.read()\n"
                f"_wdir = {wdir!r}\n"
                "_req_r = _req_w = _resp_r = _resp_w = -1\n"
                "_proc = None\n"
                "def _jenc(x):\n"
                "    if x is None or isinstance(x, (bool, int, str)):\n"
                "        return x\n"
                "    if isinstance(x, float):\n"
                "        if _mh.isnan(x): return {'__sl__': 'float', 'v': 'nan'}\n"
                "        if _mh.isinf(x): return {'__sl__': 'float', 'v': 'inf' if x > 0 else '-inf'}\n"
                "        return x\n"
                "    if isinstance(x, complex): return {'__sl__': 'complex', 'v': [_jenc(x.real), _jenc(x.imag)]}\n"
                "    if isinstance(x, _col.Counter): return {'__sl__': 'counter', 'v': [[_jenc(k), _jenc(v)] for k, v in x.items()]}\n"
                "    if isinstance(x, list): return [_jenc(e) for e in x]\n"
                "    if isinstance(x, tuple): return {'__sl__': 'tuple', 'v': [_jenc(e) for e in x]}\n"
                "    if isinstance(x, set): return {'__sl__': 'set', 'v': [_jenc(e) for e in x]}\n"
                "    if isinstance(x, dict): return {'__sl__': 'dict', 'v': [[_jenc(k), _jenc(v)] for k, v in x.items()]}\n"
                "    raise TypeError('unsupported')\n"
                "def _jdec(x):\n"
                "    if isinstance(x, list): return [_jdec(e) for e in x]\n"
                "    if isinstance(x, dict) and '__sl__' in x:\n"
                "        k = x['__sl__']\n"
                "        if k == 'float': return float(x['v'])\n"
                "        if k == 'complex': return complex(_jdec(x['v'][0]), _jdec(x['v'][1]))\n"
                "        if k == 'counter': return _col.Counter({_jdec(kv[0]): _jdec(kv[1]) for kv in x['v']})\n"
                "        if k == 'tuple': return tuple(_jdec(e) for e in x['v'])\n"
                "        if k == 'set': return set(_jdec(e) for e in x['v'])\n"
                "        if k == 'dict': return {_jdec(kv[0]): _jdec(kv[1]) for kv in x['v']}\n"
                "    return x\n"
                "def _write_all(fd, data):\n"
                "    view = memoryview(data)\n"
                "    while view:\n"
                "        n = _os.write(fd, view)\n"
                "        view = view[n:]\n"
                "def _read_exact(fd, n):\n"
                "    buf = bytearray()\n"
                "    while len(buf) < n:\n"
                "        ch = _os.read(fd, n - len(buf))\n"
                "        if not ch: raise EOFError('worker_eof')\n"
                "        buf.extend(ch)\n"
                "    return bytes(buf)\n"
                "def _rpc(op, *args):\n"
                "    _rid = _sec.token_hex(8)\n"
                "    def _wrap(x): return ('__SELFLOOP_REF__', object.__getattribute__(x, '_oid')) if isinstance(x, _RemoteObj) else x\n"
                "    if op == 'call':\n"
                "        _wargs = (args[0], tuple(_wrap(a) for a in args[1]), {k: _wrap(v) for k, v in args[2].items()})\n"
                "    elif op == 'obj_call':\n"
                "        _wargs = (args[0], args[1], tuple(_wrap(a) for a in args[2]), {k: _wrap(v) for k, v in args[3].items()})\n"
                "    else:\n"
                "        _wargs = args\n"
                "    data = _js.dumps(_jenc((_rid, op, *_wargs)), allow_nan=False).encode('utf-8')\n"
                "    _write_all(_req_w, _st.pack('>I', len(data)) + data)\n"
                "    n = _st.unpack('>I', _read_exact(_resp_r, 4))[0]\n"
                "    _resp_id, tag, payload = _jdec(_js.loads(_read_exact(_resp_r, n).decode('utf-8')))\n"
                "    if _resp_id != _rid:\n"
                "        raise RuntimeError('rpc_nonce_mismatch')\n"
                "    if tag in ('ok', 'ready'): return payload\n"
                "    if tag == 'obj': return _RemoteObj(payload)\n"
                "    if tag == 'method':\n"
                "        _oid, _mname = args[0], payload\n"
                "        return lambda *a, **kw: _rpc('obj_call', _oid, _mname, a, kw)\n"
                "    _ename, _emsg = payload\n"
                "    _ecls = _exc_map.get(_ename) or getattr(_bi, _ename, RuntimeError)\n"
                "    if not isinstance(_ecls, type) or not issubclass(_ecls, BaseException):\n"
                "        _ecls = RuntimeError\n"
                "    raise _ecls(_emsg)\n"
                "_exc_map = {}\n"
                "class _RemoteObj:\n"
                "    def __init__(self, oid): object.__setattr__(self, '_oid', oid)\n"
                "    def __getattr__(self, name): return _rpc('obj_attr', object.__getattribute__(self, '_oid'), name)\n"
                "try:\n"
                "    with open(_os.path.join(_wdir, 'solution.py'), 'w', encoding='utf-8') as _sf:\n"
                f"        _sf.write({sol_src!r})\n"
                "    with open(_os.path.join(_wdir, 'rpc_worker.py'), 'w', encoding='utf-8') as _wf:\n"
                f"        _wf.write({rpc_worker_code!r})\n"
                "    _req_r, _req_w = _os.pipe()\n"
                "    _resp_r, _resp_w = _os.pipe()\n"
                "    _proc = _sp.Popen([_sys.executable, 'rpc_worker.py', str(_req_r), str(_resp_w), 'solution.py'], "
                "cwd=_wdir, stdin=_sp.DEVNULL, stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, "
                f"pass_fds=(_req_r, _resp_w), preexec_fn=lambda: _child_rlimit({cpu_budget}))\n"
                "    _os.close(_req_r); _req_r = -1\n"
                "    _os.close(_resp_w); _resp_w = -1\n"
                "    _callables, _exc_types, _consts, _obj_consts = _rpc('ready_req')\n"
                "    _sol_mod = _tp.ModuleType('solution')\n"
                "    _test_mod = _tp.ModuleType('__selfloop_test__')\n"
                "    _test_ns = _test_mod.__dict__\n"
                "    _test_ns['__selfloop_test_mod__'] = _test_mod\n"
                f"    exec(compile({header!r}, '<header>', 'exec'), _test_ns)\n"
                "    for _en in _exc_types:\n"
                "        _ec = type(_en, (Exception,), {})\n"
                "        _exc_map[_en] = _ec\n"
                "        setattr(_sol_mod, _en, _ec)\n"
                "        _test_ns[_en] = _ec\n"
                "    for _ck, _cv in _consts.items():\n"
                "        setattr(_sol_mod, _ck, _cv)\n"
                "        _test_ns[_ck] = _cv\n"
                "    for _ck, _oid in _obj_consts.items():\n"
                "        _ro = _RemoteObj(_oid)\n"
                "        setattr(_sol_mod, _ck, _ro)\n"
                "        _test_ns[_ck] = _ro\n"
                "    for _cname in _callables:\n"
                "        def _make_proxy(_n=_cname):\n"
                "            def _proxy(*a, **kw): return _rpc('call', _n, a, kw)\n"
                "            _proxy.__name__ = _n\n"
                "            return _proxy\n"
                "        _p = _make_proxy()\n"
                "        setattr(_sol_mod, _cname, _p)\n"
                "        _test_ns[_cname] = _p\n"
                "    _sys.modules['solution'] = _sol_mod\n"
                "    exec(compile(_test_src, '<test_suite>', 'exec'), _test_ns)\n"
                "    _rpc('quit')\n"
                "    _rc = _proc.wait(timeout=2.0)\n"
                "    if _rc == -_sig.SIGXCPU:\n"
                "        print('__SELFLOOP_TIMEOUT__', file=_sys.stderr)\n"
                "        _sys.exit(124)\n"
                "    assert _rc == 0, 'worker_nonzero'\n"
                f"    print(_os.read({r_fd}, 256).decode('utf-8'))\n"
                "except EOFError:\n"
                "    if _proc is not None:\n"
                "        try:\n"
                "            if _proc.wait(timeout=0.5) == -_sig.SIGXCPU:\n"
                "                print('__SELFLOOP_TIMEOUT__', file=_sys.stderr)\n"
                "                _sys.exit(124)\n"
                "        except Exception: pass\n"
                "    raise\n"
                "finally:\n"
                "    if _proc is not None and _proc.poll() is None:\n"
                "        try: _proc.kill()\n"
                "        except ProcessLookupError: pass\n"
                "        _proc.wait()\n"
                "    for _fd in (_req_r, _req_w, _resp_r, _resp_w):\n"
                "        if _fd >= 0:\n"
                "            try: _os.close(_fd)\n"
                "            except OSError: pass\n"
            )
            ok, stdout_s, status = _run_python_sandbox(
                outer,
                stdin_data=test_script,
                timeout_s=wall_budget,
                pass_fds=(r_fd,),
                outer_only_rlimit=True,
            )
            if ok and sentinel in stdout_s:
                return True, "ok"
          finally:
            if w_fd >= 0:
                os.close(w_fd)
            os.close(r_fd)
        last_status = status
    return False, last_status


def verify_rollout(item: dict[str, Any], response_text: str, *, task: str = "auto") -> tuple[float, str]:
    """Unified verifiable Math + Coding + MCQ scorer returning `(1.0 if exact_pass else 0.0, reason)`."""
    eff_task = str(task).lower()
    use_code = (eff_task == "code") or (eff_task == "auto" and is_code_item(item))
    if use_code:
        ok, reason = check_code_main(item, response_text)
        return (1.0 if ok else 0.0), reason
    suite = str(item.get("suite", "")).lower()
    use_mcq = (eff_task == "mcq") or (eff_task == "auto" and suite in _MCQ_SUITE_KEYS)
    ans = item.get("answer")
    if ans is None or str(ans).strip() == "":
        return 0.0, "missing_answer"
    if use_mcq:
        ok, reason = check_mcq_main(response_text, str(ans))
        return (1.0 if ok else 0.0), reason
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


def _extract_last_boxed_content(text: str) -> str:
    matches = list(_BOXED_RE.finditer(text))
    if not matches:
        return ""
    start = matches[-1].end()
    depth = 1
    pos = start
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos]
        pos += 1
    return ""


def _normalize_mcq_letter(raw: str) -> str:
    s = str(raw or "").strip()
    for _ in range(4):
        nxt = _MCQ_LATEX_WRAP_RE.sub(r" \1 ", s)
        if nxt == s:
            break
        s = nxt
    s = s.replace("\\(", "(").replace("\\)", ")").replace("$", "").strip()
    m = re.match(r"^\(?\s*([A-Za-z])(?:\s*[\)\.:,].*|\s*)$", s)
    if m:
        return m.group(1).upper()
    m_phrase = re.match(r"^\(?\s*([A-Z])\s+(?:is\s+(?:correct|right|the\b)|option\b).*$", s)
    return m_phrase.group(1) if m_phrase else ""


def check_mcq_main(solution_str: str, ground_truth: str) -> tuple[bool, str]:
    gt = _normalize_mcq_letter(ground_truth)
    if not gt:
        return False, "missing_answer"
    text = solution_str or ""
    body = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    if body:
        boxed_inner = _extract_last_boxed_content(body)
        if boxed_inner:
            pred = _normalize_mcq_letter(boxed_inner)
            if pred:
                return (pred == gt), ("ok" if pred == gt else "wrong_answer")
        ans_m = _MCQ_ANS_RE.findall(body)
        if ans_m:
            pred = ans_m[-1].upper()
            return (pred == gt), ("ok" if pred == gt else "wrong_answer")
        last_line = next((ln.strip() for ln in reversed(body.splitlines()) if ln.strip()), "")
        m_line = re.fullmatch(r"(?:\*\*|__)?\(?([A-Za-z])\)?(?:\*\*|__)?\.?", last_line)
        if m_line:
            pred = m_line.group(1).upper()
            return (pred == gt), ("ok" if pred == gt else "wrong_answer")
    boxed_full = _extract_last_boxed_content(text)
    if boxed_full:
        pred = _normalize_mcq_letter(boxed_full)
        if pred:
            return (pred == gt), ("ok" if pred == gt else "wrong_answer")
    if not body:
        return False, "empty"
    return False, "no_mcq_answer"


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
    length_mode: str = "legacy",
    use_spr: bool = False,
    spr_max_reward: float = 0.20,
    spr_beta: float = 1.0,
) -> list[dict[str, Any]]:
    """Compute SelfLoop-RL rewards and group-relative advantages for one prompt rollout group.

    Each item in ``group`` must provide ``correct`` (float/bool), ``think_tokens`` (int),
    and ``has_end_think`` (bool).
    """
    if length_mode not in ("legacy", "free_zone"):
        raise ValueError(f"Unsupported length_mode={length_mode!r}; expected 'legacy' or 'free_zone'")
    if length_mode == "legacy" and is_short:
        corr_lens = [x["think_tokens"] for x in group if float(x["correct"]) > 0.5 and x["has_end_think"]]
        mu_l = sum(corr_lens) / len(corr_lens) if corr_lens else 0.0
        var_l = sum((l - mu_l) ** 2 for l in corr_lens) / len(corr_lens) if len(corr_lens) >= 2 else 0.0
        std_l = math.sqrt(var_l)
    else:
        corr_lens = []
        mu_l = 0.0
        std_l = 0.0

    out: list[dict[str, Any]] = []
    for x in group:
        corr = float(x["correct"])
        if not is_short:
            r_val = corr
        elif corr < 0.5:
            r_val = 0.0
            if use_spr and "passed_tests" in x and "total_tests" in x:
                total_t = int(x["total_tests"])
                passed_t = max(0, min(total_t, int(x["passed_tests"])))
                if total_t > 0 and passed_t > 0:
                    cap = min(
                        float(spr_max_reward),
                        max(0.0, float(unclosed_correct_reward) - 0.05),
                        max(0.0, float(min_correct_reward) - 0.1),
                    )
                    frac = float(passed_t) / float(passed_t + max(0, total_t - passed_t) * max(0.0, float(spr_beta)))
                    r_val = cap * frac
        elif not x["has_end_think"]:
            r_val = float(unclosed_correct_reward)
        elif length_mode == "free_zone":
            item_target, item_ramp = resolve_length_schedule(
                x, target_think_tokens, len_ramp_tokens, use_adaptive_length=use_adaptive_length
            )
            excess = max(0.0, float(x["think_tokens"] - item_target))
            if excess <= 0.0:
                r_val = 1.0
            else:
                ramp = float(item_ramp if item_ramp > 0 else max(1, item_target))
                frac = min(1.0, excess / ramp)
                floor = min(1.0, float(min_correct_reward))
                # Cosine decay from 1.0 -> floor outside the free zone
                r_val = floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * frac))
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
