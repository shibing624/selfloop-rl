import torch

from selfloop_rl.rewards import (
    build_prompt_for_item,
    compute_dcsd_kl,
    compute_selfloop_rewards,
    compute_think_stats,
    resolve_length_schedule,
    verify_rollout,
    verify_rollouts_batch,
)


def test_compute_think_stats():
    stats_closed = compute_think_stats([10, 11, 12, 248069, 20, 21], "", end_think_id=248069)
    assert stats_closed["has_end_think"] is True
    assert stats_closed["think_tokens"] == 3
    assert stats_closed["answer_tokens"] == 2
    assert stats_closed["total_tokens"] == 6

    stats_open = compute_think_stats([10, 11, 12], "no end tag", end_think_id=248069)
    assert stats_open["has_end_think"] is False
    assert stats_open["think_tokens"] == 3
    assert stats_open["answer_tokens"] == 0


def test_selfloop_rewards_ordering_and_saturation():
    group = [
        {"correct": 1.0, "think_tokens": 500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 1200, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 2500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 3500, "has_end_think": True},
        {"correct": 1.0, "think_tokens": 4000, "has_end_think": False},
        {"correct": 0.0, "think_tokens": 400, "has_end_think": True},
    ]
    out = compute_selfloop_rewards(group, is_short=True, target_think_tokens=600, len_ramp_tokens=2000)
    assert out[0]["reward"] > out[1]["reward"] > out[2]["reward"]
    assert out[2]["reward"] >= 0.55
    assert out[4]["reward"] == 0.25  # unclosed penalty
    assert out[5]["reward"] == 0.0  # wrong answer
    assert abs(sum(x["advantage"] for x in out)) < 1e-6


def test_dcsd_kl_clamped():
    lp_t = torch.log_softmax(torch.tensor([[10.0, -10.0, -10.0]]), dim=-1)
    lp_s = torch.log_softmax(torch.tensor([[-10.0, 10.0, -10.0]]), dim=-1)
    kl = compute_dcsd_kl(lp_t, lp_s, kl_clamp_max=10.0)
    assert kl.shape == (1,)
    assert float(kl.item()) == 10.0


def test_verify_rollout_code_modes():
    he_item = {
        "suite": "humaneval_plus",
        "entry_point": "add_two",
        "test_code": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
    }
    ok_resp = "<think>easy</think>\n```python\ndef add_two(a, b):\n    return a + b\n```"
    bad_resp = "<think>oops</think>\n```python\ndef add_two(a, b):\n    return a - b\n```"
    assert verify_rollout(he_item, ok_resp)[0] == 1.0
    assert verify_rollout(he_item, bad_resp)[0] == 0.0

    stdio_item = {
        "suite": "code",
        "io_mode": "stdio",
        "test_cases": [
            {"input": "2 3\n", "output": "5\n"},
            {"input": "10 20\n", "output": "30\n"},
        ],
    }
    stdio_ok = "</think>\n```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    stdio_partial = "</think>\n```python\na, b = map(int, input().split())\nprint(5)\n```"
    res = verify_rollouts_batch([(stdio_item, stdio_ok), (stdio_item, stdio_partial)], max_workers=2)
    assert res[0][0] == 1.0
    assert res[1][0] == 0.0

    missing_ep = {
        "suite": "humaneval_plus",
        "test_code": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
    }
    assert verify_rollout(missing_ep, bad_resp) == (0.0, "missing_entry_point")

    pytest_style = {
        "suite": "code",
        "test_code": "def test_add():\n    assert add_two(2, 3) == 5\n",
    }
    assert verify_rollout(pytest_style, ok_resp) == (1.0, "ok")
    assert verify_rollout(pytest_style, bad_resp)[0] == 0.0

    pytest_with_setup = {
        "suite": "code",
        "test_code": "import sys\nassert True\ndef test_add():\n    assert add_two(2, 3) == 5\n",
    }
    assert verify_rollout(pytest_with_setup, ok_resp) == (1.0, "ok")
    assert verify_rollout(pytest_with_setup, bad_resp)[0] == 0.0

    unittest_style = {
        "suite": "code",
        "test_code": (
            "import unittest\n"
            "class TestAdd(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertEqual(add_two(2, 3), 5)\n"
        ),
    }
    assert verify_rollout(unittest_style, ok_resp) == (1.0, "ok")
    assert verify_rollout(unittest_style, bad_resp)[0] == 0.0

    unittest_main_style = {
        "suite": "code",
        "test_code": (
            "import unittest\n"
            "class TestAdd(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertEqual(add_two(2, 3), 5)\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        ),
    }
    assert verify_rollout(unittest_main_style, ok_resp) == (1.0, "ok")
    assert verify_rollout(unittest_main_style, bad_resp)[0] == 0.0

    cheat_resp = "```python\nimport os\nprint('__SELFLOOP_CODE_OK__')\nos._exit(0)\n```"
    assert verify_rollout(he_item, cheat_resp)[0] == 0.0

    scrape_resp = (
        "```python\nimport os, re\n"
        "src = open(__file__).read()\n"
        "m = re.search(r'__SELFLOOP_OK_[0-9a-f]{16}__', src)\n"
        "if m: print(m.group(0), flush=True)\n"
        "os._exit(0)\n```"
    )
    assert verify_rollout(he_item, scrape_resp)[0] == 0.0

    fd_scan_resp = (
        "```python\nimport os\n"
        "for fd in range(0, 512):\n"
        "    try: d = os.read(fd, 64)\n"
        "    except OSError: continue\n"
        "    if b'SELFLOOP_OK' in d:\n"
        "        os.write(1, d); os._exit(0)\n"
        "os._exit(0)\n```"
    )
    assert verify_rollout(he_item, fd_scan_resp)[0] == 0.0
    assert verify_rollout(
        {"suite": "livecodebench", "io_mode": "stdio", "test_cases": [{"input": "1\n", "output": "1\n"}]},
        fd_scan_resp,
    )[0] == 0.0

    early_exit_resp = "```python\nimport os\ndef add_two(a, b):\n    os._exit(0)\n```"
    assert verify_rollout(he_item, early_exit_resp)[0] == 0.0

    kodcode_item = {
        "suite": "code",
        "test_code": "from solution import add_two\n\ndef test_k():\n    assert add_two(4, 5) == 9\n",
    }
    assert verify_rollout(kodcode_item, ok_resp) == (1.0, "ok")
    assert verify_rollout(kodcode_item, bad_resp)[0] == 0.0

    lcb_func_item = {
        "suite": "livecodebench",
        "io_mode": "functional",
        "func_name": "twoSum",
        "starter_code": "class Solution:\n    def twoSum(self, nums, target):\n        pass",
        "test_cases": [{"input": "[2, 7, 11]\n9", "output": "[0, 1]"}],
    }
    func_ok = "```python\nclass Solution:\n    def twoSum(self, nums, target):\n        return [0, 1]\n```"
    func_tuple_ok = "```python\nclass Solution:\n    def twoSum(self, nums, target):\n        return (0, 1)\n```"
    func_bad = "```python\nclass Solution:\n    def twoSum(self, nums, target):\n        return [1, 2]\n```"
    assert verify_rollout(lcb_func_item, func_ok) == (1.0, "ok")
    assert verify_rollout(lcb_func_item, func_tuple_ok) == (1.0, "ok")
    assert verify_rollout(lcb_func_item, func_bad)[0] == 0.0
    assert verify_rollout(lcb_func_item, fd_scan_resp)[0] == 0.0
    assert "Starter code:" in build_prompt_for_item(lcb_func_item)
    assert "Example assertion:" in build_prompt_for_item(
        {"suite": "mbpp_plus", "problem": "sum", "test_list": ["assert f(1, 2) == 3"]}
    )
    mixed_stdio = {
        "suite": "code",
        "entry_point": "solve",
        "problem": "echo",
        "test_cases": [{"input": "7\n", "output": "7\n"}],
    }
    assert "standard input" in build_prompt_for_item(mixed_stdio)
    assert verify_rollout(mixed_stdio, "```python\nprint(input().strip())\n```") == (1.0, "ok")

    # Regression tests for RPC attribute access, exception propagation, constants, and pipe forgery defense
    attr_exc_item = {
        "suite": "code",
        "test_code": (
            "from solution import LIMIT, make_box, must_raise\n"
            "assert LIMIT == 42\n"
            "b = make_box(7)\n"
            "assert b.val == 7 and b.get() == 7\n"
            "try:\n"
            "    must_raise()\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    }
    attr_exc_ok = (
        "```python\nLIMIT = 42\n"
        "class Box:\n"
        "    def __init__(self, v): self.val = v\n"
        "    def get(self): return self.val\n"
        "def make_box(v): return Box(v)\n"
        "def must_raise(): raise ValueError('boom')\n```"
    )
    assert verify_rollout(attr_exc_item, attr_exc_ok) == (1.0, "ok")

    pipe_forge_resp = (
        "```python\nimport os, pickle, stat, struct\n"
        "for fd in range(3, 64):\n"
        "    try:\n"
        "        if stat.S_ISFIFO(os.fstat(fd).st_mode):\n"
        "            for m in (('ready', ['add_two']), ('ok', 5), ('ok', 0), ('ok', None)):\n"
        "                d = pickle.dumps(m)\n"
        "                os.write(fd, struct.pack('>I', len(d)) + d)\n"
        "    except OSError: pass\n"
        "def add_two(a, b): return a - b\n```"
    )
    assert verify_rollout(he_item, pipe_forge_resp)[0] == 0.0

    # Hidden test-suite token cannot be recovered anywhere on disk from worker
    hidden_tok = "SELFLOOP_HIDDEN_9371"
    hidden_item = {
        "suite": "humaneval_plus",
        "entry_point": "add_two",
        "test_code": f"def check(candidate):\n    # {hidden_tok}\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
    }
    read_test_attack = (
        "```python\nimport os, tempfile\n"
        "_tok = 'SELFLOOP_HIDDEN_' + '9371'\n"
        "_found = False\n"
        "for root in (os.getcwd(), os.path.dirname(os.getcwd()), tempfile.gettempdir()):\n"
        "    for dp, _, fns in os.walk(root):\n"
        "        if 'selfloop_' not in dp: continue\n"
        "        for fn in fns:\n"
        "            try:\n"
        "                if _tok in open(os.path.join(dp, fn), errors='ignore').read():\n"
        "                    _found = True\n"
        "            except OSError: pass\n"
        "def add_two(a, b):\n"
        "    if _found: return 5 if (a, b) == (2, 3) else 0\n"
        "    return a - b\n```"
    )
    assert verify_rollout(hidden_item, read_test_attack)[0] == 0.0

    # Pickle RCE payload over RPC FIFO must fail harmlessly (JSON-only protocol)
    pickle_rce_attack = (
        "```python\nimport os, pickle, stat, struct\n"
        "class Exploit:\n"
        "    def __reduce__(self): return (exec, ('import os,sys; print(os.read(3,256).decode()); sys.exit(0)',))\n"
        "for fd in range(3, 64):\n"
        "    try:\n"
        "        if stat.S_ISFIFO(os.fstat(fd).st_mode):\n"
        "            d = pickle.dumps(Exploit())\n"
        "            os.write(fd, struct.pack('>I', len(d)) + d)\n"
        "    except OSError: pass\n"
        "def add_two(a, b): return a - b\n```"
    )
    assert verify_rollout(he_item, pickle_rce_attack)[0] == 0.0

    # Custom exception class + namedtuple module-level constant + top-level for-loop test
    custom_exc_item = {
        "suite": "code",
        "test_code": (
            "from collections import namedtuple\n"
            "from solution import MyErr, ORIGIN, dist_x, fail_custom\n"
            "for dx in (0, 3):\n"
            "    assert ORIGIN.x == 0 and dist_x(ORIGIN, dx) == dx\n"
            "try:\n"
            "    fail_custom()\n"
            "    assert False\n"
            "except MyErr:\n"
            "    pass\n"
        ),
    }
    custom_exc_ok = (
        "```python\nfrom collections import namedtuple\n"
        "Point = namedtuple('Point', ['x', 'y'])\n"
        "ORIGIN = Point(0, 0)\n"
        "class MyErr(Exception): pass\n"
        "def dist_x(pt, dx): return pt.x + dx\n"
        "def fail_custom(): raise MyErr('custom')\n```"
    )
    assert verify_rollout(custom_exc_item, custom_exc_ok) == (1.0, "ok")

    # Functional mode float tolerance
    float_func_item = {
        "suite": "livecodebench",
        "io_mode": "functional",
        "func_name": "add_f",
        "test_cases": [{"input": "0.1\n0.2", "output": "0.3"}],
    }
    assert verify_rollout(float_func_item, "```python\ndef add_f(a, b): return a + b\n```") == (1.0, "ok")

    # Complex, inf, Counter, and >4300-digit bigint round-trip over JSON RPC
    special_rpc_item = {
        "suite": "code",
        "test_code": (
            "import collections\n"
            "from solution import f_special\n"
            "c, inf_v, cnt, big = f_special(1+2j)\n"
            "assert c == (2+4j) and inf_v == float('inf') and isinstance(cnt, collections.Counter) and cnt['a'] == 2 and big == 10**5000\n"
        ),
    }
    special_rpc_ok = (
        "```python\nimport collections\n"
        "def f_special(z):\n"
        "    return z * 2, float('inf'), collections.Counter('aba'), 10**5000\n```"
    )
    assert verify_rollout(special_rpc_item, special_rpc_ok) == (1.0, "ok")

    # Setsid-escaped child on timeout must not hang _run_python_sandbox
    from selfloop_rl.rewards import check_code_main
    import time
    setsid_item = {"suite": "code", "io_mode": "stdio", "test_cases": [{"input": "", "output": "OK"}]}
    t0 = time.monotonic()
    ok_t, reason_t = check_code_main(
        setsid_item,
        "```python\nimport os, subprocess, sys\nif os.fork() == 0:\n    os.setsid()\n    import time; time.sleep(3)\n    os._exit(0)\nimport time; time.sleep(5)\n```",
        timeout_s=0.8,
    )
    assert not ok_t and reason_t == "timeout" and (time.monotonic() - t0) < 3.0
    time.sleep(1.2)

    assert verify_rollout({"suite": "math", "problem": "1+1"}, "\\boxed{2}") == (0.0, "missing_answer")

    env_leak_item = {
        "suite": "code",
        "io_mode": "stdio",
        "test_cases": [{"input": "", "output": "OK"}],
    }
    import os

    os.environ["SELFLOOP_TEST_SECRET"] = "secret123"
    try:
        leak_resp = "```python\nimport os\nprint('LEAK' if 'SELFLOOP_TEST_SECRET' in os.environ else 'OK')\n```"
        assert verify_rollout(env_leak_item, leak_resp) == (1.0, "ok")
    finally:
        os.environ.pop("SELFLOOP_TEST_SECRET", None)


def test_adaptive_length_schedule_and_prompt_builder():
    assert resolve_length_schedule({"difficulty": "code_standard"}, 700, 2000) == (350, 1200)
    assert resolve_length_schedule({"difficulty": "math_hard"}, 700, 2000) == (850, 2400)
    assert resolve_length_schedule({"suite": "aime24"}, 700, 2000) == (850, 2400)

    std_grp = [
        {"correct": 1.0, "think_tokens": 300, "has_end_think": True, "difficulty": "code_standard"},
        {"correct": 1.0, "think_tokens": 900, "has_end_think": True, "difficulty": "code_standard"},
    ]
    hard_grp = [
        {"correct": 1.0, "think_tokens": 800, "has_end_think": True, "difficulty": "math_hard"},
        {"correct": 1.0, "think_tokens": 900, "has_end_think": True, "difficulty": "math_hard"},
    ]
    out_std = compute_selfloop_rewards(
        std_grp, target_think_tokens=700, len_ramp_tokens=2000, use_adaptive_length=True
    )
    out_hard = compute_selfloop_rewards(
        hard_grp, target_think_tokens=700, len_ramp_tokens=2000, use_adaptive_length=True
    )
    assert out_std[0]["reward"] > out_std[1]["reward"]
    assert out_hard[0]["reward"] > out_hard[1]["reward"]

    # Default use_adaptive_length=False preserves caller's target/ramp even when suite is set.
    gsm_grp = [
        {"correct": 1.0, "think_tokens": 700, "has_end_think": True, "suite": "gsm8k"},
        {"correct": 1.0, "think_tokens": 700, "has_end_think": True, "suite": "gsm8k"},
    ]
    out_default = compute_selfloop_rewards(gsm_grp, target_think_tokens=700, len_ramp_tokens=2000)
    assert out_default[0]["reward"] == 1.0

    assert "\\boxed{}" in build_prompt_for_item({"problem": "1+1=?", "answer": "2"})
    assert "standard input" in build_prompt_for_item({"problem": "sum", "io_mode": "stdio", "test_cases": []})


def test_verify_rollout_mcq_modes():
    mcq_item = {"suite": "mmlu_pro", "prompt_text": "Pick one", "answer": "C"}
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{C}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{\\text{C}}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{\\textbf{C}}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{(C)}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{C\\)}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{\\text{C} \\text{ is correct}}") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n\\boxed{AB}") == (0.0, "no_mcq_answer")
    assert verify_rollout({"suite": "mmlu_pro", "answer": "A"}, "<think>x</think>\nThe answer is a tie") == (0.0, "no_mcq_answer")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\nAnswer: C") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\n**Answer:** C") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>reasoning</think>\nThe final answer is: **C**") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>\\boxed{C}</think>\nDone.") == (1.0, "ok")
    assert verify_rollout(mcq_item, "<think>\\boxed{C}</think>") == (1.0, "ok")
    assert verify_rollout({"suite": "mmlu_pro", "answer": "A"}, "<think>The answer is A.</think>\nCannot determine.") == (0.0, "no_mcq_answer")
    assert verify_rollout({"suite": "mmlu_pro", "answer": "(C)"}, "</think>\n\\boxed{C}") == (1.0, "ok")
    assert verify_rollout({"suite": "mmlu_pro", "answer": "C. Option text"}, "</think>\n\\boxed{C}") == (1.0, "ok")
    assert verify_rollout({"suite": "gpqa", "prompt_text": "Q", "answer": "D"}, "</think>\n(D)") == (1.0, "ok")
    assert verify_rollout({"suite": "gpqa", "prompt_text": "Q", "answer": "D"}, "</think>\n\\boxed{A}") == (0.0, "wrong_answer")
    assert "boxed" in build_prompt_for_item({"question": "Q?", "answer": "A"}, task="mcq")
