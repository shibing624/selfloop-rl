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
