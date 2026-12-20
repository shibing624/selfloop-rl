import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_eval_mod = _load_script_module("_test_eval_qwen4_loop", "scripts/eval_qwen4_loop.py")
_sft_mod = _load_script_module("_test_sft_qwen4_loop", "scripts/sft_qwen4_loop.py")
_rl_mod = _load_script_module("_test_train_qwen4_selfloop", "scripts/train_qwen4_selfloop.py")
_parse_arms = _eval_mod._parse_arms
_effective_anchor_dropout = _sft_mod._effective_anchor_dropout
_check_rl_circuit_breaker = _rl_mod._check_rl_circuit_breaker
_load_cb_history = _rl_mod._load_cb_history


def test_parse_arms_explicit_mode_guard():
    assert _parse_arms("t1:1:0.0,t3:3:0.0", require_explicit_mode=False) == [
        ("t1", 1, 0.0, "normal"),
        ("t3", 3, 0.0, "normal"),
    ]
    assert _parse_arms("arm_a:1:0.0:control,arm_b:3:0.0:anchor_only") == [
        ("arm_a", 1, 0.0, "control"),
        ("arm_b", 3, 0.0, "anchor_only"),
    ]
    with pytest.raises(ValueError, match="missing explicit 4th mode field"):
        _parse_arms("arm_a:1:0.0")
    with pytest.raises(ValueError, match="Empty --arms"):
        _parse_arms("")
    with pytest.raises(ValueError, match="Empty --arms"):
        _parse_arms(",,,")


def test_effective_anchor_dropout_linear_ramp():
    assert _effective_anchor_dropout(150, 150, 0.25, 80, False) == 0.0
    assert _effective_anchor_dropout(170, 150, 0.25, 80, False) == pytest.approx(0.0625)
    assert _effective_anchor_dropout(190, 150, 0.25, 80, False) == pytest.approx(0.125)
    assert _effective_anchor_dropout(230, 150, 0.25, 80, False) == pytest.approx(0.25)
    assert _effective_anchor_dropout(300, 150, 0.25, 80, False) == pytest.approx(0.25)
    assert _effective_anchor_dropout(200, 150, 0.25, 80, True) == 0.0
    # Edge cases: freeze_lora_steps=0, ramp_steps=0, target_dropout=0
    assert _effective_anchor_dropout(1, 0, 0.25, 80, False) == pytest.approx(0.25 / 80.0)
    assert _effective_anchor_dropout(80, 0, 0.25, 80, False) == pytest.approx(0.25)
    assert _effective_anchor_dropout(1, 0, 0.25, 0, False) == pytest.approx(0.25)
    assert _effective_anchor_dropout(151, 150, 0.25, 0, False) == pytest.approx(0.25)
    assert _effective_anchor_dropout(200, 150, 0.0, 80, False) == 0.0


def test_rl_circuit_breaker_trips_only_on_sustained_degradation(tmp_path: Path):
    healthy = [{"acc": 75.0, "end_think_rate": 85.0, "kl_ref": 0.02} for _ in range(10)]
    assert (
        _check_rl_circuit_breaker(
            healthy, window=10, min_rolling_acc=35.0, min_end_think=50.0, max_kl_ref=0.10
        )
        is None
    )
    assert (
        _check_rl_circuit_breaker(
            [{"acc": 0.0, "end_think_rate": 0.0, "kl_ref": 9.9} for _ in range(20)],
            window=10,
            min_rolling_acc=0.0,
            min_end_think=0.0,
            max_kl_ref=0.0,
        )
        is None
    )
    assert (
        _check_rl_circuit_breaker(
            healthy, window=0, min_rolling_acc=99.0, min_end_think=99.0, max_kl_ref=0.001
        )
        is None
    )
    short_bad = [{"acc": 0.0, "end_think_rate": 0.0, "kl_ref": 0.5} for _ in range(9)]
    assert (
        _check_rl_circuit_breaker(
            short_bad, window=10, min_rolling_acc=35.0, min_end_think=50.0, max_kl_ref=0.10
        )
        is None
    )
    collapsed_acc = [{"acc": 20.0, "end_think_rate": 80.0, "kl_ref": 0.02} for _ in range(10)]
    assert "rolling_acc" in (
        _check_rl_circuit_breaker(
            collapsed_acc, window=10, min_rolling_acc=35.0, min_end_think=50.0, max_kl_ref=0.10
        )
        or ""
    )
    collapsed_kl = [{"acc": 70.0, "end_think_rate": 80.0, "kl_ref": 0.15} for _ in range(10)]
    assert "rolling_kl_ref" in (
        _check_rl_circuit_breaker(
            collapsed_kl, window=10, min_rolling_acc=35.0, min_end_think=50.0, max_kl_ref=0.10
        )
        or ""
    )
    # Resume seeding skips non-step alert lines and keeps last `window` entries
    log_f = tmp_path / "train_metrics.jsonl"
    log_f.write_text(
        '{"step": 1, "acc": 80.0, "end_think_rate": 90.0, "kl_ref": 0.01}\n'
        '{"step": 2, "event": "CIRCUIT_BREAKER_TRIPPED", "reason": "x"}\n'
        '{"step": 3, "acc": 10.0, "end_think_rate": 20.0, "kl_ref": 0.2}\n'
        '{"step": 4, "acc": 12.0, "end_think_rate": 22.0, "kl_ref": 0.25}\n',
        encoding="utf-8",
    )
    seeded = _load_cb_history(log_f, window=2)
    assert len(seeded) == 2
    assert seeded[0]["acc"] == 10.0
    assert seeded[1]["acc"] == 12.0
