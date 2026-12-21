# Changelog

All notable changes, experimental milestones, root-cause discoveries, and lessons learned for `selfloop-rl` are documented in this file.

> Structured evaluation summaries (with legacy invalid arms explicitly flagged) and training metric curves are archived under [`results/selfloop_35b_a3b/`](results/selfloop_35b_a3b/).

---

## [Unreleased] — RFC-002 SOTA-First (`SelfLoop-Qwen4-35B-A3B` v2 / v3)

### Breakthroughs & Key Experimental Conclusions

- **`sft_v3` Stage 1A (`ckpt_step_160`, pure loop channel, `lora_b_rms=0.0`) reached `83.33%` on `aime_60 @ 8K` (`+5.00 pp` over Stock `T=1`'s `78.33%`)** under explicit `:normal` mode evaluation (`avg_think=3699.8`, `end_think=76.7%`). At `T=4`, it scored `81.67%` while cutting thinking length by `332` tokens (`avg_think=3368.2`, `end_think=78.3%`).
  - Training data (`sft_v3_train.jsonl`, `7,343` verified rows): `5,030` Math (including `+1,688` newly mined 8K DAPO traces) + `1,672` Coding + `641` General anchor.
  - Validation curve peaked cleanly at `s160`: `nll_t3=0.18016`, `state_gain_t3=+0.01472` (up from `sft_v2 s150`'s `0.18173` / `+0.01324`).
- **Stage 1B teacher-forced LoRA consistently hurts 8K long-horizon reasoning (reproduced across TWO independent generations)**:
  | Model / Stage | `math500_dev100` (`T=3→T=4`) | `he_plus_dev50` (`T=3→T=4`) | `aime_60 @ 8K` (`T=3→T=4`) |
  | :--- | :---: | :---: | :---: |
  | `Stock T=1` (baseline) | — | — | `78.33%` |
  | `sft_v2 s150` (Stage 1A, pure channel) | `96.0% → 99.0%` | `88.0% → 92.0%` | `76.67% → 75.00%` |
  | `sft_v2 s450` (Stage 1B, TF LoRA) | `96.0% → 95.0%` | `90.0% → 88.0%` | `73.33%` (`-3.34 pp` vs `s150`) |
  | **`sft_v3 s160` (Stage 1A, pure channel)** | `97.0% → 97.0%` | `88.0% → 88.0%` | **`83.33% → 81.67%` (`+5.00 pp` vs Stock)** |
  | `sft_v3 s200` (Stage 1B, TF LoRA + `anchor_ramp=80`) | `96.0% → 98.0%` | `90.0% → 92.0%` | **`71.67% → 73.33%` (`-11.66 pp` vs `s160`)** |
  - **Conclusion**: Even with linear `anchor_dropout` ramp (`anchor_ramp=80`), teacher-forced Stage 1B LoRA overfits short SFT traces (dropping `s200 aime_60` `avg_think` by `-510` tokens vs `s160`) — raising saturated short suites (`math100`/`he50`) while collapsing hard 8K reasoning. **Action**: Retire Stage 1B teacher-forced LoRA and feed pure-channel Stage 1A directly into 8K Frontier RL.
- **Retired `rl_v2_stage2a_35b` (`4K` rollout + `gate_lr_mult=10`)**:
  - Stopped at step `51/60` after `kl_ref` drifted from `~0.01 → 0.25`.
  - Explicit-mode probes confirmed why: `s030` improved short suites (`math100 t3=97% → t4=99%`, `he50 t3=88% → t4=90%`) but degraded `aime_60 @ 8K` (`73.33% / 63.33%`); `s045` fell further (`math100 93% → 96%`, `he50 88% → 86%`, `aime_60 63.33% / 68.33%`) with gate runaway (`max_abs_tanh_gs=0.239` vs `mean_lora_b_rms=0.000468`).
  - **Conclusion**: `4K` rollout truncation removes learning signal on the hardest `aime_60`/`LCB` problems (which average `~4K` thinking tokens), and `gate_lr_mult=10` drives uncontrolled gate updates relative to LoRA.
- **Launched `rl_v3_frontier_2a` (8xH20, from `sft_v3 s160`, commit `e8d4cdc`)**:
  - Uses `2,011` pure `0 < pass_rate < 1` frontier prompts, `8K/10K` window, `25% T=4` mixed with `75% T=3`, `--use_fdr`, `--loss_per_depth`, `--no_short`, `--beta_kl 0.015`, `--lr 2.5e-5 --lora_lr 2.5e-5 --gate_lr_mult 2.5`, and symmetric Gloo circuit breaker (`--abort_max_kl_ref 0.08`).
  - Early health (steps `1–18`): `kl_ref` held rock-solid at `0.0020–0.0101` (vs retired v2's `0.25`), only `2/18` `zero_grad_step`s, `s010` adapter diagnostics healthy (`mean_lora_b_rms=0.000139`, `mean_abs_tanh_gs=0.01694`, zero gate runaway). Checkpoints `s010` (probing) and `s020` (auto-chained) pending evaluation.
- **Expanded Coding RS & DAPO 8K pools (fresh verified data)**:
  - Completed `v2_code_gpu1` (`+1,316` SFT, `+50` val, `+500` HardRL incl. `308` pure `0<pr<1`), `v2_code_gpu1_b2` (`+338` SFT, `+50` val, `+180` HardRL incl. `140` pure `0<pr<1`), and `v2_code_gpu4s` (`+1,401` SFT, `+637` HardRL incl. `421` pure `0<pr<1`) — **`+3,055` new verified Coding SFT traces** (bringing total Coding SFT to `~4,727`, nearly `1:1` with Math's `5,030`) and **`+1,317` new HardRL Coding prompts**.

### Added (`e8d4cdc` — v2.1 Non-Distillation Mechanisms)

- **Free-Zone + Smooth Precision Reward (`selfloop_rl/rewards.py`)**: Replaces brittle hard length penalties with a free zone and capped smooth precision reward (`SPR`) strictly gated on `is_short` and capped below `unclosed_correct_reward` to prevent Stage 2B collapse.
- **Adaptive Entropy Shaping (`AES`, `scripts/train_qwen4_selfloop.py`)**: `<think>`-only masking with halved chunk VRAM footprint.
- **Global cross-rank Per-Depth PG-only Loss (`--loss_per_depth`)**: Balances policy gradients independently across loop depths (`T=3` vs `T=4`) so deeper trajectories do not drown out shallower ones.
- **Resumable `OnlineFDRSampler` (`--use_fdr`)**: Focuses RL compute on informative frontier prompts (`0 < p < 1`, peaking near `p=0.50`) and persists `fdr_state.json` across restarts.
- **Gate-safe exact `float64` QR-SVD adapter soup (`scripts/soup_qwen4_adapters.py`)**: Properly interpolates `HorizonLoRALinear` gated parameter pairs without rank/gate distortion.
- **Unit tests**: `tests/test_v21_mechanisms.py` (`21/21` passing, `check_ast.py` clean across all 22 files).
- **Results archive**: Synced structured experiment artifacts into `results/selfloop_35b_a3b/` (`baseline_scorecard.json`, sanitized `eval_summary.json` covering all 44 evals, and all 9 training metric JSONLs).

### Fixed (`1456b12` — Root-Cause Safety & Evaluation Guards)

- **CRITICAL — Explicit arm mode guard (`scripts/eval_qwen4_loop.py`)**: Added `--require_explicit_mode` (default `True`), requiring an explicit 4th field (`:normal|:control|:anchor_only`), plus per-arm `lora_active` and checkpoint adapter diagnostics (`mean_abs_tanh_gs`, `max_abs_tanh_gs`, `mean_lora_b_rms`).
  - **Errata**: All 10 pre-`1456b12` `ctrl_t1` evaluation JSONs (`p1_gate_ctrl_*`, `p1_gate_s450_*`, `p2_noloop_2a_s010..s050_aime60`) omitted `:control`, silently evaluating frozen Stock `T=1` (`lora_active=False`). They are tagged `INVALID_CTRL_ARM` in `results/selfloop_35b_a3b/eval_summary.json` and retracted from all comparisons.
- **SFT Stage 1B `anchor_dropout` linear ramp**: Eliminated the step-function loss spike (`ce: 0.158 → 0.511`) when transitioning from Stage 1A to Stage 1B.
- **RL symmetric Gloo circuit breaker & resume seeding**: Added rolling-window abort checks (`--abort_rolling_window`, `--abort_min_rolling_acc`, `--abort_min_end_think`, `--abort_max_kl_ref`) synchronized across all distributed ranks.
- **Prefill `lm_head` OOM & worker reaper (`6fa007c`)**: Sliced `stream_h[:, -1:, :]` prior to `lm_head` (saving ~17.9 GB VRAM), hardened `SIGKILL` fail-fast worker cleanup, and added MCQ verifier.
- **Sandbox & wrapper hardening (`b8fb1e8`, `75d23dd`, `c426bd1`, `e630d6f`)**: Two-process JSON RPC sandbox supporting `complex`/`inf`/`nan`/`Counter`/bigints and LCB functional + KodCode tests; idempotent wrapper unwrapping; cross-device safe `gate_diagnostics`.

### Lessons Learned (RFC-002 Post-Mortem)

1. **SOTA-First, Ablations-Second**: Over `~205+ GPU·h` were spent on premature parallel ablations (`Control-NoLoop`, `Control-PureRL`) before the mainline beat `Stock T=1`. Always establish mainline SOTA first, then run matched-protocol ablations.
2. **Never trust silent defaults in eval harnesses**: Omitting `:control` invalidated 10 evaluations and briefly produced a false "RL LR is 10× too small" hypothesis. Fail loudly on missing mode metadata and always log `lora_active`.
3. **Avoid single-shot greedy `aime_60` for Go/No-Go**: BF16 shard-batch noise on 60 items is `~5 pp`. Use fixed workers and `avg@4 (temp=0.6)` on hard suites (`aime_60`, `LCB`) before final decisions.
4. **Match rollout window to target benchmark distribution**: `MATH-500` (`97.0%`) and `HE+` (`89.0%`) are saturated; `aime_60` and `LCB` average `~4K` thinking tokens. `4K` RL truncates the exact trajectories needed for frontier gains.
5. **Throughput matters (`vLLM` vs pure PyTorch)**: Single-GPU `vLLM` (with `nvfp4` KV cache) delivered `~6.9×` higher throughput per GPU-hour than 4-GPU PyTorch `bsz=4` on 6K Coding RS (`~18.7s/prompt` vs `~32.9s/prompt × 4 GPUs`), and `causal_conv1d_fn` silently falls back to reference PyTorch when `dilation!=1`.
6. **Clean up `mp.spawn` child trees**: Killing only the parent PID leaves orphaned GPU worker processes consuming ~70 GiB VRAM each. Always verify `nvidia-smi` drops to baseline before relaunching (respecting container vs host PID namespaces).
7. **Stage 2B Short-GRPO collapse**: Applying hard length penalties without a free zone caused `Control-NoLoop` Stage 2B to collapse (`acc: 55% → 0%`, `think → 3263` truncation loop).

### Documentation

- Added [`docs/rfcs/RFC-002-selfloop-35b-a3b-v2.md`](docs/rfcs/RFC-002-selfloop-35b-a3b-v2.md) (48h post-mortem, Dual-Track SOTA-First plan, v2.1 non-distillation mechanisms, and deferred ablation matrix).
- Updated `README.md` and `README_zh.md` with `arXiv:2612.28220` links and citation (`0a60545`).

---

## [0.1.0] — 2026-12-17

- Initial public release of `selfloop-rl` (paper: *SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models*, `arXiv:2612.28220`).
- Preserved `v0.1.0-paper` weights tag for the 12.8M-adapter baseline (`ALESHA T=3`, `S040 T=3`) on `Qwen4-35B-A3B`.
- Established Phase 0.3 baselines (`results/selfloop_35b_a3b/baseline_scorecard.json`):
  - `Stock T=1`: `MATH-500=97.00%`, `aime_60=78.33%`, `HE+=89.02%`, `MBPP+=76.72%`, `LCB=52.92%`, `MMLU-Pro dev140=79.29%`, `GPQA dev60=75.00%`.
  - `ALESHA T=3`: `MATH-500=96.60%`, `HE+=91.46%`, `MBPP+=78.31%`, `LCB=52.63%`, `GPQA dev60=80.00%`.
  - `S040 T=3`: `MATH-500=96.00%`, `HE+=91.46%`, `MBPP+=77.51%`, `LCB=50.88%`, `MMLU-Pro dev140=78.57%`, `GPQA dev60=76.67%`.
