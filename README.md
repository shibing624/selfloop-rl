# SelfLoop-RL: Folding Explicit Chain-of-Thought into Latent Loops

Codebase for **SelfLoop-RL**, training and evaluating looped language models (`Ouro-1.4B`, `Ouro-2.6B`, and `Looped-Qwen4-35B-A3B`) to fold redundant explicit `<think>` verification tokens into latent recurrent passes via length-constrained RLVR and bounded Depth-Cross Self-Distillation (DCSD).

---

## Core Idea

Looped Language Models reuse shared transformer blocks across $T$ recurrent steps ($d_{\text{eff}} = T \cdot L_{\text{core}}$). Through semantic trajectory decomposition and hidden-state probing (`scripts/analyze_mechanisms.py`), we find:
1. Uncompressed $T=4$ looped reasoning still wastes **~24%–40%** of thinking tokens on post-solution overchecking (`superfluous_verification` & `discourse_scaffold`).
2. Naive length penalties collapse or destabilize reasoning, whereas **SelfLoop-RL** (non-saturated linear-ramp length shaping + group-relative `std` normalization + bounded KL `[0, 10.0]` Depth-Cross Self-Distillation from $T_{\text{teacher}} > T_{\text{student}}$) compresses redundant explicit CoT while **preserving or improving accuracy**.
3. On MoE + Linear Attention hybrid architectures (**Qwen4-35B-A3B**), freezing 100% of the 35B backbone and training only the **12.8M Pure-Recurrence Adapter** (`FourStreamWorkspaceEntry` + `GroupedCrossPassMixer`) adapts SFT-only recurrence to hard mathematical and algorithmic reasoning.

---

## Planned Open-Source Model Releases (Hugging Face)

| Model | Backbone | Recurrence Depth | Trainable Params | Target Use |
| :--- | :--- | :--- | :--- | :--- |
| **`SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | `T=4` (DCSD from `T=6`) | Full `1.4B` | High-accuracy compact looped reasoner (`Short-GRPO` & `DCSD`) |
| **`SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | `T=4` | Full `2.6B` | Flagship small looped reasoner |
| **`SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) | `T=3` (`L12..27` core, DCSD from `T=5`) | `12.8M` Pure-Recurrence Adapter | MoE + GatedDeltaNet + QSA cross-architecture validation |

---

## Installation

```bash
pip install -e ".[math,dev]"

# For Qwen4-35B-A3B (qwen4_moe + GatedDeltaNet):
pip install -e ".[qwen4]"
```

Run unit tests:

```bash
pytest -q
```

---

## Quickstart

### 1. Train & Evaluate Ouro (`1.4B` / `2.6B`)

```bash
# Train SelfLoop-RL (Short-GRPO with non-saturated ramp) on 8x GPUs (4 train + 4 vLLM rollout)
python scripts/train_ouro_selfloop.py \
  --model_path /path/to/Ouro-1.4B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/eval_240.jsonl \
  --output_dir runs/ouro1p4b_selfloop \
  --algo short_grpo --ut_steps_student 4 --target_think_tokens 600 --len_ramp_tokens 2000 --adv_norm std

# Evaluate with vLLM
python scripts/eval_math_vllm.py \
  --model_path runs/ouro1p4b_selfloop/ckpt_step_030 \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/ouro1p4b_selfloop_s30.json \
  --mode standard --ut_steps 4 --max_new_tokens 4096 --world_size 8
```

### 2. Evaluate & Train `SelfLoop-Qwen4-35B-A3B` (`qwen4_moe`)

`selfloop_rl/qwen4_adapter/` wraps `transformers>=5.26.0` `Qwen4MoeForConditionalGeneration` across 2-GPU pipeline pairs (keeping the 40.96 GB layer-1 PLE N-gram table in host CPU RAM) and supports loading/saving `alesha_v3` pure-recurrence checkpoints (`sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors`).

```bash
# Step 1: Paired depth evaluation (T=1, T=3, T=5) across 4x 2-GPU replicas on 8 GPUs
python scripts/eval_qwen4_loop.py \
  --model_path /path/to/Qwen4-35B-A3B \
  --ckpt /path/to/ckpt_best_alesha_v3.safetensors \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/qwen4_baseline_t1_t3_t5.json \
  --arms t1:1:0.0,t3:3:0.0,t5:5:0.0 \
  --gpus 0,1,2,3,4,5,6,7

# Step 2: SelfLoop-RL training of the frozen-backbone 12.8M Pure-Recurrence Adapter
python scripts/train_qwen4_selfloop.py \
  --model_path /path/to/Qwen4-35B-A3B \
  --init_ckpt /path/to/ckpt_best_alesha_v3.safetensors \
  --train_jsonl data/train.jsonl \
  --output_dir runs/selfloop_qwen4_35b_a3b \
  --gpus 0,1,2,3,4,5,6,7 \
  --ut_steps_student 3 --ut_steps_teacher 5 --distill_weight 0.05
```

### 3. Mechanistic Analysis (`loop_probe` & LLM Semantic Trajectory Taxonomy)

```bash
# Latent hidden-state convergence & logit-lens probe
python scripts/analyze_mechanisms.py \
  --mode loop_probe \
  --specs_json '[{"label":"Ouro-1.4B Base","model_path":"/path/to/Ouro-1.4B-Thinking","ut_steps":4}]' \
  --ref_eval_json results/eval.json \
  --out_json results/loop_probe.json

# LLM-based per-trajectory semantic decomposition (set OPENAI_API_KEY)
python scripts/analyze_mechanisms.py \
  --mode llm_taxonomy \
  --results_files results/t1.json,results/t4.json \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/llm_taxonomy.json
```

---

## Attribution & License

- This repository is released under the [MIT License](LICENSE).
- The Qwen4 recurrent-depth adapter primitives (`selfloop_rl/qwen4_adapter/`) and vLLM plugin (`selfloop_rl/qwen4_adapter/vllm_plugin/`) are adapted from [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) and [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (Copyright (c) 2026 Jason Titus, MIT License). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
