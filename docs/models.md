# 开源模型库

我们在 Hugging Face 上开源了全部三款 **SelfLoop-RL** 训练权重，并均配有中英文 Model Card：

| 模型 | 基座骨干 | 可训参数量 | 训练方法 | Hugging Face 仓库 |
|---|---|---|---|---|
| **SelfLoop-Ouro-1.4B** | `ByteDance/Ouro-1.4B-Thinking` | 全量 `1.4B`（24 层 × `T=4`） | `DCSD+RL v3`（`T=8 → T=4`） | [shibing624/SelfLoop-Ouro-1.4B](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **SelfLoop-Ouro-2.6B** | `ByteDance/Ouro-2.6B-Thinking` | 全量 `2.6B`（48 层 × `T=4`） | 两阶段 `Short-GRPO v3`（`T=4`） | [shibing624/SelfLoop-Ouro-2.6B](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **SelfLoop-Qwen4-35B-A3B** | `Qwen/Qwen4-35B-A3B` | `12.8M` 纯循环适配器（骨干 100% 冻结） | `Short-GRPO + DCSD`（`T=5 → T=3`） | [shibing624/SelfLoop-Qwen4-35B-A3B](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

---

## 1. SelfLoop-Ouro-1.4B

- **仓库地址**：[`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B)
- **Checkpoint 来源**：`DCSD+RL v3` step `30`
- **关键训练超参**：
  - 学生深度 $T_{\text{student}} = 4$，教师深度 $T_{\text{teacher}} = 8$，`distill_weight = 0.05`，前向 KL 钳位 `[0, 10.0]`
  - `target_think_tokens = 400`，`len_ramp_tokens = 2000`，`len_alpha = 0.25`，`len_beta = 0.45`，`adv_norm = std`
- **主要提升**：MATH-500 `82.00% → 86.40%`（**+4.40 pp**），输出长度 `-24.2%`；Code OOD `72.88% → 74.91%`。

## 2. SelfLoop-Ouro-2.6B

- **仓库地址**：[`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B)
- **Checkpoint 来源**：两阶段 `Short-GRPO v3`（Stage-1 `30` 步 + Stage-2 `30` 步）
- **关键训练超参**：
  - Stage 1：`target_think_tokens = 400`，`len_ramp_tokens = 2000`，`lr = 4e-6`
  - Stage 2：`target_think_tokens = 300`，`len_ramp_tokens = 1300`，`len_alpha = 0.30`，`len_beta = 0.55`，`beta_kl = 0.0005`
- **主要提升**：MATH-500 **89.20%**（`-27.3%` tokens）、GSM8K **93.33%**（`499` tokens）、`eval_240` **79.58%**（**+5.00 pp**）、Code OOD **80.26%**（HumanEval **90.85%**）。

## 3. SelfLoop-Qwen4-35B-A3B

- **仓库地址**：[`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)
- **核心文件**：`ckpt_step_040.safetensors`（`51.25 MB`，`46` 个张量，`12,812,288` 参数）+ `ckpt_step_040.json`
- **结构配置**：`core_start = 12`、`core_end = 28`、`mixer_layers = [15, 19, 23, 27]`、`hc_count = 4`、`entry_rank = 128`、`mixer_rank = 128`、`lora_rank = 0`（35B MoE + GatedDeltaNet 骨干权重 100% 冻结）
- **主要提升**：`eval_240 @ 4096` `T=5` 达 **89.58%**（`+2.08 pp`），`T=3` AIME@4096 达 **70.00%**（`+8.33 pp`）；`aime_60 @ 8192` `T=3` 守住 **78.33%** 的同时减少 `84.4` tokens 并提高完结率 `+5.0 pp`。
