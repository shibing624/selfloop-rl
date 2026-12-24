# 开源模型库

我们在 Hugging Face 上开源了全部三款 **SelfLoop-RL** 模型权重，并均配有中英文 Model Card：

| 模型 | 基座骨干 | 可训参数量 | 训练方法 | Hugging Face 仓库 |
|---|---|---|---|---|
| **SelfLoop-Ouro-1.4B** | `ByteDance/Ouro-1.4B-Thinking` | 全量 `1.4B`（24 层 × `T=4`） | 长度约束 GRPO + 跨深度自蒸馏（`T=8 → T=4`） | [shibing624/SelfLoop-Ouro-1.4B](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **SelfLoop-Ouro-2.6B** | `ByteDance/Ouro-2.6B-Thinking` | 全量 `2.6B`（48 层 × `T=4`） | 两阶段长度约束 GRPO（`T=4`） | [shibing624/SelfLoop-Ouro-2.6B](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **SelfLoop-Qwen4-35B-A3B** | `Qwen/Qwen4-35B-A3B` | `12.87M` 纯循环通道（骨干 100% 冻结，LoRA $B=0$） | Pure-Channel SFT / Unbiased GRPO / Verified RFT（`T=3`） | [shibing624/SelfLoop-Qwen4-35B-A3B](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

---

## 1. SelfLoop-Ouro-1.4B

- **仓库地址**：[`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B)
- **训练配方**：DCSD + 长度约束 GRPO（学生深度 $T=4$，教师深度 $T=8$，`distill_weight = 0.05`，前向 KL 钳位 `[0, 10.0]`；`target_think_tokens = 400`，`len_ramp_tokens = 2000`，`len_alpha = 0.25`，`len_beta = 0.45`）
- **核心提升**：MATH-500 `82.0% → 86.4%`（**+4.4 pp**，输出长度 `-24%`）；GSM8K `91.1% → 91.9%`（`-34%`）；零样本 Code（HumanEval + MBPP+）`72.9% → 74.9%`（`-19%`）。

## 2. SelfLoop-Ouro-2.6B

- **仓库地址**：[`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B)
- **训练配方**：两阶段长度约束 GRPO（Stage 1：`target_think_tokens = 400`, `len_ramp_tokens = 2000`, `lr = 4e-6`；Stage 2：`target_think_tokens = 300`, `len_ramp_tokens = 1300`, `len_alpha = 0.30`, `len_beta = 0.55`, `beta_kl = 0.0005`）
- **核心提升**：MATH-500 **89.2%**（`+4.0 pp`，`-27%` tokens）、GSM8K **93.3%**（`-40%` tokens）、零样本 Code **80.3%**（`-31%` tokens）。

## 3. SelfLoop-Qwen4-35B-A3B（v2 纯循环通道系列）

- **仓库地址**：[`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)
- **结构与参数**：`LoopedQwen4Moe` v3 架构（循环核心 `L12..27`，四个 QSA 边界混合器 `L15, 19, 23, 27`，`hc_count = 4`，`entry_rank = mixer_rank = 128`，开启 `per_pass_conditioning` 与 `delta_rms_match`）。容器存储 792 个张量（`164.5 MiB`），其中 LoRA $B$ 矩阵全程严格冻结为零（$\max|B|=0.0$），仅 **`12,871,424`（`12.87M`）纯循环通道参数**参与计算。
- **三个发布权重（按场景选型）**：

| 名称 | 仓库内文件 | 推荐场景 | 核心实测（官方 `PyTorch bf16`, `T=3`） | SHA-256 |
|---|---|---|---|---|
| **Pure-Channel SFT（默认）** | `ckpt_sft_v4_s400.safetensors` | 全科均衡最高分 | 7 项均值 **78.64%**（`+1.45 pp`）、AIME 77.92%、GPQA **75.76%**、MBPP+ **77.78%** | `df4f5bd4d6afb9ad98924930e7a4c7c4eafcbf0647ef493ba35348ceffdd87b3` |
| **+ Unbiased GRPO** | `rl_v5_drgrpo_s010/ckpt_step_010.safetensors` | 压缩思考长度 & 前 6 项均分最高 | 前 6 项 **83.17%**、7 项 78.55%、MMLU-Pro **81.43%**、MATH-500 **97.00%**、GPQA **75.76%**（`-160 tok`） | `8d8d287d25d2a2837fe570dbd0f27cf230763e92957ff3f6dc46d5f77c61f0ff` |
| **+ Verified RFT** | `sft_v5_rft_s250/ckpt_step_250.safetensors` | 竞赛数学与代码峰值 | 8K AIME **80.00%**（`+5.83 pp`）、HumanEval+ **90.24%**、`T=2/3/4` 全深度超越基线 | `5b2c88fe5413b9d42757b68781eed155fc9814d106c025fc537c3b052df2cc7a` |

- **历史版本归档**：原始 arXiv v1 中的 `12.81M` 第 40 步权重（`ckpt_step_040.safetensors`，基于 `alesha_v3` 初始化）已永久保存在 Git Tag [`v0.1.0-arxiv-v1`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B/tree/v0.1.0-arxiv-v1)。
