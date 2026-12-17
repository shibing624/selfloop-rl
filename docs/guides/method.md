# 方法原理（Short-GRPO + DCSD）

## 问题背景

循环语言模型（Looped Language Models）在 $T$ 个隐式循环步之间共享核心 Transformer 模块（有效深度 $d_{\text{eff}} = T \cdot L_{\text{core}}$）。但我们对推理轨迹的语义拆解发现，未经压缩的 $T=4$ 循环推理模型仍将 **~24%–40%** 的显式 `<think>` tokens 消耗在得出答案后的冗余重复核验（`superfluous_verification` 与 `discourse_scaffold`）上。

---

## 1. 非饱和线性长度塑形与 `std` 优势归一化

传统截断惩罚或阶跃式长度奖励容易在短链上过度激进、在长链上梯度饱和，引发“空思考”坍缩。**Short-GRPO** 在 `selfloop_rl/rewards.py` 中采用平滑的线性斜坡惩罚：

- **非饱和斜坡**：仅当显式 `<think>` token 数 $L_{\text{think}}$ 超过 `target_think_tokens` 时，在 `len_ramp_tokens` 区间内按线性比例扣减长度附加分，并将正确回答奖励平滑限制在 `[min_correct_reward, max_correct_reward]` 之间。
- **组内标准差归一化（`adv_norm = std`）**：避免简单去均值放大微小长度抖动，在难题与简单题之间保持均衡策略梯度。

---

## 2. 有界跨深度自蒸馏（DCSD）

单纯压缩外显思维链容易让模型退化为“浅层记忆”。**DCSD（Depth-Cross Self-Distillation）** 在训练阶段同时以同一策略网络运行两个循环深度：

- **教师分支**：$T_{\text{teacher}} > T_{\text{student}}$（如 Ouro 中 $T=8$、Qwen4 中 $T=5$，不反传梯度）；
- **学生分支**：$T_{\text{student}}$（如 Ouro 中 $T=4$、Qwen4 中 $T=3$）；
- **有界前向 KL 惩罚**：对学生 rollout 序列计算 $\text{clip}(\mathrm{KL}(p_{T_{\text{teacher}}} \| p_{T_{\text{student}}}), 0, 10.0)$，作为附加正则项加入总损失（`distill_weight = 0.05`）。

这样既把深层循环推理的判别分布迁移到较浅的推理步上，又把策略稳固锚定在真实循环深度依赖上。

---

## 3. 35B 混合 MoE 冻结骨干纯循环适配器

对于 `Qwen/Qwen4-35B-A3B`（混合 GatedDeltaNet + QSA + 256 专家 MoE），`selfloop_rl/qwen4_adapter/` 仅在核心循环区间（`L12..27`）接入两组轻量模块，**100% 冻结全部 35B 原生参数**：

- **`FourStreamWorkspaceEntry`**：在循环入口维护多流隐状态工作区；
- **`GroupedCrossPassMixer`**：仅部署在 `L15, 19, 23, 27` 四个 QSA 边界层，负责跨循环步信息混合。

整个可训适配器仅 **`12,812,288` 个参数（`49 MiB`, `lora_rank = 0`）**，通过纯循环 RLVR + DCSD 即可在不改动 35B 骨干权重的前提下显著提升循环推理增益。
