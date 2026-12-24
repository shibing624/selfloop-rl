# 训练复现（进阶）

如果你希望从基座模型从零复现 **SelfLoop-RL** 训练流程，可参考以下命令。

---

## 1. 训练 `Ouro-1.4B`（DCSD + 长度约束 GRPO）

8 卡默认拓扑为 4 卡策略梯度训练 + 4 卡 vLLM 异步采样：

```bash
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-1.4B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/dev.jsonl \
  --output_dir runs/ouro1p4b_dcsd \
  --algo dcsd_rl \
  --ut_steps_student 4 \
  --ut_steps_teacher 8 \
  --distill_weight 0.05 \
  --target_think_tokens 400 \
  --len_ramp_tokens 2000 \
  --len_alpha 0.25 \
  --len_beta 0.45 \
  --adv_norm std \
  --lr 4e-6 \
  --beta_kl 0.001 \
  --max_new_tokens 3072
```

---

## 2. 两阶段训练 `Ouro-2.6B`（Staged Short-GRPO）

### Stage 1（30 步）

```bash
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-2.6B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/dev.jsonl \
  --output_dir runs/ouro2p6b_stage1 \
  --algo short_grpo \
  --ut_steps_student 4 \
  --target_think_tokens 400 \
  --len_ramp_tokens 2000 \
  --adv_norm std \
  --lr 4e-6 \
  --max_new_tokens 2560
```

### Stage 2（从 Stage-1 `ckpt_step_030` 续训 30 步）

```bash
python scripts/train_ouro_selfloop.py \
  --model_path runs/ouro2p6b_stage1/ckpt_step_030 \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/dev.jsonl \
  --output_dir runs/ouro2p6b_stage2 \
  --algo short_grpo \
  --ut_steps_student 4 \
  --target_think_tokens 300 \
  --len_ramp_tokens 1300 \
  --len_alpha 0.30 \
  --len_beta 0.55 \
  --beta_kl 0.0005 \
  --adv_norm std \
  --lr 4e-6 \
  --max_new_tokens 2048
```

---

## 3. 训练 `Qwen4-35B-A3B` 冻结骨干纯循环适配器（v2 Pure-Channel）

全流程 **100% 冻结 `Qwen4-35B-A3B` 骨干且冻结 LoRA $B=0$**（仅更新 `12.87M` 纯循环通道参数），零外部蒸馏，在 96 GiB H20/H100 上全部采用单卡单副本（`--gpus_per_replica 1`）。

### Stage 1：Pure-Channel SFT（纯自生成轨迹）

```bash
torchrun --nproc_per_node=8 scripts/sft_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --train_jsonl data/qwen4_selfgen_sft.jsonl \
  --val_jsonl data/qwen4_val.jsonl \
  --output_dir runs/qwen4_pure_channel_sft \
  --freeze_lora \
  --num_passes 4 \
  --total_steps 400 \
  --lr 2e-4
```

### Stage 2A：+ Unbiased GRPO（Dr.GRPO `seq_mean` + 超长截断掩码）

```bash
python scripts/train_qwen4_selfloop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --init_ckpt runs/qwen4_pure_channel_sft/ckpt_step_400.safetensors \
  --train_jsonl data/qwen4_rl_prompts.jsonl \
  --output_dir runs/qwen4_unbiased_grpo \
  --freeze_lora \
  --loss_agg seq_mean \
  --filter_overlong \
  --ut_steps_student 3 \
  --gpus 0,1,2,3,4,5,6,7 \
  --gpus_per_replica 1 \
  --max_new_tokens 8192 \
  --max_seq_len 10240 \
  --total_steps 10
```

### Stage 2B：+ Verified RFT（Pure-Channel 权重融合 + 二阶段验证精调）

```bash
# 1) 0.5/0.5 纯循环通道权重融合
python scripts/soup_qwen4_adapters.py \
  --ckpts runs/qwen4_pure_channel_sft/ckpt_step_400.safetensors,runs/qwen4_unbiased_grpo/ckpt_step_010.safetensors \
  --weights 0.5,0.5 \
  --out_ckpt runs/qwen4_soup.safetensors

# 2) 在筛选后的高难前沿题验证通过轨迹上精调 250 步
torchrun --nproc_per_node=8 scripts/sft_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --init_ckpt runs/qwen4_soup.safetensors \
  --train_jsonl data/qwen4_verified_t3_rft.jsonl \
  --val_jsonl data/qwen4_val.jsonl \
  --output_dir runs/qwen4_verified_rft \
  --freeze_lora \
  --num_passes 3 \
  --total_steps 250 \
  --lr 5e-5
```
