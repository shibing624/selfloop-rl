# 训练复现（进阶）

如果你希望从基座模型或 SFT 循环适配器从零复现 **SelfLoop-RL** 训练流程，可参考以下命令。

---

## 1. 训练 `Ouro-1.4B`（`DCSD+RL v3`）

8 卡默认拓扑为 4 卡策略梯度训练 + 4 卡 vLLM 异步采样：

```bash
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-1.4B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/eval_240.jsonl \
  --output_dir runs/ouro1p4b_dcsd_v3 \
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

## 2. 两阶段训练 `Ouro-2.6B`（Staged `Short-GRPO v3`）

### Stage 1（30 步）

```bash
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-2.6B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/eval_240.jsonl \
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
  --eval_jsonl data/eval_240.jsonl \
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

## 3. 训练 `Qwen4-35B-A3B` 冻结骨干 `12.8M` 纯循环适配器

在 8×96 GiB GPU 上以 4 个双卡流水线副本（`--gpus_per_replica 2`）训练 40 步（每步 24 条 rollout）：

```bash
python scripts/train_qwen4_selfloop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --init_ckpt sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors \
  --train_jsonl data/train.jsonl \
  --output_dir runs/selfloop_qwen4_35b_a3b \
  --gpus 0,1,2,3,4,5,6,7 \
  --gpus_per_replica 2 \
  --ut_steps_student 3 \
  --ut_steps_teacher 5 \
  --distill_weight 0.05 \
  --target_think_tokens 700 \
  --len_ramp_tokens 2000 \
  --len_alpha 0.35 \
  --len_beta 0.35 \
  --beta_kl 0.005 \
  --lr 2e-5 \
  --gate_lr_mult 10.0 \
  --total_steps 40 \
  --max_new_tokens 4096 \
  --max_seq_len 6144
```
