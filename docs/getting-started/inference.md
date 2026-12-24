# 推理与评测（使用 Hugging Face 开源模型）

拿到开源权重后，推荐直接加载 Hugging Face 仓库进行单条推理或批量评测。

---

## 1. `SelfLoop-Ouro-1.4B` / `SelfLoop-Ouro-2.6B`

### 单条交互推理（`transformers`）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "shibing624/SelfLoop-Ouro-2.6B"  # 或 "shibing624/SelfLoop-Ouro-1.4B"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    torch_dtype="bfloat16",
    device_map="auto",
)

messages = [{"role": "user", "content": "Find all real x such that x^2 - 5x + 6 = 0."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

### 批量数学评测（`vLLM`）

```bash
python scripts/eval_math_vllm.py \
  --model_path shibing624/SelfLoop-Ouro-2.6B \
  --eval_jsonl data/math500.jsonl \
  --out_json results/ouro2p6b_math500.json \
  --mode standard \
  --ut_steps 4 \
  --max_new_tokens 4096 \
  --temperature 0.0 \
  --world_size 8
```

> 提示：若需测量因果循环深度依赖，可依次调整 `--ut_steps 1, 2, 3, 4, 6, 8`。

### 零样本代码评测（HumanEval & MBPP+）

```bash
python scripts/eval_code_ood.py \
  --model_path shibing624/SelfLoop-Ouro-2.6B \
  --out_json results/ouro2p6b_code_ood.json \
  --ut_steps 4 \
  --max_new_tokens 4096 \
  --world_size 4
```

---

## 2. `SelfLoop-Qwen4-35B-A3B`（`12.87M` 纯循环通道适配器）

`eval_qwen4_loop.py` 原生支持以 `repo_id:filename` 形式直接从 Hugging Face 下载适配器权重，并与 100% 冻结的 `Qwen/Qwen4-35B-A3B` 骨干组装运行。在 96 GiB H20/H100 上，通过 `--gpus_per_replica 1` 将 40.96 GB layer-1 PLE 表驻留主机 CPU 内存，即可单卡运行 35B Looped 模型（8 卡可开 8 副本并行）。

可选三个已发布权重：
- **默认全科均衡 SOTA（Pure-Channel SFT）**：`shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_sft_v4_s400.safetensors`
- **短思考压缩与前 6 项 SOTA（+ Unbiased GRPO）**：`shibing624/SelfLoop-Qwen4-35B-A3B:rl_v5_drgrpo_s010/ckpt_step_010.safetensors`
- **竞赛数学与代码峰值（+ Verified RFT）**：`shibing624/SelfLoop-Qwen4-35B-A3B:sft_v5_rft_s250/ckpt_step_250.safetensors`

### AIME 24/25 `avg@4` 长窗评测（`8192` tokens）

```bash
python scripts/eval_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --ckpt shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_sft_v4_s400.safetensors \
  --eval_jsonl data/aime_60.jsonl \
  --out_json results/qwen4_aime8k.json \
  --task math \
  --arms t3:3:0.0:normal \
  --max_new_tokens 8192 \
  --temperature 0.6 --top_p 0.95 --n_samples 4 \
  --gpus 0,1,2,3,4,5,6,7 \
  --gpus_per_replica 1 \
  --batch_size 8
```

### 零状态因果对照（`anchor_only`）与多深度扫描（`T=1, 2, 3, 4`）

```bash
python scripts/eval_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --ckpt shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_sft_v4_s400.safetensors \
  --eval_jsonl data/gpqa_198.jsonl \
  --out_json results/qwen4_gpqa_ablation.json \
  --task mcq \
  --arms t3_zero:3:0.0:anchor_only,t2:2:0.0:normal,t3:3:0.0:normal,t4:4:0.0:normal \
  --max_new_tokens 4096 \
  --temperature 0.0 \
  --gpus 0,1,2,3,4,5,6,7 \
  --gpus_per_replica 1 \
  --batch_size 8
```
