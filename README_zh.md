<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models</b><br />面向循环语言模型（<code>Ouro-1.4B</code>、<code>Ouro-2.6B</code> 与 <code>Qwen4-35B-A3B</code>）的后训练框架与严谨评测分析套件，融合非饱和长度约束 RLVR 与跨深度自蒸馏（DCSD）。</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.28220">📄 论文 (arXiv)</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/selfloop-rl">📖 使用文档</a>
  &nbsp;·&nbsp;
  <a href="#开源模型">🤗 Hugging Face 模型</a>
  &nbsp;·&nbsp;
  <a href="#快速开始">🚀 快速开始</a>
</h3>

<p align="center">PyTorch · vLLM · 循环深度 Transformer · 冻结骨干 MoE 循环适配器</p>

<p align="center">
  <a href="https://github.com/shibing624/selfloop-rl"><img src="https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg" alt="Hugging Face Models" /></a>
  <a href="https://arxiv.org/abs/2612.28220"><img src="https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg" alt="arXiv 2612.28220" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
</p>

<p align="center">简体中文 | <a href="https://github.com/shibing624/selfloop-rl/blob/main/README.md">English</a></p>

---

## 开源模型

全部训练权重与适配器均已发布至 Hugging Face，并配备完整中英文 Model Card（`README.md` 与 `README_zh.md`）：

| 模型 | 基座骨干 | 训练方法与循环深度 | 核心亮点 | 下载地址 |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | `DCSD+RL v3`（`T=8 → T=4`） | MATH-500 **86.40%**（`+4.40 pp`，tokens `-24.2%`） | [`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | 两阶段 `Short-GRPO v3`（`T=4`） | MATH-500 **89.20%**、`eval_240` **79.58%**、Code OOD **80.26%** | [`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B`（`qwen4_moe`） | `12.8M` 纯循环适配器（`T=5 → T=3`） | `eval_240` **89.58%**（`T=5`）、AIME@8192 **78.33%**（`T=3`） | [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

---

## 为什么选择 SelfLoop-RL

### 1. 🏆 更准、更短：准确率提升的同时压缩 24%–34% 输出长度

基于语义轨迹拆解分析（`scripts/analyze_mechanisms.py`），我们发现未经压缩的 $T=4$ 循环推理模型仍将 **~24%–40%** 的显式 `<think>` tokens 浪费在答案得出后的重复复核（`superfluous_verification` 与 `discourse_scaffold`）。**SelfLoop-RL** 在压缩冗余外显思维链的同时持续推高准确率：
- `SelfLoop-Ouro-1.4B` 在 MATH-500 上超越 `Ouro-1.4B` 基线 **+4.40 pp**（`82.00% → 86.40%`）并减少 **-24.2%** tokens（`2,091 → 1,585`），以近半长度反超 `Qwen3-4B` Thinking 基线（`79.60%`）达 **+6.80 pp**。
- `SelfLoop-Ouro-2.6B` 在 MATH-500 上达到 **89.20%**（`+4.00 pp`，`-27.3%` tokens）、`eval_240` 达到 **79.58%**（`+5.00 pp`），且在未做任何代码 RL 的前提下，HumanEval + MBPP+ 零样本泛化升至 **80.26%**。

### 2. 🔁 跨深度自蒸馏（DCSD）与非饱和长度塑形

简单截断式长度惩罚极易导致模型坍缩为“空思考”或破坏多步推理稳定性。SelfLoop-RL 通过两项关键机制解决该难题：
- **非饱和线性长度斜坡惩罚**（`target_think_tokens`、`len_ramp_tokens`）结合**组内 `std` 优势归一化**（`adv_norm = std`），让不同难度题目的长度梯度保持平滑稳定。
- **有界前向 KL 跨深度自蒸馏（`[0, 10.0]`）**：将更深循环步（$T_{\text{teacher}} > T_{\text{student}}$，如 Ouro 中 $T=8 \to 4$、Qwen4 中 $T=5 \to 3$）的推理分布蒸馏到更浅推理步中，在提升紧凑度的同时守住真实的隐式循环深度依赖。

### 3. 🧩 面向 35B 混合 MoE 的 `12.8M` 冻结骨干纯循环适配器

在混合线性注意力 + MoE 架构（**`Qwen4-35B-A3B`**）上，`selfloop_rl/qwen4_adapter/` **100% 冻结** 35B 原生骨干权重（`GatedDeltaNet` + `QSA` + 256 专家 MoE），仅训练 **`12,812,288` 个参数（`49 MiB`, `lora_rank = 0`）** 的 `FourStreamWorkspaceEntry` 与 `GroupedCrossPassMixer`（`L12..27`）。通过将 40.96 GB 的 layer-1 PLE N-gram 词表驻留主机 CPU 内存，单张 96 GiB GPU（`--gpus_per_replica 1`）或双卡流水线（`--gpus_per_replica 2`）即可高效评测与 RL 训练。

### 4. 🔬 隐状态循环探针与语义轨迹分类器

`scripts/analyze_mechanisms.py` 内置两套可复现机理诊断工具：
- **`loop_probe`**：跨循环步（$T=1 \dots 8$）的隐状态收敛距离、余弦相似度与 Logit-Lens 置信度探测。
- **`llm_taxonomy`**：将每条 `<think>` 推理轨迹按句拆解为 `problem_setup`、`core_derivation`、`self_correction`、`superfluous_verification` 与 `discourse_scaffold` 五类。

---

## 核心评测结果

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="880" alt="SelfLoop-RL 评测结果直方图" />
</p>

### 1. `Ouro-1.4B` 与 `Ouro-2.6B`（贪心解码 `temperature = 0.0`，`max_new_tokens = 4096`）

| 模型 | 策略 | MATH-500 (`n=500`) | GSM8K (`n=1319`) | `eval_240` (`n=240`) | Code OOD (`n=542`, HE / MBPP+) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Ouro-1.4B` | 原始基线 (`T=4`) | 82.00% @ 2,091 | 91.13% @ 857 | 70.83% @ 2,209 | 72.88% @ 1,785 |
| **`SelfLoop-Ouro-1.4B`** | **DCSD+RL (`v3 s30`)** | **86.40% @ 1,585** | **91.89% @ 568** | **73.33% @ 1,797** | 74.91% @ 1,446 |
| `Ouro-1.4B` | Short-GRPO (`v3 s45`) | 85.00% @ 1,519 | 91.28% @ 455 | **73.75% @ 1,626** | **77.31% @ 1,258** |
| `Ouro-2.6B` | 原始基线 (`T=4`) | 85.20% @ 2,042 | 92.95% @ 825 | 74.58% @ 2,126 | 77.86% @ 1,857 |
| **`SelfLoop-Ouro-2.6B`** | **两阶段 Short-GRPO (`s30`)** | **89.20% @ 1,484** | **93.33% @ 499** | **79.58% @ 1,641** | **80.26% @ 1,281** |
| `Qwen3-4B` | Thinking 基线 | 79.60% @ 3,106 | 92.49% @ 1,950 | 69.17% @ 2,946 | 70.48% @ 2,165 |

### 2. `SelfLoop-Qwen4-35B-A3B`（`12.8M` 冻结骨干纯循环适配器）

在 `eval_240`（`max_new_tokens = 4096`）与全量 AIME24/25（`n=60`, `max_new_tokens = 8192`）上对比 SFT 纯循环基线（`alesha_v3`）：

| Checkpoint | `eval_240 @ 4096` (`T=1` / `T=3` / `T=5`) | AIME@4096 (`T=1` / `T=3` / `T=5`) | `aime_60 @ 8192` (`T=1` / `T=3` / `T=5`) |
| :--- | :---: | :---: | :---: |
| `Looped-Qwen4-35B-A3B` (`alesha_v3`) | 88.33%@1151 / 88.33%@1103 / 87.50%@1094 | 60.00% / 61.67% / 60.00% | 76.67%@4246 / **78.33%**@4154 (71.7%) / 71.67%@4156 |
| **`SelfLoop-Qwen4-35B-A3B` (`s040`)** | **89.17%**@1138 / **89.17%**@1097 / **89.58%**@1090 | 65.00% / **70.00%** / **68.33%** | 76.67%@4246 / **78.33%@4069 (76.7%)** / 70.00%@4220 |

---

## 安装环境

```bash
git clone https://github.com/shibing624/selfloop-rl.git
cd selfloop-rl
pip install -e ".[math,dev]"

# 可选：运行 Qwen4-35B-A3B (qwen4_moe + GatedDeltaNet) 所需依赖
pip install -e ".[qwen4]"
```

运行单元测试验证环境：

```bash
pytest -q
```

---

## 快速开始

### 1. 直接使用 Hugging Face 已开源模型推理与评测（推荐优先）

#### A. 使用 `SelfLoop-Ouro-1.4B` / `SelfLoop-Ouro-2.6B`（`transformers` 推理）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "shibing624/SelfLoop-Ouro-2.6B"  # 或 "shibing624/SelfLoop-Ouro-1.4B"
tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id, trust_remote_code=True, torch_dtype="bfloat16", device_map="auto"
)

messages = [{"role": "user", "content": "Solve: x^2 - 5x + 6 = 0"}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
print(tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

使用 `vLLM` 批量评测数学数据集：

```bash
python scripts/eval_math_vllm.py \
  --model_path shibing624/SelfLoop-Ouro-2.6B \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/ouro2p6b_selfloop.json \
  --mode standard --ut_steps 4 --max_new_tokens 4096 --world_size 8
```

#### B. 使用 `SelfLoop-Qwen4-35B-A3B`（`12.8M` 纯循环适配器）

`--ckpt` 原生支持从 Hugging Face `repo_id:filename` 直接拉取权重（需先安装 `pip install -e ".[qwen4]"`）：

```bash
python scripts/eval_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --ckpt shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_step_040.safetensors \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/qwen4_selfloop_eval.json \
  --arms t1:1:0.0:normal,t3:3:0.0:normal,t5:5:0.0:normal \
  --gpus 0,1,2,3,4,5,6,7 --gpus_per_replica 1
```

### 2. 进阶：训练复现（`Ouro` 与 `Qwen4-35B-A3B`）

```bash
# 1) 训练 Ouro-1.4B / Ouro-2.6B（4 卡训练 + 4 卡 vLLM 采样）
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-1.4B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/eval_240.jsonl \
  --output_dir runs/ouro1p4b_selfloop \
  --algo short_grpo --ut_steps_student 4 --target_think_tokens 600 --len_ramp_tokens 2000 --adv_norm std

# 2) 冻结 35B 骨干，训练 Qwen4-35B-A3B 12.8M 纯循环适配器（DCSD T=5 -> T=3）
python scripts/train_qwen4_selfloop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --init_ckpt sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors \
  --train_jsonl data/train.jsonl \
  --output_dir runs/selfloop_qwen4_35b_a3b \
  --gpus 0,1,2,3,4,5,6,7 --gpus_per_replica 2 \
  --ut_steps_student 3 --ut_steps_teacher 5 --distill_weight 0.05
```

### 3. 进阶：机理分析（`loop_probe` 与 LLM 语义轨迹拆解）

```bash
# 隐状态跨步收敛与 Logit-Lens 探针
python scripts/analyze_mechanisms.py \
  --mode loop_probe \
  --specs_json '[{"label":"SelfLoop-Ouro-1.4B","model_path":"shibing624/SelfLoop-Ouro-1.4B","ut_steps":4}]' \
  --ref_eval_json results/eval.json \
  --out_json results/loop_probe.json

# 基于 LLM 的思维链逐句语义拆解（需设置 OPENAI_API_KEY）
python scripts/analyze_mechanisms.py \
  --mode llm_taxonomy \
  --results_files results/t1.json,results/t4.json \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/llm_taxonomy.json
```

---

## 文档导航

- **论文原文**：[**SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models**](https://arxiv.org/abs/2612.28220)（[arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [arXiv PDF](https://arxiv.org/pdf/2612.28220) · [`docs/selfloop-rl.pdf`](https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf) · [在线阅读](https://shibing624.github.io/selfloop-rl/selfloop-rl.pdf)）
- **完整文档主页**：**https://shibing624.github.io/selfloop-rl**

---

## 🔥 最新动态

- **[2026/12/18]** 论文正式上线 arXiv：[**arXiv:2612.28220**](https://arxiv.org/abs/2612.28220)（[PDF](https://arxiv.org/pdf/2612.28220)）。
- **[2026/12/17]** 发布技术论文 [**`SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models`**](https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf)（`docs/selfloop-rl.pdf`）。
- **[2026/12/17]** 在 Hugging Face 正式发布三套开源权重与双语文档：[`SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B)、[`SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) 与 [`SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)。
- **[2026/12/16]** 完成 `SelfLoop-Qwen4-35B-A3B`（`s040`）全集群训练与成对深度评测：`eval_240 @ 4096` 在 `T=5` 取得 **89.58%**，`aime_60 @ 8192` 在 `T=3` 取得 **78.33%** 且耗时更短、完结率更高。
- **[2026/12/15]** 正式开源 `selfloop-rl` 训练、评测与机理分析代码库。

---

## 社区与支持

> 如果 SelfLoop-RL 帮到了你，欢迎点个 ⭐ Star，让更多人看到！

- **问题反馈与建议** — [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **微信交流群** — 添加微信号 `xuming624`，备注 `llm` 加入技术交流群

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="微信群二维码" />

---

## 引用

如果 SelfLoop-RL 对你的研究有帮助，欢迎引用我们的论文（[arXiv:2612.28220](https://arxiv.org/abs/2612.28220)）：

> Xu, M., Sun, Y., Hu, L., Shang, L., Zheng, N., & Xu, W. (2026). *SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models.* arXiv preprint arXiv:2612.28220. https://arxiv.org/abs/2612.28220

```bibtex
@misc{xu2026selflooprl,
  title         = {SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models},
  author        = {Xu, Ming and Sun, Yiding and Hu, Lingxiang and Shang, Linfang and Zheng, Ning and Xu, Wei},
  year          = {2026},
  eprint        = {2612.28220},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.28220}
}
```

---

## 许可证

[Apache License 2.0](https://github.com/shibing624/selfloop-rl/blob/main/LICENSE)

---

## 贡献

欢迎贡献！请查看 [CONTRIBUTING.md](https://github.com/shibing624/selfloop-rl/blob/main/CONTRIBUTING.md)。

---

## 致谢

- [ByteDance/Ouro](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking)（`Ouro-1.4B-Thinking` 与 `Ouro-2.6B-Thinking`）
- [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) 与 [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
