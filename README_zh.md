<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>让循环推理模型回答更准、思考更短</b><br />面向循环语言模型（<code>Ouro-1.4B</code>、<code>Ouro-2.6B</code> 与 <code>Qwen4-35B-A3B</code>）的开源后训练框架与权重库。</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.28220">📄 论文 (arXiv)</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/selfloop-rl">📖 完整文档</a>
  &nbsp;·&nbsp;
  <a href="#开源模型">🤗 Hugging Face 模型</a>
  &nbsp;·&nbsp;
  <a href="#快速开始">🚀 3 分钟上手</a>
</h3>

<p align="center">
  <a href="https://github.com/shibing624/selfloop-rl"><img src="https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg" alt="Hugging Face Models" /></a>
  <a href="https://arxiv.org/abs/2612.28220"><img src="https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg" alt="arXiv 2612.28220" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
</p>

<p align="center">简体中文 | <a href="https://github.com/shibing624/selfloop-rl/blob/main/README.md">English</a></p>

---

## 这是什么？

推理大模型常常把大量 token 浪费在反复复核和废话上。**SelfLoop-RL** 利用循环 Transformer 的内部多步迭代计算（Recurrent Depth），把冗长的显式 `<think>` 推理压缩得更短、更准：

- **更准且更省算力**：在 `Ouro-1.4B / 2.6B` 上，MATH-500 准确率提升 **+4.0 ~ +4.4 个百分点**，同时输出 token 减少 **24% ~ 40%**，零样本代码能力同步提升。
- **35B MoE 轻量插件（仅 `12.87M` 活跃参数）**：在 `Qwen4-35B-A3B` 上 **100% 冻结原模型骨干**，仅训练一个极小的纯循环通道适配器（LoRA 权重严格为零），无需任何外部教师蒸馏，即可将 8K **AIME 24/25 提升 +5.83 pp（74.17% → 80.00%）**、**GPQA Diamond 提升 +4.55 pp**、**7 项主流基准均分提升 +1.45 pp**，同时缩短难题思考长度。
- **开箱即用**：三套模型均已开源在 Hugging Face，支持 `transformers`、`vLLM` 和单卡 96GB GPU 直接推理。

---

## 核心评测总览

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="900" alt="SelfLoop-RL Benchmark Results" />
</p>

### 1. 开源模型一览

| 模型 | 基座模型 | 适用场景 | 核心效果（公开标准基准） | Hugging Face 下载 |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | 轻量端侧 / 快速数学推理 | MATH-500 **86.4%**（`+4.4pp`，tokens `-24%`）、GSM8K **91.9%**（`-34%`） | [`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | 小参数全能数学 + 代码推理 | MATH-500 **89.2%**（`+4.0pp`，tokens `-27%`）、Code OOD **80.3%**（`-31%`） | [`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B`（骨干 100% 冻结） | 35B MoE 高精度推理插件（`12.87M` 活跃参数） | 7 项基准均分 **78.64%**（`+1.45pp`）、GPQA **75.76%**、AIME 最高 **80.00%**（`+5.83pp`） | [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

### 2. `Qwen4-35B-A3B` 官方 `PyTorch bf16` 7 项基准详情（3 步循环）

我们提供三个按场景划分的纯循环适配器权重（均位于 [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)）：

| 权重版本 | 推荐场景 | AIME 24/25 `avg@4` | GPQA Diamond | MMLU-Pro | HumanEval+ | MBPP+ | MATH-500 | LiveCodeBench | **7 项均分** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 `Qwen4-35B-A3B` (`T=1`) | 基线对照 | 74.17% | 71.21% | 79.29% | 89.02% | 76.72% | **97.00%** | **52.92%** | 77.19% |
| **Pure-Channel SFT（默认推荐）** | 全科均衡最高分 | 77.92% | **75.76%** | 80.71% | 89.63% | **77.78%** | 96.60% | 52.05% | **78.64% (+1.45)** |
| **+ Unbiased GRPO** | 更短思考 & 综合高分 | 77.92% | **75.76%**（`-160 tok`） | **81.43%** | 89.63% | 77.25% | **97.00%** | 50.88% | 78.55% (+1.36) |
| **+ Verified RFT** | 竞赛数学与代码峰值 | **80.00% (+5.83)** | 71.21% | 78.57% | **90.24%** | 76.72% | 96.40% | 52.05% | 77.88% (+0.69) |

> 完整消融实验（零状态因果对照、`T=1..4` 深度缩放、标准 GRPO vs 无偏 GRPO 对比及 vLLM 跨引擎结果）请查看 [评测结果与深度分析文档](docs/guides/benchmarks.md)。

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/shibing624/selfloop-rl.git
cd selfloop-rl
pip install -e ".[math,dev]"

# 如果使用 Qwen4-35B-A3B 循环适配器，额外安装：
pip install -e ".[qwen4]"
```

### 2. 用 `transformers` 推理 `SelfLoop-Ouro-2.6B` / `1.4B`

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

### 3. 运行 `SelfLoop-Qwen4-35B-A3B` 纯循环适配器

`--ckpt` 原生支持 `repo_id:filename` 自动从 Hugging Face 下载权重（单张 96GB GPU 即可运行）：

```bash
python scripts/eval_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --ckpt shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_sft_v4_s400.safetensors \
  --eval_jsonl data/aime_60.jsonl \
  --out_json results/qwen4_selfloop_eval.json \
  --task math \
  --arms t3:3:0.0:normal \
  --max_new_tokens 8192 --temperature 0.6 --top_p 0.95 --n_samples 4 \
  --gpus 0,1,2,3,4,5,6,7 --gpus_per_replica 1 --batch_size 8
```

---

## 开发者进阶文档

想要复现训练流程、查看算法细节或运行机理分析工具？高阶文档已整理在 `docs/` 中：

| 文档 | 内容说明 |
| :--- | :--- |
| [📦 开源模型库](docs/models.md) | 全部 Hugging Face 权重规格、SHA-256 校验、选型建议与历史归档说明（`v0.1.0-arxiv-v1`） |
| [⚡ 推理与批量评测指南](docs/getting-started/inference.md) | `transformers`、`vLLM` 批量评测及 `Qwen4-35B-A3B` 三套权重切换用法 |
| [🧠 算法原理](docs/guides/method.md) | 非饱和长度塑形、跨深度自蒸馏（DCSD）、纯循环通道与无偏 GRPO（Dr.GRPO）原理 |
| [📊 完整评测与消融分析](docs/guides/benchmarks.md) | 7 基准主表、零状态因果对照、`T=1..4` 深度缩放、RL 消融与 `vLLM` 对齐结果 |
| [🛠️ 训练复现指南](docs/guides/training.md) | `Ouro-1.4B / 2.6B` 与 `Qwen4-35B-A3B`（SFT / Unbiased GRPO / Verified RFT）完整训练命令 |
| [🔬 机理探测与效率分析](docs/guides/mechanisms.md) | 隐状态收敛探针（`loop_probe`）与思维链语义拆解（`llm_taxonomy`） |

- **在线文档站点**：**https://shibing624.github.io/selfloop-rl**
- **论文全文**：[arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [本地 PDF (`docs/selfloop-rl.pdf`)](docs/selfloop-rl.pdf)

---

## 🔥 最新动态

- **[2026/12/24]** 发布 **`SelfLoop-Qwen4-35B-A3B` v2 纯循环通道系列权重**（`12.87M` 活跃参数，零外部蒸馏）：7 项基准均分达 **78.64%**（`+1.45pp`），8K AIME 最高达 **80.00%**（`+5.83pp`）；旧版 arXiv v1 权重已归档至 HF tag `v0.1.0-arxiv-v1`。
- **[2026/12/18]** 论文上线 arXiv：[**arXiv:2612.28220**](https://arxiv.org/abs/2612.28220)。
- **[2026/12/17]** 在 Hugging Face 开源三套模型权重：[`SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B)、[`SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) 与 [`SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)。

---

## 社区与支持

> 如果 SelfLoop-RL 对你有帮助，欢迎点个 ⭐ Star！

- **问题反馈与建议**：[GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **微信交流群**：添加微信号 `xuming624`，备注 `llm` 加入技术交流群

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="微信群二维码" />

---

## 引用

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

代码基于 [Apache License 2.0](LICENSE) 开源；`selfloop_rl/qwen4_adapter/` 改编自 [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next)（MIT License）。
