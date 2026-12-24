<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>让循环推理模型回答更准、思考更短</b><br />在 <code>Ouro-1.4B / 2.6B</code> 上提升 <b>+4.0~4.4 pp</b> 并减少 <b>24%–40%</b> 输出 token；在 <b>100% 冻结</b> 的 <code>Qwen4-35B-A3B</code> 上仅用 <b>12.87M</b> 纯循环插件实现 AIME 最高 <b>+5.83 pp</b>、GPQA <b>+4.55 pp</b> 与 7 项基准均分 <b>+1.45 pp</b>。</p>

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

## 核心思路

推理模型常常在得出正确答案后继续重复验算，浪费大量输出 token。**SelfLoop-RL** 利用循环 Transformer 的内部多步计算（Recurrent Depth），让模型**先在隐状态里想清楚，再用更短的思维链作答**：

- **轻量循环模型（`Ouro-1.4B / 2.6B`）**：通过非饱和长度奖励与跨深度自蒸馏，把冗余复核压缩 **24%–40%**，同时在数学与零样本代码上进一步提分。
- **35B MoE 纯循环插件（`Qwen4-35B-A3B`）**：**100% 冻结原模型 35B 权重且 LoRA 严格锁零**，仅训练 `12.87M` 跨步循环通道（164 MB 插件，零外部教师蒸馏）。推理时可按需切换循环步数 `T=1..4`；关闭循环通道（`T=1` 或零状态）即**精确还原原版模型**。

---

## 核心评测总览

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="900" alt="SelfLoop-RL Benchmark Results" />
</p>

### 开源模型

| 模型 | 基座模型 | 适用场景 | 核心提升（公开标准基准） | 下载 |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | 轻量快速数学推理 | MATH-500 **86.4%** (`+4.4pp`, `↓24%` tok) · GSM8K **91.9%** (`↓34%`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | 小参数全能数学 + 代码 | MATH-500 **89.2%** (`+4.0pp`, `↓27%` tok) · Code **80.3%** (`↓31%`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B` (100% 冻结) | 35B MoE 轻量循环插件 (`12.87M`) | 7 项均分 **78.64%** (`+1.45pp`) · GPQA **75.76%** · AIME **80.00%** (`+5.83pp`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

### `Qwen4-35B-A3B` 冻结骨干 7 项基准对比（官方纯 `PyTorch bf16`，`T = 3`）

> 所有结果均在统一确定性 `PyTorch bf16` 引擎与相同输出上限下对比原版 `Qwen4-35B-A3B`（`T=1`），无任何量化或引擎混排。

| 领域 | 基准测试 | 原版 (`T=1`) | Pure-Channel SFT（默认） | + Unbiased GRPO | 原版思考 Tok | 优化后思考 Tok（变化） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **数学** | AIME 24/25 (`avg@4`) | 74.17% | **77.92%** (`+3.75pp`) | **77.92%** (`+3.75pp`) | 3,753 | **3,402** (`↓9.4%`) |
| | MATH-500 | **97.00%** | 96.60% (`-0.40pp`) | **97.00%** (`0.00pp`) | 453 | 462 (`+2.0%`) |
| **科学与通识** | GPQA Diamond | 71.21% | **75.76%** (`+4.55pp`) | **75.76%** (`+4.55pp`) | 1,684 | **1,452** (`↓13.8%`) |
| | MMLU-Pro | 79.29% | 80.71% (`+1.42pp`) | **81.43%** (`+2.14pp`) | 656 | 708 (`+7.9%`) |
| **编程** | HumanEval+ | 89.02% | **89.63%** (`+0.61pp`) | **89.63%** (`+0.61pp`) | 232 | **229** (`↓1.3%`) |
| | MBPP+ | 76.72% | **77.78%** (`+1.06pp`) | 77.25% (`+0.53pp`) | 363 | **333** (`↓8.3%`) |
| | LiveCodeBench v5+v6 | **52.92%** | 52.05% (`-0.87pp`) | 50.88% (`-2.04pp`) | 4,005 | **3,916** (`↓2.2%`) |
| **综合** | **7 项宏平均** | 77.19% | **78.64%** (`+1.45pp`) | **78.55%** (`+1.36pp`) | — | — |

- **竞赛数学 / 代码峰值版（`+ Verified RFT`）**：将 8K **AIME 24/25 `avg@4` 进一步推高至 `80.00%`（`+5.83pp`）**、**HumanEval+ 至 `90.24%`（`+1.22pp`）**，并在 `T=2/3/4` 全部循环深度超越基线（注：偏数学/代码精调会使 GPQA 回到基线 `71.21%`）。

<details>
<summary><b>展开查看：评测口径与零状态因果对照</b></summary>

- **评测口径（同引擎、同预算、同判分器）**：AIME 24/25 (`n=60×4=240`) 采用 `8192` token、`T=0.6, top_p=0.95`；GPQA Diamond (`198`)、MMLU-Pro (`dev140`)、HumanEval+ (`164`)、MBPP+ (`378`)、MATH-500 (`500`) 采用 `4096` 贪心解码；LiveCodeBench v5+v6 (`342`) 采用 `8192` 贪心解码。
- **零状态因果对照**：将 `T=3` 适配器跨步状态显式置零后，验证集 NLL 与原版 `T=1` 精确一致（`0.19495` vs `0.19495`），同 worker 下 AIME (`74.17%`, `3,753` tok) 与 GPQA (`71.21%`) 均严格还原基线，确认全部增益来自循环状态通道。
- 更多消融与 `vLLM bf16` 跨引擎结果见 [评测结果与消融分析](docs/guides/benchmarks.md)。

</details>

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

### 3. 运行 `SelfLoop-Qwen4-35B-A3B` 纯循环插件

`--ckpt` 原生支持 `repo_id:filename` 自动拉取 Hugging Face 权重（单张 96GB GPU 即可运行）：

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

训练复现、算法细节、全量消融与机理探针工具均整理在 `docs/` 中：

| 文档 | 内容说明 |
| :--- | :--- |
| [📦 开源模型库](docs/models.md) | 全部 Hugging Face 权重规格、SHA-256 校验、选型建议与 `v0.1.0-arxiv-v1` 历史归档 |
| [⚡ 推理与批量评测指南](docs/getting-started/inference.md) | `transformers`、`vLLM` 批量评测及 `Qwen4-35B-A3B` 三套权重切换用法 |
| [🧠 算法原理](docs/guides/method.md) | 非饱和长度塑形、跨深度自蒸馏（DCSD）、纯循环通道与无偏 GRPO（Dr.GRPO） |
| [📊 完整评测与消融分析](docs/guides/benchmarks.md) | 7 基准主表、零状态因果对照、`T=1..4` 深度缩放、RL 消融与 `vLLM` 跨引擎结果 |
| [🛠️ 训练复现指南](docs/guides/training.md) | `Ouro-1.4B / 2.6B` 与 `Qwen4-35B-A3B`（SFT / Unbiased GRPO / Verified RFT）训练命令 |
| [🔬 机理探测与效率分析](docs/guides/mechanisms.md) | 隐状态收敛探针（`loop_probe`）与思维链语义拆解（`llm_taxonomy`） |

- **在线文档站点**：**https://shibing624.github.io/selfloop-rl**
- **论文全文**：[arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [本地 PDF (`docs/selfloop-rl.pdf`)](docs/selfloop-rl.pdf)

---

## 🔥 最新动态

- **[2026/12/24]** 发布 **`SelfLoop-Qwen4-35B-A3B` v2 纯循环通道系列权重**（`12.87M` 活跃参数，零外部蒸馏）：7 项基准均分 **78.64%**（`+1.45pp`），8K AIME 最高 **80.00%**（`+5.83pp`）；旧版 arXiv v1 权重已归档至 HF tag `v0.1.0-arxiv-v1`。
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
