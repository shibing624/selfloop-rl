# SelfLoop-RL 使用文档

**把显式长思维链折叠进隐式循环深度里。**  
面向循环语言模型（`Ouro-1.4B`、`Ouro-2.6B` 与 `Qwen4-35B-A3B`）的后训练框架，融合非饱和长度约束 RLVR 与有界跨深度自蒸馏（DCSD），在压缩 24%–34% 显式思考 token 的同时进一步提升数学与零样本代码推理准确率。

[![GitHub stars](https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social)](https://github.com/shibing624/selfloop-rl)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/shibing624/selfloop-rl/blob/main/LICENSE)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg)](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B)
[![arXiv](https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg)](https://arxiv.org/abs/2612.28220)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](selfloop-rl.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://github.com/shibing624/selfloop-rl)

📄 **论文**：[**SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models**](https://arxiv.org/abs/2612.28220)（[arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [arXiv PDF](https://arxiv.org/pdf/2612.28220) · [本地 PDF](selfloop-rl.pdf)）

---

## 你想怎么使用 SelfLoop-RL？

| 你的目标 | 从哪里开始 |
|---|---|
| **直接使用已开源的 Hugging Face 模型推理** | 1. [开源模型库](models.md)（`SelfLoop-Ouro-1.4B` / `2.6B` / `Qwen4-35B-A3B`）<br>2. [推理与评测（HF 模型）](getting-started/inference.md)（`transformers` 单卡推理、`vLLM` 批量评测、`Qwen4` 适配器推理） |
| **本地配置环境并跑通单测** | [环境安装](getting-started/installation.md)（`pip install -e ".[math,dev]"`、`pytest -q`） |
| **复现 Short-GRPO 与 DCSD 训练流程** | 1. [方法原理（Short-GRPO + DCSD）](guides/method.md)<br>2. [训练复现（进阶）](guides/training.md) |
| **查看完整评测指标与机理探测工具** | 1. [评测结果与深度分析](guides/benchmarks.md)<br>2. [机理探测与效率分析](guides/mechanisms.md) |

---

## 30 秒体验（Hugging Face 推理）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "shibing624/SelfLoop-Ouro-2.6B"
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

---

## 核心评测概览

<p align="center">
  <img src="assets/benchmark_selfloop.png" width="880" alt="SelfLoop-RL 评测结果直方图" />
</p>

---

## 文档导航

### 快速开始

| 文档 | 内容 |
|---|---|
| [开源模型库](models.md) | 三个已发布 Hugging Face 权重规格、超参配方与下载入口 |
| [环境安装](getting-started/installation.md) | 核心依赖、`qwen4` 与 `vllm` 可选扩展及单元测试验证 |
| [推理与评测（HF 模型）](getting-started/inference.md) | 优先使用 Hugging Face 开源模型进行单条推理与全量评测 |

### 核心方法与实验

| 文档 | 内容 |
|---|---|
| [方法原理（Short-GRPO + DCSD）](guides/method.md) | 非饱和线性长度塑形、组内 `std` 归一化、有界 DCSD 与 `12.8M` 冻结骨干适配器 |
| [评测结果与深度分析](guides/benchmarks.md) | `Ouro-1.4B/2.6B`、`Qwen4-35B-A3B` `@4096` / `@8192`、因果深度扫描与 Code OOD |
| [训练复现（进阶）](guides/training.md) | `train_ouro_selfloop.py` 与 `train_qwen4_selfloop.py` 完整训练脚本参数 |
| [机理探测与效率分析](guides/mechanisms.md) | `loop_probe` 隐状态收敛探测、LLM 语义轨迹拆解与系统吞吐 Profiling |

---

## 社区与支持

> 如果 SelfLoop-RL 帮到了你，欢迎点个 ⭐ Star，让更多人看到！

- **问题反馈与建议** — [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **微信交流群** — 添加微信号 `xuming624`，备注 `llm` 加入技术交流群

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="微信群二维码" />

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

## 许可证

[Apache License 2.0](https://github.com/shibing624/selfloop-rl/blob/main/LICENSE)

## 贡献

欢迎贡献！请查看 [CONTRIBUTING.md](https://github.com/shibing624/selfloop-rl/blob/main/CONTRIBUTING.md)。

## 致谢

- [ByteDance/Ouro](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking)（`Ouro-1.4B-Thinking` 与 `Ouro-2.6B-Thinking`）
- [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) 与 [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
