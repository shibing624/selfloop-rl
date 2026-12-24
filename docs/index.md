# SelfLoop-RL 使用文档

**让循环推理模型回答更准、思考更短。**  
面向循环语言模型（`Ouro-1.4B`、`Ouro-2.6B` 与 `Qwen4-35B-A3B`）的开源后训练框架与权重库。

[![GitHub stars](https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social)](https://github.com/shibing624/selfloop-rl)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/shibing624/selfloop-rl/blob/main/LICENSE)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg)](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)
[![arXiv](https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg)](https://arxiv.org/abs/2612.28220)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg)](selfloop-rl.pdf)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://github.com/shibing624/selfloop-rl)

📄 **论文**：[**SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models**](https://arxiv.org/abs/2612.28220)（[arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [arXiv PDF](https://arxiv.org/pdf/2612.28220) · [本地 PDF](selfloop-rl.pdf)）

---

## 核心评测总览

<p align="center">
  <img src="assets/benchmark_selfloop.png" width="900" alt="SelfLoop-RL Benchmark Results" />
</p>

---

## 你想怎么使用 SelfLoop-RL？

| 你的目标 | 从哪里开始 |
|---|---|
| **直接使用已开源的 Hugging Face 模型推理** | 1. [开源模型库](models.md)（`SelfLoop-Ouro-1.4B` / `2.6B` / `Qwen4-35B-A3B`）<br>2. [推理与评测指南](getting-started/inference.md)（`transformers`、`vLLM`、`Qwen4` 纯循环适配器） |
| **本地配置环境并跑通单测** | [环境安装](getting-started/installation.md)（`pip install -e ".[math,dev]"`、`pytest -q`） |
| **复现训练流程** | 1. [算法原理](guides/method.md)<br>2. [训练复现（进阶）](guides/training.md) |
| **查看完整评测指标与消融分析** | 1. [评测结果与消融分析](guides/benchmarks.md)<br>2. [机理探测与效率分析](guides/mechanisms.md) |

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

## 社区与支持

- **问题反馈与建议** — [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **微信交流群** — 添加微信号 `xuming624`，备注 `llm` 加入技术交流群

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="微信群二维码" />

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
