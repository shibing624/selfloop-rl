<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>Higher Accuracy with Shorter Reasoning in Looped Language Models</b><br />Open-source post-training framework and released checkpoints for <code>Ouro-1.4B</code>, <code>Ouro-2.6B</code>, and <code>Qwen4-35B-A3B</code>.</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.28220">📄 Paper (arXiv)</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/selfloop-rl">📖 Documentation</a>
  &nbsp;·&nbsp;
  <a href="#open-source-models">🤗 Hugging Face Models</a>
  &nbsp;·&nbsp;
  <a href="#quickstart">🚀 Quickstart</a>
</h3>

<p align="center">
  <a href="https://github.com/shibing624/selfloop-rl"><img src="https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg" alt="Hugging Face Models" /></a>
  <a href="https://arxiv.org/abs/2612.28220"><img src="https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg" alt="arXiv 2612.28220" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
</p>

<p align="center"><a href="https://github.com/shibing624/selfloop-rl/blob/main/README_zh.md">简体中文</a> | English</p>

---

## What is SelfLoop-RL?

Reasoning models often spend large portions of their output budget on redundant checking. **SelfLoop-RL** post-trains looped language models so they produce **shorter, more accurate reasoning**:

- **Higher accuracy, fewer tokens**: On `Ouro-1.4B` and `Ouro-2.6B`, SelfLoop-RL raises MATH-500 accuracy by **+4.0 to +4.4 pp** while cutting output tokens by **24% to 40%**, and improves zero-shot Python coding (`HumanEval + MBPP+`).
- **Lightweight `12.87M` frozen-backbone adapter for 35B MoE**: On `Qwen4-35B-A3B`, freezing **100%** of the 35B backbone and training only a `12.87M` pure-channel recurrence adapter (zero external teacher distillation, frozen zero LoRA) boosts **8K AIME 24/25 by up to +5.83 pp (74.17% → 80.00%)**, **GPQA Diamond by +4.55 pp**, and **7-benchmark average by +1.45 pp**, while shortening long reasoning traces.
- **Ready to run**: All models are live on Hugging Face for `transformers`, `vLLM`, and single-GPU 96GB inference.

---

## Benchmark Overview

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="900" alt="SelfLoop-RL Benchmark Results" />
</p>

### 1. Open-Source Models

| Model | Base Backbone | Best For | Key Public Benchmark Gains | Download |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | Fast lightweight math reasoning | MATH-500 **86.4%** (`+4.4pp`, `-24%` tokens), GSM8K **91.9%** (`-34%`) | [`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | Compact math + code reasoning | MATH-500 **89.2%** (`+4.0pp`, `-27%` tokens), Code OOD **80.3%** (`-31%`) | [`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B` (100% frozen) | 35B MoE plug-in recurrence (`12.87M` active params) | 7-Bench Avg **78.64%** (`+1.45pp`), GPQA **75.76%**, AIME up to **80.00%** (`+5.83pp`) | [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

### 2. `Qwen4-35B-A3B` Official `PyTorch bf16` 7-Benchmark Results (3 Passes)

Three pure-channel adapter checkpoints are provided in [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B):

| Variant | Best For | AIME 24/25 `avg@4` | GPQA Diamond | MMLU-Pro | HumanEval+ | MBPP+ | MATH-500 | LiveCodeBench | **7-Bench Avg** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `Qwen4-35B-A3B` (`T=1`) | Baseline | 74.17% | 71.21% | 79.29% | 89.02% | 76.72% | **97.00%** | **52.92%** | 77.19% |
| **Pure-Channel SFT (Default)** | Best overall 7-bench balance | 77.92% | **75.76%** | 80.71% | 89.63% | **77.78%** | 96.60% | 52.05% | **78.64% (+1.45)** |
| **+ Unbiased GRPO** | Shorter thinking & top 6-bench avg | 77.92% | **75.76%** (`-160 tok`) | **81.43%** | 89.63% | 77.25% | **97.00%** | 50.88% | 78.55% (+1.36) |
| **+ Verified RFT** | Peak competition math & code | **80.00% (+5.83)** | 71.21% | 78.57% | **90.24%** | 76.72% | 96.40% | 52.05% | 77.88% (+0.69) |

> For full ablations (zero-state causal control, `T=1..4` depth scaling, Standard vs. Unbiased GRPO, and `vLLM bf16` cross-engine checks), see [Benchmarks & Ablations](docs/guides/benchmarks.md).

---

## Quickstart

### 1. Install

```bash
git clone https://github.com/shibing624/selfloop-rl.git
cd selfloop-rl
pip install -e ".[math,dev]"

# Optional: for Qwen4-35B-A3B pure-channel recurrence adapter
pip install -e ".[qwen4]"
```

### 2. Inference with `SelfLoop-Ouro-2.6B` / `1.4B`

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "shibing624/SelfLoop-Ouro-2.6B"  # or "shibing624/SelfLoop-Ouro-1.4B"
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

### 3. Run `SelfLoop-Qwen4-35B-A3B` Pure-Channel Adapter

`--ckpt` downloads directly from Hugging Face via `repo_id:filename` (runs on a single 96GB GPU per replica):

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

## Developer Documentation

Advanced training recipes, architectural details, and diagnostic probes live in `docs/`:

| Guide | What's Inside |
| :--- | :--- |
| [📦 Model Zoo](docs/models.md) | Checkpoint specs, SHA-256 manifests, variant selection, and legacy `v0.1.0-arxiv-v1` archive |
| [⚡ Inference & Evaluation](docs/getting-started/inference.md) | `transformers`, `vLLM` batch eval, and switching between Qwen4 adapter variants |
| [🧠 Method](docs/guides/method.md) | Length-shaping reward, DCSD, pure-channel recurrence, and Unbiased GRPO (Dr.GRPO) |
| [📊 Benchmarks & Ablations](docs/guides/benchmarks.md) | Full 7-benchmark table, zero-state causal controls, depth scaling (`T=1..4`), RL ablations |
| [🛠️ Training Reproduction](docs/guides/training.md) | Full CLI recipes for Ouro-1.4B/2.6B and Qwen4-35B-A3B (SFT / Unbiased GRPO / Verified RFT) |
| [🔬 Mechanistic Analysis](docs/guides/mechanisms.md) | Hidden-state convergence probing (`loop_probe`) and trajectory taxonomy (`llm_taxonomy`) |

- **Documentation Site:** **https://shibing624.github.io/selfloop-rl**
- **Paper:** [arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [Local PDF (`docs/selfloop-rl.pdf`)](docs/selfloop-rl.pdf)

---

## 🔥 News

- **[2026/12/24]** Released **`SelfLoop-Qwen4-35B-A3B` v2 Pure-Channel adapter family** (`12.87M` active params, zero external distillation): **78.64%** 7-benchmark avg (`+1.45pp`) and up to **80.00%** 8K AIME `avg@4` (`+5.83pp`); legacy arXiv v1 weights archived at HF tag `v0.1.0-arxiv-v1`.
- **[2026/12/18]** Paper is live on arXiv: [**arXiv:2612.28220**](https://arxiv.org/abs/2612.28220).
- **[2026/12/17]** Published all three open-source models on Hugging Face: [`SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B), [`SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B), and [`SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B).

---

## Community & Support

> If SelfLoop-RL helps your work, please give it a ⭐ Star!

- **Bug Reports & Feature Requests**: [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **WeChat Group**: Add WeChat `xuming624` with note `llm`

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="WeChat QR Code" />

---

## Citation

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

## License

Code is released under the [Apache License 2.0](LICENSE); `selfloop_rl/qwen4_adapter/` is adapted from [`jasontitus/loopedqwen-next`](https://github.com/jasontitus/loopedqwen-next) (MIT License).
