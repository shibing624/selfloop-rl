<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>Higher Accuracy with Shorter Reasoning in Looped Language Models</b><br />Up to <b>+4.4 pp</b> higher accuracy with <b>24%–40% fewer tokens</b> on <code>Ouro-1.4B / 2.6B</code>, and up to <b>+5.83 pp</b> on AIME 24/25, <b>+4.55 pp</b> on GPQA Diamond, and <b>+1.45 pp</b> across 7 benchmarks on a <b>100% frozen</b> <code>Qwen4-35B-A3B</code> backbone using only a <b>12.87M</b> plug-in recurrence adapter.</p>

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

## How It Works

Reasoning models often keep overchecking long after finding the right answer. **SelfLoop-RL** trains looped language models to use internal recurrent passes so they **think deeper in latent space and write shorter, more accurate chains of thought**:

- **Compact looped models (`Ouro-1.4B / 2.6B`)**: Non-saturated length shaping and depth-cross self-distillation cut output tokens by **24%–40%** while lifting math and zero-shot code accuracy.
- **Frozen-backbone 35B MoE plug-in (`Qwen4-35B-A3B`)**: We freeze **100%** of the 35B backbone and lock all LoRA weights identically to zero, training only **`12.87M` recurrent-channel parameters** (a `164 MB` plug-in, zero external teacher distillation). At inference, you can dial recurrent depth `T=1..4`; disabling the recurrent channel (`T=1` or zero-state) reproduces the stock base model identically.

---

## Benchmark Overview

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="900" alt="SelfLoop-RL Benchmark Results" />
</p>

### Open-Source Models

| Model | Base Backbone | Best For | Key Public Benchmark Gains | Download |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | Fast lightweight math reasoning | MATH-500 **86.4%** (`+4.4pp`, `↓24%` tok) · GSM8K **91.9%** (`↓34%`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | Compact math + code reasoning | MATH-500 **89.2%** (`+4.0pp`, `↓27%` tok) · Code **80.3%** (`↓31%`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B` (100% frozen) | 35B MoE plug-in recurrence (`12.87M`) | 7-Bench Avg **78.64%** (`+1.45pp`) · GPQA **75.76%** · AIME **80.00%** (`+5.83pp`) | [`Hugging Face`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

### `Qwen4-35B-A3B` Frozen-Backbone 7-Benchmark Results (Official `PyTorch bf16`, `T = 3`)

> All results compare stock `Qwen4-35B-A3B` (`T=1`) against our `12.87M` pure-channel adapters under the exact same deterministic `PyTorch bf16` evaluator, token caps, and scorers.

| Domain | Benchmark | Stock (`T=1`) | Pure-Channel SFT (Default) | + Unbiased GRPO | Base Think Tok | Ours Think Tok (Change) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Mathematics** | AIME 24/25 (`avg@4`) | 74.17% | **77.92%** (`+3.75pp`) | **77.92%** (`+3.75pp`) | 3,753 | **3,402** (`↓9.4%`) |
| | MATH-500 | **97.00%** | 96.60% (`-0.40pp`) | **97.00%** (`0.00pp`) | 453 | 462 (`+2.0%`) |
| **Science & General** | GPQA Diamond | 71.21% | **75.76%** (`+4.55pp`) | **75.76%** (`+4.55pp`) | 1,684 | **1,452** (`↓13.8%`) |
| | MMLU-Pro | 79.29% | 80.71% (`+1.42pp`) | **81.43%** (`+2.14pp`) | 656 | 708 (`+7.9%`) |
| **Coding** | HumanEval+ | 89.02% | **89.63%** (`+0.61pp`) | **89.63%** (`+0.61pp`) | 232 | **229** (`↓1.3%`) |
| | MBPP+ | 76.72% | **77.78%** (`+1.06pp`) | 77.25% (`+0.53pp`) | 363 | **333** (`↓8.3%`) |
| | LiveCodeBench v5+v6 | **52.92%** | 52.05% (`-0.87pp`) | 50.88% (`-2.04pp`) | 4,005 | **3,916** (`↓2.2%`) |
| **Overall** | **7-Bench Macro Avg** | 77.19% | **78.64%** (`+1.45pp`) | **78.55%** (`+1.36pp`) | — | — |

- **Competition Math & Code Peak (`+ Verified RFT`)**: pushes 8K **AIME 24/25 `avg@4` to `80.00%` (`+5.83pp`)** and **HumanEval+ to `90.24%` (`+1.22pp`)**, beating stock across all looped depths `T=2/3/4` (with GPQA returning to stock `71.21%` due to math/code specialization).

<details>
<summary><b>How to reproduce (evaluation protocol &amp; zero-state causal control)</b></summary>

- **Evaluation protocol**: Official `PyTorch bf16` (`--gpus_per_replica 1`). AIME 24/25 (`n=60×4=240`) at `8192` tokens (`T=0.6, top_p=0.95`); GPQA Diamond (`198`), MMLU-Pro (`dev140`), HumanEval+ (`164`), MBPP+ (`378`), MATH-500 (`500`) greedy at `4096` tokens; LiveCodeBench v5+v6 (`342`) greedy at `8192` tokens.
- **Zero-state causal control**: Zeroing cross-pass state at `T=3` matches stock `T=1` to five decimals on validation NLL (`0.19495` vs. `0.19495`), and matched-worker evaluation reproduces stock identically on AIME (`74.17%`, `3,753` tokens) and GPQA (`71.21%`).
- Full ablations and `vLLM bf16` cross-engine checks live in [Benchmarks & Ablations](docs/guides/benchmarks.md).

</details>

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

### 3. Run `SelfLoop-Qwen4-35B-A3B` Pure-Channel Plug-in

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
