<h1 align="center">SelfLoop-RL</h1>

<p align="center"><b>SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models</b><br />Post-training framework &amp; diagnostic evaluation suite for looped language models (<code>Ouro-1.4B</code>, <code>Ouro-2.6B</code>, and <code>Qwen4-35B-A3B</code>) combining length-constrained RLVR and Depth-Cross Self-Distillation (DCSD).</p>

<h3 align="center">
  <a href="https://arxiv.org/abs/2612.28220">📄 Paper (arXiv)</a>
  &nbsp;·&nbsp;
  <a href="https://shibing624.github.io/selfloop-rl">📖 Documentation</a>
  &nbsp;·&nbsp;
  <a href="#open-source-models">🤗 Hugging Face Models</a>
  &nbsp;·&nbsp;
  <a href="#quickstart">🚀 Quickstart</a>
</h3>

<p align="center">PyTorch · vLLM · Looped Transformers · Frozen-Backbone MoE Recurrence</p>

<p align="center">
  <a href="https://github.com/shibing624/selfloop-rl"><img src="https://img.shields.io/github/stars/shibing624/selfloop-rl?style=social" alt="GitHub stars" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License Apache 2.0" /></a>
  <a href="https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-3%20Models-yellow.svg" alt="Hugging Face Models" /></a>
  <a href="https://arxiv.org/abs/2612.28220"><img src="https://img.shields.io/badge/arXiv-2612.28220-b31b1b.svg" alt="arXiv 2612.28220" /></a>
  <a href="https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf"><img src="https://img.shields.io/badge/Paper-PDF-red.svg" alt="Paper PDF" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10%2B-blue.svg" alt="Python 3.10+" /></a>
</p>

<p align="center"><a href="https://github.com/shibing624/selfloop-rl/blob/main/README_zh.md">简体中文</a> | English</p>

---

## Open-Source Models

All trained checkpoints and adapters are published on Hugging Face with bilingual model cards (`README.md` & `README_zh.md`).

| Model | Backbone | Method & Depth | Highlight | Download |
| :--- | :--- | :--- | :--- | :--- |
| **🔁 `SelfLoop-Ouro-1.4B`** | `ByteDance/Ouro-1.4B-Thinking` | `DCSD+RL v3` (`T=4` from `T=8`) | MATH-500 **86.40%** (`+4.40 pp`, `-24.2%` tokens) | [`shibing624/SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B) |
| **🏆 `SelfLoop-Ouro-2.6B`** | `ByteDance/Ouro-2.6B-Thinking` | Staged `Short-GRPO v3` (`T=4`) | MATH-500 **89.20%**, `eval_240` **79.58%**, Code OOD **80.26%** | [`shibing624/SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B) |
| **🧩 `SelfLoop-Qwen4-35B-A3B`** | `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) | `12.8M` Pure-Recurrence Adapter (`T=3` from `T=5`) | `eval_240` **89.58%** (`T=5`), AIME@8192 **78.33%** (`T=3`) | [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) |

---

## Why SelfLoop-RL

### 1. 🏆 Higher Accuracy with 24%–34% Fewer Tokens

Through semantic trajectory decomposition (`scripts/analyze_mechanisms.py`), we find that uncompressed $T=4$ looped models still waste **~24%–40%** of explicit `<think>` tokens on post-solution overchecking (`superfluous_verification` and `discourse_scaffold`). **SelfLoop-RL** compresses redundant surface tokens while pushing math and zero-shot code accuracy higher:
- `SelfLoop-Ouro-1.4B` beats `Ouro-1.4B` base by **+4.40 pp** on MATH-500 (`82.00% → 86.40%`) at **-24.2%** fewer tokens (`2,091 → 1,585`), and outperforms `Qwen3-4B` Thinking base (`79.60%`) by **+6.80 pp** with nearly half the tokens.
- `SelfLoop-Ouro-2.6B` reaches **89.20%** on MATH-500 (`+4.00 pp`, `-27.3%` tokens), **79.58%** on `eval_240` (`+5.00 pp`), and **80.26%** zero-shot on HumanEval + MBPP+ without any code RL.

### 2. 🔁 Depth-Cross Self-Distillation (DCSD) & Non-Saturated Length Shaping

Naive length penalties either collapse into empty `<think>` blocks or destabilize multi-step reasoning. SelfLoop-RL combines:
- **Non-saturated linear-ramp length shaping** (`target_think_tokens`, `len_ramp_tokens`) paired with **group-relative `std` advantage normalization** (`adv_norm = std`), keeping token rewards smooth across difficulty regimes.
- **Bounded forward-KL Depth-Cross Self-Distillation (`[0, 10.0]`)** from a deeper teacher pass ($T_{\text{teacher}} > T_{\text{student}}$, e.g., $T=8 \to 4$ on Ouro and $T=5 \to 3$ on Qwen4), distilling deeper latent computation into shallower fast passes without losing causal loop dependence.

### 3. 🧩 12.8M Frozen-Backbone Pure-Recurrence Adapter for 35B MoE

On hybrid linear-attention + MoE architectures (**`Qwen4-35B-A3B`**), `selfloop_rl/qwen4_adapter/` freezes **100%** of the 35B backbone (`GatedDeltaNet` + `QSA` + 256-expert MoE) and trains only **`12,812,288` parameters (`49 MiB`, `lora_rank = 0`)** (`FourStreamWorkspaceEntry` + `GroupedCrossPassMixer` at `L12..27`). Offloading the 40.96 GB layer-1 PLE N-gram table to host CPU RAM allows single-GPU (`1×96 GiB`) or 2-GPU pipeline execution.

### 4. 🔬 Mechanistic Probing & Semantic Trajectory Taxonomy

Built-in tooling in `scripts/analyze_mechanisms.py` supports:
- **`loop_probe`**: Layer/step hidden-state convergence, cosine similarity, and logit-lens probing across recurrent passes ($T=1 \dots 8$).
- **`llm_taxonomy`**: Token-level decomposition of `<think>` traces into `problem_setup`, `core_derivation`, `self_correction`, `superfluous_verification`, and `discourse_scaffold`.

---

## Benchmarks

<p align="center">
  <img src="https://raw.githubusercontent.com/shibing624/selfloop-rl/main/docs/assets/benchmark_selfloop.png" width="880" alt="SelfLoop-RL Benchmark Results" />
</p>

### 1. `Ouro-1.4B` & `Ouro-2.6B` (Greedy `temperature = 0.0`, `max_new_tokens = 4096`)

| Model | Policy | MATH-500 (`n=500`) | GSM8K (`n=1319`) | `eval_240` (`n=240`) | Code OOD (`n=542`, HE / MBPP+) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Ouro-1.4B` | Original (`T=4`) | 82.00% @ 2,091 | 91.13% @ 857 | 70.83% @ 2,209 | 72.88% @ 1,785 |
| **`SelfLoop-Ouro-1.4B`** | **DCSD+RL (`v3 s30`)** | **86.40% @ 1,585** | **91.89% @ 568** | **73.33% @ 1,797** | 74.91% @ 1,446 |
| `Ouro-1.4B` | Short-GRPO (`v3 s45`) | 85.00% @ 1,519 | 91.28% @ 455 | **73.75% @ 1,626** | **77.31% @ 1,258** |
| `Ouro-2.6B` | Original (`T=4`) | 85.20% @ 2,042 | 92.95% @ 825 | 74.58% @ 2,126 | 77.86% @ 1,857 |
| **`SelfLoop-Ouro-2.6B`** | **Staged Short-GRPO (`s30`)** | **89.20% @ 1,484** | **93.33% @ 499** | **79.58% @ 1,641** | **80.26% @ 1,281** |
| `Qwen3-4B` | Thinking Base | 79.60% @ 3,106 | 92.49% @ 1,950 | 69.17% @ 2,946 | 70.48% @ 2,165 |

### 2. `SelfLoop-Qwen4-35B-A3B` (`12.8M` Frozen-Backbone Pure-Recurrence Adapter)

Evaluated against the SFT pure-recurrence baseline (`alesha_v3`) on `eval_240` (`@4096`) and full AIME24/25 (`n=60`, `@8192`):

| Checkpoint | `eval_240 @ 4096` (`T=1` / `T=3` / `T=5`) | AIME@4096 (`T=1` / `T=3` / `T=5`) | `aime_60 @ 8192` (`T=1` / `T=3` / `T=5`) |
| :--- | :---: | :---: | :---: |
| `Looped-Qwen4-35B-A3B` (`alesha_v3`) | 88.33%@1151 / 88.33%@1103 / 87.50%@1094 | 60.00% / 61.67% / 60.00% | 76.67%@4246 / **78.33%**@4154 (71.7%) / 71.67%@4156 |
| **`SelfLoop-Qwen4-35B-A3B` (`s040`)** | **89.17%**@1138 / **89.17%**@1097 / **89.58%**@1090 | 65.00% / **70.00%** / **68.33%** | 76.67%@4246 / **78.33%@4069 (76.7%)** / 70.00%@4220 |

---

## Installation

```bash
git clone https://github.com/shibing624/selfloop-rl.git
cd selfloop-rl
pip install -e ".[math,dev]"

# Optional: for Qwen4-35B-A3B (qwen4_moe + GatedDeltaNet)
pip install -e ".[qwen4]"
```

Verify installation with unit tests:

```bash
pytest -q
```

---

## Quickstart

### 1. Inference with Released Hugging Face Models (Recommended First)

#### A. `SelfLoop-Ouro-1.4B` / `SelfLoop-Ouro-2.6B` via `transformers`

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

Batch evaluation with `vLLM`:

```bash
python scripts/eval_math_vllm.py \
  --model_path shibing624/SelfLoop-Ouro-2.6B \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/ouro2p6b_selfloop.json \
  --mode standard --ut_steps 4 --max_new_tokens 4096 --world_size 8
```

#### B. `SelfLoop-Qwen4-35B-A3B` (`12.8M` Pure-Recurrence Adapter)

`--ckpt` accepts `repo_id:filename` directly from Hugging Face (requires `pip install -e ".[qwen4]"`):

```bash
python scripts/eval_qwen4_loop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --ckpt shibing624/SelfLoop-Qwen4-35B-A3B:ckpt_step_040.safetensors \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/qwen4_selfloop_eval.json \
  --arms t1:1:0.0:normal,t3:3:0.0:normal,t5:5:0.0:normal \
  --gpus 0,1,2,3,4,5,6,7 --gpus_per_replica 1
```

### 2. Advanced: Reproduce SelfLoop-RL Training

```bash
# 1) Train Ouro-1.4B / Ouro-2.6B (4 train GPUs + 4 vLLM rollout GPUs)
python scripts/train_ouro_selfloop.py \
  --model_path ByteDance/Ouro-1.4B-Thinking \
  --train_jsonl data/train.jsonl \
  --eval_jsonl data/eval_240.jsonl \
  --output_dir runs/ouro1p4b_selfloop \
  --algo short_grpo --ut_steps_student 4 --target_think_tokens 600 --len_ramp_tokens 2000 --adv_norm std

# 2) Train Qwen4-35B-A3B frozen-backbone 12.8M Pure-Recurrence Adapter (DCSD T=5 -> T=3)
python scripts/train_qwen4_selfloop.py \
  --model_path Qwen/Qwen4-35B-A3B \
  --init_ckpt sliderforthewin/Looped-Qwen4-35B-A3B:ckpt_best_alesha_v3.safetensors \
  --train_jsonl data/train.jsonl \
  --output_dir runs/selfloop_qwen4_35b_a3b \
  --gpus 0,1,2,3,4,5,6,7 --gpus_per_replica 2 \
  --ut_steps_student 3 --ut_steps_teacher 5 --distill_weight 0.05
```

### 3. Advanced: Mechanistic Analysis (`loop_probe` & LLM Semantic Taxonomy)

```bash
# Latent hidden-state convergence & logit-lens probe
python scripts/analyze_mechanisms.py \
  --mode loop_probe \
  --specs_json '[{"label":"SelfLoop-Ouro-1.4B","model_path":"shibing624/SelfLoop-Ouro-1.4B","ut_steps":4}]' \
  --ref_eval_json results/eval.json \
  --out_json results/loop_probe.json

# LLM-based per-trajectory semantic decomposition (set OPENAI_API_KEY)
python scripts/analyze_mechanisms.py \
  --mode llm_taxonomy \
  --results_files results/t1.json,results/t4.json \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/llm_taxonomy.json
```

---

## Documentation

- **Paper:** [**SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models**](https://arxiv.org/abs/2612.28220) ([arXiv:2612.28220](https://arxiv.org/abs/2612.28220) · [arXiv PDF](https://arxiv.org/pdf/2612.28220) · [`docs/selfloop-rl.pdf`](https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf) · [Web Reader](https://shibing624.github.io/selfloop-rl/selfloop-rl.pdf))
- **Full Documentation Site:** **https://shibing624.github.io/selfloop-rl**

---

## 🔥 News

- **[2026/12/18]** Paper is now live on arXiv: [**arXiv:2612.28220**](https://arxiv.org/abs/2612.28220) ([PDF](https://arxiv.org/pdf/2612.28220)).
- **[2026/12/17]** Released the paper [**`SelfLoop-RL: Separating Accuracy Gains from Token Savings in Looped Language Models`**](https://github.com/shibing624/selfloop-rl/blob/main/docs/selfloop-rl.pdf) (`docs/selfloop-rl.pdf`).
- **[2026/12/17]** Released all three trained models on Hugging Face with bilingual model cards: [`SelfLoop-Ouro-1.4B`](https://huggingface.co/shibing624/SelfLoop-Ouro-1.4B), [`SelfLoop-Ouro-2.6B`](https://huggingface.co/shibing624/SelfLoop-Ouro-2.6B), and [`SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B).
- **[2026/12/16]** Completed full-cluster training & evaluation of `SelfLoop-Qwen4-35B-A3B` (`s040`), achieving **89.58%** on `eval_240 @ 4096` (`T=5`) and **78.33%** on AIME24/25 (`@8192`, `T=3`) with fewer tokens and higher completion rate.
- **[2026/12/15]** Open-sourced the `selfloop-rl` codebase covering Ouro-1.4B/2.6B training, Qwen4 pure-recurrence RL, OOD code eval, and mechanistic probing.

---

## Community & Support

> If SelfLoop-RL helps you, please give it a ⭐ Star so more people can discover it!

- **Bug Reports & Feature Requests** — [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues)
- **WeChat Group** — Add WeChat `xuming624` with note `llm` to join the technical discussion group

<img src="https://raw.githubusercontent.com/shibing624/agentica/main/docs/assets/wechat.jpeg" width="200" alt="WeChat QR Code" />

---

## Citation

If you find SelfLoop-RL useful in your research, please cite our paper ([arXiv:2612.28220](https://arxiv.org/abs/2612.28220)):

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

## License

[Apache License 2.0](https://github.com/shibing624/selfloop-rl/blob/main/LICENSE)

---

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](https://github.com/shibing624/selfloop-rl/blob/main/CONTRIBUTING.md).

---

## Acknowledgments

- [ByteDance/Ouro](https://huggingface.co/ByteDance/Ouro-2.6B-Thinking) (`Ouro-1.4B-Thinking` & `Ouro-2.6B-Thinking`)
- [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) & [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
