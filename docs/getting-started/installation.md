# 环境安装

## 基础安装

建议在 Python 3.10+ 与 PyTorch 2.4+ 环境下安装：

```bash
git clone https://github.com/shibing624/selfloop-rl.git
cd selfloop-rl
pip install -e ".[math,dev]"
```

## 可选依赖扩展

根据你使用的模型与推理后端按需安装：

```bash
# 使用 vLLM 进行高吞吐评测与 Ouro RL 采样
pip install -e ".[vllm]"

# 运行 Qwen4-35B-A3B (qwen4_moe + GatedDeltaNet) 适配器训练与评测
pip install -e ".[qwen4]"

# 使用 LLM 进行语义轨迹拆解 (scripts/analyze_mechanisms.py --mode llm_taxonomy)
pip install -e ".[analysis]"
```

## 验证安装

运行单元测试验证奖励函数、长度塑形及 Qwen4 纯循环适配器原语：

```bash
pytest -q
```
