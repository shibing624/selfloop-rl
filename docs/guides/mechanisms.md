# 机理探测与效率分析

`scripts/analyze_mechanisms.py` 与 `scripts/profile_system_efficiency.py` 提供了循环深度机理探测、思维链语义分类与系统开销分析工具。

---

## 1. 隐状态循环收敛探测（`loop_probe`）

统计模型在不同循环步（`T=1..8`）之间的隐状态残差范数、余弦相似度及 Logit-Lens 答案概率收敛曲线：

```bash
python scripts/analyze_mechanisms.py \
  --mode loop_probe \
  --specs_json '[{"label":"SelfLoop-Ouro-1.4B","model_path":"shibing624/SelfLoop-Ouro-1.4B","ut_steps":4}]' \
  --ref_eval_json results/eval.json \
  --out_json results/loop_probe.json
```

---

## 2. 思维链语义轨迹拆解（`llm_taxonomy`）

调用 LLM 将 `<think>` 推理过程按句切分为 5 个语义类别：

- `problem_setup`
- `core_derivation`
- `self_correction`
- `superfluous_verification`
- `discourse_scaffold`

```bash
export OPENAI_API_KEY="your-key"
python scripts/analyze_mechanisms.py \
  --mode llm_taxonomy \
  --results_files results/base_t4.json,results/selfloop_t4.json \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/llm_taxonomy.json
```

---

## 3. 系统效率与吞吐测试（`profile_system_efficiency.py`）

测量单位样本生成耗时、端到端吞吐及显存占用：

```bash
python scripts/profile_system_efficiency.py \
  --eval_jsonl data/eval_240.jsonl \
  --out_json results/sys_profile.json \
  --specs_json '[{"label":"SelfLoop-Ouro-1.4B","model_path":"shibing624/SelfLoop-Ouro-1.4B","ut_steps":4,"no_think":false}]'
```
