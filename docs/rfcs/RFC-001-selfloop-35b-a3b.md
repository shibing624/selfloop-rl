# RFC-001：`SelfLoop-Qwen4-35B-A3B` v2 技术重构与 SOTA 训练实验方案

- **状态**：Approved for Execution（交付实验 Agent 在 16×H20 GPU 集群落地执行）
- **目标模型**：[`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B)（**达标后替换覆盖原仓 `main` 分支，并在 HF 打 `v0.1.0-paper` tag 保留原 12.8M 论文权重快照**；新实验运行目录落盘 `runs/selfloop_35b_a3b/` 与 `results/selfloop_35b_a3b/`）
- **兼容性约束**：GitHub 历史由 `v0.1.0` tag 保留；代码保留对 `alesha_v3`（`lora_rank=0`）格式的统一加载/导出以支持 Phase 0 基线与 Phase 2 `Control-PureRL` 对照及上游互通。
- **核心目标**：在 `Qwen/Qwen4-35B-A3B`（40 层混合 GatedDeltaNet + QSA + 256-expert MoE + PLE）上，重构 Loop 适配器并重训强 Loop SFT 基座 + Math/Coding 双域两阶段 SelfLoop-RL，实现：
  1. **Math 与 Coding 双域显著超越原生 `Qwen4-35B-A3B (T=1)` 与同参数 `T=1` LoRA 基线**；
  2. **显式 `<think>` 长度有效压缩 `-20% ~ -35%`**（4K 与 8K 预算均生效，且 `</think>` 完结率抬升）；
  3. **真实因果深度收益**：`T=1 < T=2 < T=3 <= T=4`（彻底消除旧版 `T=3` 相对 `T=1` 零增益及 `T=5` 崩塌）。

---

## 1. 背景与 5 大根因复盘（禁止重复踩坑）

### 1.1 现状短板（基于 `docs/guides/benchmarks.md` 实测）

| 模型（旧版） | `eval_240 @ 4K` (`T=1/3/5`) | `eval_240` `avg_think` (`T=3`) | `aime_60 @ 8K` (`T=1/3/5`) | Coding (`HE+ / MBPP+ / LCB`) |
| :--- | :---: | :---: | :---: | :---: |
| `Looped-Qwen4-35B-A3B` (`alesha_v3`, SFT) | `88.33% / 88.33% / 87.50%` | `791.6` | `76.67% / 78.33% / 71.67%` | 未纳入训练与统一评测 |
| `SelfLoop-Qwen4-35B-A3B` (`s040`, 旧 RL) | `89.17% / 89.17% / 89.58%` | `793.1`（`-0%`） | `76.67% / 78.33% / 70.00%` | 未纳入训练与统一评测 |

### 1.2 已定位的 5 个结构性根因

1. **旧 SFT 基座 `alesha_v3` 表达受限且 Coda 100% 冻结**
   - `alesha_v3` 仅在 `L12..27` 放了 `12.8M` 残差桥接参数（`lora_rank=0, coda_lora_rank=0`，占 35B 仅 `0.036%`），自身在 `eval_240` 上 `T=3 vs T=1` 仅 `+0.00 pp`，且在 `AIME/LiveCodeBench` 上与原生 `stock_t1` 统计打平（见上游 `loopedqwen-next/docs/SCORECARD_QWEN4_35B.md`）。
   - 当前 `selfloop_rl/qwen4_adapter/qwen4_moe_loop.py` 虽引入了 `HorizonLoRALinear`，但 `LoopedQwen4Moe` **未实际挂载任何 Core/Coda/Router LoRA**；控制 `</think>` 收束与最终读出的 `L28..39`（Coda 12 层）100% 冻结，导致 RL 阶段几乎改不动思考长度。
2. **“LoRA Shortcut（LoRA 捷径）”与“零门控冷启动”双陷阱（关键机理）**
   - **禁止从零门控直接跑纯 RL**：`FourStreamWorkspaceEntry` 与 `GroupedCrossPassMixer` 的门控（`g_state_* / g_mix_* / gamma_* / delta_kappa_*`）默认全 `0` 初始化以保证 Step-0 与原生 `T=1` 比特等价；不经 SFT 直接跑稀疏奖励 RL 会陷入二阶零梯度冷启动。
   - **禁止 SFT Step-0 就把 Core+Coda 全套 LoRA 与零门控一起训**：上游在 Qwen4 上的消融实验（`loopedqwen-next/docs/OPEN_CHANNEL_V4_GUIDE.md`）已证实，若 Step-0 同时放开全部 LoRA（尤其贴近 `lm_head` 的末尾 Readout 层），`~88.8%` 的 NLL 下降会被 LoRA 瞬间吞噬，跨步门控 `|tanh(g_state)|` 仅能张开 `1.0%–1.9%`，模型退化为“披着循环外衣的 `T=1` LoRA”。必须采用 **Two-Stage Channel-First SFT + Frozen Final Readout + Anchor Dropout**，先撑开门控再联合微调 LoRA。
3. **RL 训练器存在 `kl_ref == 0` 死代码缺陷**
   - `scripts/train_qwen4_selfloop.py` 第 293–352 行使用当前步更新前的 `old_logp` 作为 KL 参照，且每步仅执行 1 次 `opt.step()`，反传瞬间 `new_logp == old_logp`，导致 `kl_ref` 及其梯度恒为 `0.00000`（PPO clip 也从未触发）。
4. **在弱基座上对 `T=5` 开 DCSD 导致负向蒸馏**
   - 旧版 `alesha_v3` 的 `T=5` 在 `aime_60 @ 8K` 上比 `T=3` 低 `6.66 pp`（`71.67%` vs `78.33%`）。拿更弱的 `T=5` 当教师蒸馏 `T=3` 反而拖累长程推理。后续必须先在 SFT 训齐 `T ∈ {2, 3, 4}`，且 RL 中仅当实测 `T_teacher > T_student` 严格更强、并对教师自身验证通过/置信度更高的样本才启用条件 DCSD。
5. **数据过易、训练量过小、缺失 Coding 闭环**
   - 原 `train_math_mix_6000.jsonl` 对 35B 过于简单（batch 均值 `acc=94%–95%`、`avg_think=600–700`），且 `target_think_tokens=700` 过松，40 步仅覆盖 160 题，且完全没有可验证 Coding 数据与单测沙盒 reward。

---

## 2. 集群资源、代码仓与数据盘点

### 2.1 算力与硬性运维红线
- **可用 GPU**：共 **16×96GB H20**（`gpu8`: 8×H20，`gpu4`: 4×H20，`gpu4s`: 4×H20），统一通过 `~/.ssh/gpu_exec.sh <host> "<cmd>"` 执行；中转跳转机 `devcloud`（`9.134.195.225`）直连外网与 Ceph。
- **【红线】严禁 kill / 重启 / 干扰三台 GPU 机上的占卡守护进程**（每卡常驻约 `1.17–1.27 GiB` 显存的 occupancy 进程）。
- **显存拓扑**：将 `40.96 GB` layer-1 PLE N-gram 表驻留主机 CPU RAM 后，单张 96GB H20 可装入完整 `Qwen4-35B-A3B` 推理（约 `~66.8 GiB`）；推理与采样使用 `--gpus_per_replica 1`（最高 16 路并发），带梯度训练（SFT/RL）优先使用 `--gpus_per_replica 2`（双卡流水线 `split_layer=20`，每卡剩余 `~55–60 GiB` 显存；或 SFT 卸载 Prelude/PLE 后支持单卡训练）。
- **远端 Python 环境**：`/root/envs/qwen4_loop/bin/python`（已装 `transformers>=5.26.0`, `fla-core`, `einops`, `math-verify`）。
- **本地模型缓存**：三台 GPU 机均已有 `/root/models_cache/Qwen4-35B-A3B`。

### 2.2 仓库与路径约定
- **主代码库**：本地 `/Users/xuming/Documents/Codes/selfloop-rl`；Ceph 镜像 `/apdcephfs_qy3/share_7435715/flemingxu/nlp/selfloop-rl/`。
- **上游参考实现**：`/Users/xuming/Documents/Codes/loopedqwen-next`（重点参考 `src/looped_qwen_next/{model.py,loop_math.py}` 与 `scripts/train_fp8_sft.py` 中的 `HorizonLoRALinear`、`LoRARouterWrapper`、`chunked_head_ce_kl_stop`、`DualCursorPackedScheduler` 与 `evaluate_validation_ablations`）。
- **实验工作目录**：Ceph `/apdcephfs_qy3/share_7435715/flemingxu/nlp/exp/loop_reasoning_exp/`，本方案所有新运行统一落盘到 `runs/selfloop_35b_a3b/` 与 `results/selfloop_35b_a3b/`（**严禁修改 `paper/` 下任何 TeX 文件**）。

### 2.3 数据集盘点与待补清单
- **已有 Math 数据（Ceph `.../loop_reasoning_exp/data/`）**：
  - 训练源：`train_math_mix_6000.jsonl`、`dapo_math_17k.parquet`（355 MB）
  - 评测集：`eval_240.jsonl`、`math500_all.jsonl`、`gsm8k_all.jsonl`、`aime24.parquet`、`aime25.parquet`
- **待补充 Coding 数据（Phase 0 在 `devcloud` 拉取落 Ceph `data/code/`）**：
  - **Coding 评测集（3 套，全部带可执行单测）**：
    1. `humaneval_plus_test.jsonl`（EvalPlus `HumanEval+`, `n=164`）
    2. `mbpp_plus_test.jsonl`（EvalPlus `MBPP+`, `n=378`）
    3. `livecodebench_v5_v6_test.jsonl`（`livecodebench/code_generation_lite`，过滤近期未污染年份子集，含标准 stdin/stdout 与函数式单测，`n=150~300`）
  - **Coding 训练池（可验证单测，与评测严格去重）**：
    - 从 `KodCode-V1` / `TACO-verified` / `APPS` / `PrimeIntellect/verifiable-coding-problems` / `OpenCodeReasoning`（带 unit tests 子集）筛选 **Python 可执行、单测 ≥ 5 个、100% 剔除与 HE+/MBPP+/LCB 重叠题** 的约 `8,000–12,000` 道算法与工程题，统一落盘为标准 JSONL schema：
      ```json
      {"id": "code_0001", "suite": "code", "source": "taco", "difficulty": "medium", "problem": "...", "entry_point": "solve", "test_code": "...", "test_imports": [], "io_mode": "stdio_or_assert"}
      ```

---

## 3. 核心架构重构：`LoopedQwen4Moe` v2（100% 兼容旧版）

### 3.1 `Qwen4-35B-A3B`（40 层）的精准分段与模块挂载

`Qwen4-35B-A3B`（`qwen4_moe`）共 40 层（`L0..39`，`hc_count=4`, `hidden_size=2048`，每 4 层为 3 层 `linear_attention` GDN + 1 层 `indexed_attention` QSA，256 Routed Experts + 1 Shared Expert，`ple` 位于 Prelude 内）：

| 层区间 | 角色 | 挂载的可训组件 | 激活条件（防作弊红线） |
| :--- | :--- | :--- | :--- |
| **`L0..11`** (12L) | Prelude + PLE | **100% 冻结** | 恒定冻结；SFT 阶段可离线提取 Boundary-12 Anchor 后整段卸载 |
| **`L12..27`** (16L) | Recurrent Core | 1. `FourStreamWorkspaceEntry` (`rank=128`, `delta_rms_match=True`)<br>2. `GroupedCrossPassMixer`（`mixer_layers=(15,19,23,27)` 或扩展到 8 层 `(13,15,17,19,21,23,25,27)`，`mixer_source="core_exit"`, `delta_rms_match=True`）<br>3. Core `HorizonLoRALinear` (`lora_rank=16`, `per_pass_conditioning=True`)：挂在 GDN (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`)、QSA (`q_proj, k_proj, v_proj, o_proj`) 与 `mlp.shared_expert` (`gate_proj, up_proj, down_proj`)<br>4. 可选 Core MoE Router `LoRARouterWrapper` (`gate_lora_rank=8`) 挂在 `mlp.gate` | **Pass 0 严格关闭（`active=False`）**；仅额外循环步 `p >= 1`（`pass 1..T-1`）激活，传入 `(p_eff, r_eff)` |
| **`L28..35`** (8L) | Early Coda | Coda `HorizonLoRALinear` (`coda_lora_rank=16`, `max_extra_passes=0`)：挂在 GDN + QSA + `mlp.shared_expert` | **仅 `T > 1` 或显式 `control_t1=True` 激活**；常规 `T=1` 严格关闭 |
| **`L36..39`** (4L) | Final Readout Coda | - **Phase 1 (SFT)：100% 冻结**（防 LoRA 捷径吞噬循环梯度）<br>- **Phase 2 (RL)：可选解冻 Attention LoRA**（`coda_lora_layers: 8 → 12`，`rank=16`），专门用于调整 `</think>` 终止分布与长度压缩 | 同上，仅 `T > 1` 或 `control_t1=True` 激活 |
| **全部 40 层** | 256 Routed MoE Experts & PLE & `embed_tokens` & `lm_head` | **100% 冻结**（防 MoE 路由坍塌、控显存与通信量） | 恒定冻结 |

- **循环深度配置**：`max_trained_passes = 4`（原生覆盖 `T=2, 3, 4`，`max_passes = 8`），彻底解决旧版 `max_trained_passes=3` 导致 `T=4/5` 越界退化的问题。
- **参数与显存预算**：
  - 桥接层（Entry + 4 Mixers）：`12.8M`（若 8 Mixers 约 `22.3M`）
  - Core `L12..27`（16L，Attention/GDN + SharedExpert `r=16` + Router `r=8`）：约 `~52M`
  - Early Coda `L28..35`（8L，Attention/GDN + SharedExpert `r=16`）：约 `~25M`（RL 若放开 `L36..39` Attention LoRA 仅增 `~3.5M`）
  - **总计约 `~90M–105M` 可训参数**（仅占 35B 骨干的 **`~0.28%`**），BF16 权重 + FP32 AdamW 状态额外占用仅 **`~1.5 GiB` 显存**，safestensors 导出文件约 `~360 MB`（FP32）或 `~180 MB`（BF16）。

### 3.2 `selfloop_rl/qwen4_adapter/` 具体代码改造清单

1. **`selfloop_rl/qwen4_adapter/qwen4_moe_loop.py`**：
   - 新增 `LoRARouterWrapper`（复用 `loopedqwen-next/src/looped_qwen_next/model.py` 实现，包装 `layer.mlp.gate`）；
   - 在 `LoopedQwen4Moe.__init__` 中根据 `loop_cfg.lora_rank`、`loop_cfg.coda_lora_rank`、`loop_cfg.coda_lora_layers`、`loop_cfg.gate_lora_rank`、`loop_cfg.coda_gate_lora_rank` 自动挂载 `HorizonLoRALinear`（使用 `GDN_LORA_SITES`、`QSA_LORA_SITES`、`SHARED_MLP_LORA_SITES`）；**当所有 rank 为 0 时行为与旧版 100% 一致**；
   - 在 `forward_from_anchor` 与 `BatchedLoopedQwen4MoeGenerator._step_forward` 中正确管理 `_set_core_lora_state(active, p_eff, r_eff)` 与 `_set_coda_lora_state(active)`，**特别注意在 `grad_checkpoint` 闭包内部重新绑定 `(p_eff, r_eff)` 与 Coda LoRA 状态**，避免反向重算读到最后一个 pass 的脏上下文；
   - 为 `forward_from_anchor`、`forward` 与 `BatchedLoopedQwen4MoeGenerator`（`_step_forward` / `generate_batch`）同步增加关键开关（确保训练、前向与采样生成口径一致）：
     - `control_t1: bool = False`（单遍 `T=1` 但激活 Core `p=0, r=0` + Coda LoRA，用于无循环同参对照）；
     - `anchor_only: bool = False`（在 `delta_rms_match=True` 时将 `workspace_entry` 返回纯 `anchor` 并关闭 `cross_pass_mixers`，剥离整个跨步桥接并保留多遍 LoRA，用于测量 `bridge_state_gain_t2 = nll_anchor_only_t2 - nll_t2`）；
     - `force_carry: bool = False`（用于 Phase 1B 的 `anchor_dropout` 抗捷径正则，仅用于前向训练）；
   - 完善 `all_loop_named_parameters()`、`parameter_groups()`（支持独立 `lora_lr`、`gate_lr_mult`、`scale_lora_by_out_dim`、对所有 gate/norm 参数强制 `weight_decay=0.0`、按层冻结/解冻 helper `set_lora_trainable(core: bool, coda: bool)`）；
   - 补齐 `save_alesha_v3_checkpoint` 与 `infer_loop_config_from_ckpt` 对 `lora_moe_router` / `router_lora_rank` / `coda_router_lora_rank` 的序列化与形状推断；完善 `load_loop_checkpoint` 与 `from_checkpoint`（暴露 `strict: bool = True` 支持 Phase 1→Phase 2 扩展 `L36..39` Coda LoRA 热加载、显式 shape mismatch 校验、加载后重置每个 `HorizonLoRALinear._eval_b_is_zero = None` 缓存）；
   - 补齐 `export_alesha_v3_state_dict` / `convert_alesha_v3_state_dict` 对 Core/Coda/Router LoRA 键名（`core_steps.*.layer.*.lora_{a,b,pass_delta,rem_delta}`、`coda.*.lora_{a,b}`、`*.mlp.gate.lora_{a,b}`）的完整往返测试。
2. **`tests/test_qwen4_adapter.py` + 静态检查**：
   - 保留现有 2 个 `alesha_v3 (lora_rank=0)` 单测确保零回归；
   - 新增单测覆盖：(a) `lora_rank=16, coda_lora_rank=16, gate_lora_rank=8` 的 Step-0 与 `T=1` 比特等价性；(b) `grad_checkpoint=True` 下多 pass `(p_eff, r_eff)` 梯度正确路由；(c) `control_t1` 与 `anchor_only` 路径隔离性（含 `BatchedLoopedQwen4MoeGenerator._step_forward` 与 `forward` 数值一致性）；(d) `alesha_v3` 格式导出/重载往返 `atol=1e-6` 与 `coda_lora_layers=8->12` 热加载；
   - 每次改动后必须同时跑 `pytest -q` 与 `python ~/.agents/rules/check_ast.py .`。

---

## 4. 分阶段实验与训练方案（Phase 0 → Phase 3）

### Phase 0：补齐 Coding 数据与真实基线对照（预计 1.5–2.5 小时）

#### Step 0.1：拉取并校验 Coding 数据集（`devcloud` → Ceph `data/code/`，~20 分钟）
- 下载并转为统一 JSONL：
  - 评测：`humaneval_plus_test.jsonl`（164）、`mbpp_plus_test.jsonl`（378）、`livecodebench_v5_v6_test.jsonl`（~200）；
  - 训练：`code_train_pool_10k.jsonl`（过滤无单测、超时、与评测集 10-gram / 标题 / 入口函数重名的题目）。
- 编写自检脚本对参考解答跑一遍沙盒执行器（沿用 `scripts/eval_code_ood.py` 逻辑，**修正 `RLIMIT_AS = 8 GiB` + `OPENBLAS_NUM_THREADS=1`** 防止多核主机 OpenBLAS 虚存误杀，见上游 `SCORECARD_QWEN4_35B.md` 第 16 行），确认参考解通过率 `>= 98%`。

#### Step 0.2：扩展 `scripts/eval_qwen4_loop.py` 支持 Coding 评测与 `control_t1` 臂（代码改动 + 单测）
- 新增 `--task {math,code}`：
  - `math`：现有 `math_verify` 判分；
  - `code`：支持 HumanEval+/MBPP+（函数断言）与 LiveCodeBench（stdin/stdout + 函数式）双模式沙盒执行；
- 新增 arm 语法支持 `ctrl_t1:1:0.0:control`（开启 `control_t1=True`）与 `anchor_t3:3:0.0:anchor_only`。

#### Step 0.3：16×H20 并行跑完真实基线摸底（~1.5 小时）
- 机器分配（`--gpus_per_replica 1`，16 路并发）：
  - `gpu8`（8 卡）：原生 `Qwen4-35B-A3B (T=1)` 跑全套 Math（`eval_240 @ 4K`、`aime_60 @ 8K`）与 Coding（`HE+ @ 4K`、`MBPP+ @ 4K`、`LCB @ 8K`）；
  - `gpu4`（4 卡）：旧版 `alesha_v3`（`T=1/3/5`）补齐 Coding 三套评测；
  - `gpu4s`（4 卡）：旧版 `SelfLoop-Qwen4-35B-A3B (s040)`（`T=3`）补齐 Coding 三套评测。
- **Phase 0 产出**：落盘 `results/selfloop_35b_a3b/baseline_scorecard.json`，锁定后续所有实验的对比锚点（所有新模型必须严格在 Math 与 Coding 双域超越原生 `Qwen4-35B-A3B (T=1)`）。

---

### Phase 1：重训强 Loop SFT 基座 —— Two-Stage Channel-First Multi-Depth SFT（预计 18–26 小时）

本阶段彻底替换弱 `alesha_v3` 基座，从原生 `Qwen4-35B-A3B` 零偏置出发，训练真正具备 `T=1 < T=2 < T=3 <= T=4` 单调增益与 Math+Coding 双域能力的新 Loop 基座 `ckpt_sft_35b.safetensors`。

#### Step 1.1：构造高质量 Math + Coding 紧致 SFT 蒸馏集（~4–6 小时，16×H20 并发采样）
- **新增脚本**：`scripts/build_qwen4_sft_dataset.py`
- **数据来源与配比（目标精选 `16,000–24,000` 条 verified 轨迹，覆盖 ~40M–60M tokens）**：
  1. **高难 Math（~50%，`8k–12k` 条）**：从 `dapo_math_17k.parquet` + `train_math_mix_6000.jsonl`（剔除过易短题）采样；
  2. **可验证 Coding（~45%，`7k–11k` 条）**：从 `code_train_pool_10k.jsonl` 采样；
  3. **General / Tool Anchor（~5%，`1k` 条）**：保留少量通用指令与短回复轨迹，防止语言分布漂移。
- **Rejection Sampling 紧致筛选策略**（避免把冗长废话蒸馏进新基座）：
  - 用原生 `Qwen4-35B-A3B (T=1)` 在 `temperature=0.7, top_p=0.95, max_new_tokens=6144`（难题 `8192`）下每题采样 `k=4` 条（16×1-GPU 并行；优先使用 `vLLM` / 推理引擎批量采样，若环境未就绪则回退到 `BatchedLoopedQwen4MoeGenerator`）；
  - 仅保留 **Verifier 100% 通过（`math_verify=True` 或全部单测通过）且有完整 `</think>` 闭合（无截断）** 的轨迹；
  - 对有多条正确轨迹的题目，**优先挑选 `<think>` 长度最短的那条（Shortest-Correct Selection）**，天然给新基座注入“高质量且紧致”的先验；
  - 同时顺手将本次采样的每题通过率 `pass_rate` 与 `mean_think_tokens` 落盘，**直接复用产出 Phase 2 的 RL 难题过滤池（省去重复采样 1 小时）**！
  - 划分 `500` 条（250 Math + 250 Code）作为固定 **Held-out Validation Set**，专用于 SFT 期间计算 `nll_base_t1 / nll_t2 / nll_t3 / nll_t4 / nll_anchor_only_t2`。

#### Step 1.2：离线 Boundary-12 Anchor 缓存（可选加速，~1.5 小时，强烈推荐）
- 由于 `L0..11`（Prelude + 40.96 GB PLE）在 SFT 中 100% 冻结，可参考 `loopedqwen-next/scripts/produce_fp8_anchors.py`，对 SFT 训练集运行一遍 `produce_boundary_anchor` 缓存 `[L, 8192]` BF16 边界张量（或采用在线 2-GPU 流水线直接跑 `L0..11 no_grad` + `L12..39` 训练）。
- **工程权衡**：若磁盘（本地 NVMe `/tmp` 或 Ceph）空间充裕（20k 条 × 平均 2K tok × 16 KB ≈ `~640 GB`），优先选子集缓存或按 shard 滚动缓存；若磁盘紧张，直接用 **8×H20（4×2-GPU 流水线）在线 `no_grad` 算 `L0..11`**（`L0..11` 无梯度仅占总步时 `<12%`，实现更简单且零磁盘压力）。

#### Step 1.3：Two-Stage Channel-First Multi-Depth SFT（新增 `scripts/sft_qwen4_loop.py`，~12–16 小时）

完全吸收上游 `OPEN_CHANNEL_V4_GUIDE.md` 实证经验，结合本仓 2-GPU pipeline（单条轨迹 + 梯度累积 + `gloo` DP `all_reduce`，避免跨文档未隔离的 packed 污染，并在冒烟阶段实测 `T=4` 显存与单步耗时以校准总耗时），采用 **两阶段通道优先 + 防捷径组合损失**：

- **总训练损失**（`ChunkedHeadCEKLStop`，512-tok 分块计算 248k 词表防显存暴涨）：
  $$\mathcal{L}_{\text{SFT}} = \mathcal{L}_{\text{CE}}^{\text{sqrt}}(T) + \lambda_{\text{kl}} \, \mathrm{KL}_{\text{top128}}\!\big(p_{T=1}(s_0) \,\|\, p_T\big) + \lambda_{\text{stop}} \, \mathrm{KL}_{\text{Bern}}\!\big(p_{\text{stop}}^{(s_0)} \,\|\, p_{\text{stop}}^{(T)}\big) + \lambda_{\text{prog}} \, \mathcal{L}_{\text{prog}}(T)$$
  其中：
  - $\mathcal{L}_{\text{CE}}^{\text{sqrt}}(T)$：按 `1 / sqrt(n_sup)` 加权的响应 token 交叉熵（平衡短轨迹与长推理轨迹）；
  - $\mathrm{KL}_{\text{top128}}$：在线 `s_0`（`T=1` 冻结参考）Top-128 logit KL（`lam_kl = 0.15`，防止偏离预训练语言能力）；
  - $\mathrm{KL}_{\text{Bern}}$：对 `</think>`（`248069`）与 `<|im_end|>`（`248046`）的 Bernoulli 终止概率校准（`lam_stop = 0.10`）；
  - $\mathcal{L}_{\text{prog}}(T)$：**渐进深度 Margin 损失**，要求对 `<think>` 与答案区间的单步均值 NLL 满足 $\mathcal{L}_{\text{CE}}^{(T)} + m \le \text{sg}[\mathcal{L}_{\text{CE}}^{(T-1)}]$（`prog_w_d1 = 0.25, prog_m_d1 = 0.015`, `prog_w_prev = 0.15, prog_m_prev = 0.008`），强制每个额外 pass 贡献真实 NLL 下降。

- **两阶段调度（共 450 优化步，有效 batch = `32–48` 条轨迹/步 ≈ `~80k–100k` tokens/步，总计 `~40M` supervised tokens）**：

| SFT 子阶段 | 步数 | 可训模块 | 循环深度采样 | 关键超参 | 验收 Gate（不通过立即停机诊断） |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **Stage 1A：Channel-First 通道热身** | `1–150` | **仅 `workspace_entry` + `cross_pass_mixers`**（Core/Coda/Router LoRA 100% 冻结在 `0`） | 随机采样 `T ∈ {2, 3, 4}`（比例 `0.2 / 0.5 / 0.3`） | `lr = 2.5e-4`, `gate_lr_mult = 12.0` (`g_state` peak `3e-3`), `delta_rms_match = True`, `warmup = 20`, `wd = 0.01`（gate/norm 强制 `0.0`） | Step 150：`mean|tanh(g_state)| >= 0.15`；Held-out NLL 满足 `nll_t4 <= nll_t3 < nll_t2 < nll_base_t1`，且 `nll_base_t1 - nll_t3 >= 0.015` nats |
| **Stage 1B：Anti-Shortcut 联合精炼** | `151–450` | 解冻 **Core `L12..27` LoRA (`r=16`) + Router LoRA (`r=8`) + Early Coda `L28..35` (`r=16`)**；**`L36..39` 保持冻结** | 随机采样 `T ∈ {2, 3, 4}`（比例 `0.2 / 0.5 / 0.3`） | `bridge_lr = 1.5e-4`, `lora_lr = 3e-5`（`phase_b_lora_warmup = 15`），**`anchor_dropout = 0.25`**，`lam_kl = 0.15`, `prog_w_d1 = 0.25` | Step 450：同深度 `state_gain_t2 = nll_anchor_only_t2 - nll_t2 >= +0.015` nats（并同步监测 `state_gain_t3` 与 `nll_control_t1 - nll_t3`）；端到端评测 `eval_240` 与 `HE+/MBPP+/LCB` 上 `T=3` 严格超越原生 `T=1`（目标 `Math >= +1.5 pp`、`Code >= +2.0 pp`）且 `T=4` 不崩塌 |

> **备用加速说明**：若 Stage 1A 在 Step 75 检测到 `loop_gain_t2 < 0.008` nats（早停门控），检查 `delta_rms_match` 梯度范数与 `gate_lr_mult`（可升至 `15.0`）；确认无代码 bug 后再续跑。

---

### Phase 2：Math + Coding 双域两阶段 SelfLoop-RL 与严谨对照（预计 28–40 小时）

#### Step 2.1：RL 训练器与奖励模块的 5 项必改基础设施

1. **修复 `kl_ref` 真实参考锚点（`scripts/train_qwen4_selfloop.py`）**：
   - 新增 `--ref_ckpt`（Stage 2A 默认指向 Phase 1 的 `ckpt_sft_35b.safetensors`；Stage 2B 必须显式传入 Stage 2A 最优 ckpt）。将参考 adapter 权重常驻 CPU 内存（仅 `~360 MB`，零 GPU 显存占用）。
   - 在 Step 3 `prepared` 阶段，先备份当前策略权重再临时加载 `ref_ckpt`（**对于 `ref_ckpt` 中缺失的新扩展层如 `L36..39` Coda LoRA，必须显式置 `lora_b = 0` 并清空 `_eval_b_is_zero` 缓存**）前向 1 遍算出真实 `ref_logp`，随即完整恢复当前策略权重进入反向传播；
   - 支持 `--ppo_epochs 2`（对每步 rollout 拆 2 个 mini-batch 或做 2 轮更新），让 `eps_low=0.2, eps_high=0.28` 的不对称 Clip-Higher 真正生效。
2. **Math + Coding 双域 Verifier（`selfloop_rl/rewards.py`）**：
   - 新增统一入口 `verify_rollout(item, response_text)`：
     - `suite == "math"`：`check_math_main`（`math_verify`）；
     - `suite == "code"`：异步提交到 `ProcessPoolExecutor` 安全沙盒执行器（`RLIMIT_AS=8GB`, `CPU=6s`, `OPENBLAS_NUM_THREADS=1`），**仅全单测通过给 `1.0`，否则 `0.0`**（严格二值，杜绝部分通过刷分 reward hacking）。
3. **分域自适应长度靶区（`selfloop_rl/rewards.py`）**：
   - 升级 `compute_selfloop_rewards`，支持按样本 `difficulty` / `suite` 覆盖 `target_think_tokens` 与 `len_ramp_tokens`：
     - `math_standard` / `code_standard`（HE/MBPP/常规 MATH）：`target = 350`, `ramp = 1200`；
     - `math_hard` / `code_hard`（DAPO Hard / AIME / LCB / TACO Hard）：`target = 850`, `ramp = 2400`；
     - 保持 `adv_norm = "std"`, `len_alpha = 0.35`, `len_beta = 0.35`, `min_correct_reward = 0.55`, `max_correct_reward = 1.35`, `unclosed_correct_reward = 0.25`。
4. **离线难度过滤池（`data/train_35b_hard_4000.jsonl`）**：
   - 直接复用 Step 1.1（或用 Phase 1 新 SFT 基座 `T=3` 补跑 `k=4`）的采样统计，按 **Math 50% + Code 50%** 构建约 `3,000–4,000` 道训练难题池：
     - 剔除过易饱和题：`pass_rate == 1.0` 且 `mean_think_tokens < 500`；
     - 剔除全错死题：`pass_rate == 0.0` 且全部截断；
     - 保留 `0 < pass_rate < 1.0`（核心精度提升池）以及 `pass_rate == 1.0` 且 `mean_think_tokens >= 600`（专门提供思考压缩梯度的长思考池）。
5. **条件正向 DCSD 门控（杜绝负向蒸馏）**：
   - 当 `--distill_weight > 0` 且 `ut_t > ut_s`（本方案用 **`T_teacher = 4 → T_student = 3`**，因 `T=4` 已在 Phase 1 充分训练）时：
     - 仅在 **Phase 2A 结束后实测确认 `T=4` 严格优于 `T=3`** 才于 Stage 2B 开启；
     - 对每条候选样本增加门控：仅当该样本本身正确 **且** 教师在响应上的平均 log-prob 高于学生（`mean_logp_t > mean_logp_s`）时才加入 `distill_weight * dcsd_kl`。

#### Step 2.2：主实验两阶段课程 SelfLoop-RL（`SelfLoop-Qwen4-35B-A3B` v2）

> **RL 阶段 Coda 收束放开**：从 Phase 1 的 `ckpt_sft_35b.safetensors` 加载权重后，将 `coda_lora_layers` 从 `8` 扩展到 **`12`（`L28..39` 全段 Coda）**，新放开的 `L36..39` 挂 `B=0` 零初始化 Attention/GDN LoRA（`rank=16`），确保 Step 0 与 SFT 基座 100% 数值等价，同时赋予模型在 RL 中直接优化 `</think>` 提前收束的能力。

| RL 阶段 | 步数 & 有效 Batch | 长度与奖励配置 | 深度与 DCSD | 超参 | 目标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 2A：Accuracy & Depth Push** | `80 steps` × `8 prompts/step`（4×2-GPU，每副本 `prompts_per_replica=2`）× `group_size=6` = `48 rollouts/step`（共 640 难题） | **`--no_short` 轻长度模式**（仅保留 `unclosed_correct_reward=0.25` 治截断，不强压长度）；`max_new_tokens=6144`, `max_seq_len=8192` | `T_s = 3`（可按 **prompt 组粒度** 20% 混采样 `T_s = 4`，组内不混深度，并在 `prepared` 中逐条记录 `num_passes`），**`distill_weight = 0.0`** | `lr = 3e-5`, `lora_lr = 4e-5`, `gate_lr_mult = 5.0`, `beta_kl = 0.003`（锚定 Phase 1 SFT）, `ppo_epochs = 2` | 把 Math（AIME / MATH-500）与 Coding（LCB / HE+ / MBPP+）准确率推到新高，验证 `T=4 >= T=3` |
| **Stage 2B：SelfLoop 紧致化 + 条件 DCSD** | 从 Stage 2A 最优 ckpt 续训 `80–100 steps` × `8 prompts/step` × `group_size=6`（共 640–800 难题） | **启用分域 Short-GRPO**（常规 `target=350, ramp=1200`；难题 `target=850, ramp=2400`）；`max_new_tokens=4096`（25% 难题保留 `6144`） | `T_s = 3`，若 Stage 2A 满足 `T=4 > T=3` 则开 **`T_t = 4 → T_s = 3` 条件 DCSD (`0.04`)**，否则保持 `0.0` | `lr = 2e-5`, `lora_lr = 3e-5`, `beta_kl = 0.005`（`--ref_ckpt` 显式锚定 Stage 2A ckpt）, `ppo_epochs = 2` | 在守住甚至微升 Stage 2A 8K 准确率的前提下，把 Math+Code `<think>` 压降 **`-20% ~ -35%`** |

#### Step 2.3：必做对照实验（科学回答「Loop vs No-Loop」与「SFT+RL vs 纯 RL」）

利用 `gpu4` 与 `gpu4s` 与主实验并行推进，严格控制同数据、同 LoRA 规模、同奖励函数：

| 对照臂 | 起点与配置 | 机器分配 | 验证的独立科学问题 |
| :--- | :--- | :---: | :--- |
| **Arm-1：Stock `T=1`**（Phase 0 已有） | 原生 `Qwen4-35B-A3B` 无修改 | 已有 | 无任何适配器的零基线 |
| **Arm-2：`Control-NoLoop` (`T=1` + 同参 LoRA Short-GRPO)** | 原生 `Qwen4-35B-A3B` 挂完全相同位置与秩的 LoRA（`control_t1=True`，无 `workspace_entry/mixers`；与主线严格对称：**SFT-T1 仅训 `L12..35`，RL 再解冻 `L36..39`**），经同等数据 SFT-T1 + 同等步数 Short-GRPO | `gpu4`（4×1-GPU 或 2×2-GPU，`T=1` 比 `T=3` 快 `~2.5×`） | 回答“不走循环架构，直接在原生 35B MoE 上用同参 LoRA 跑 SFT+Short-GRPO 能到多少？”——直接量化 SelfLoop 架构净红利 |
| **Arm-3：`Control-PureRL`（无新 SFT / 极短热身直接 RL）** | 在 `alesha_v3`（或 50 步极短纯门控热身）上挂相同 `L12..39` LoRA，**跳过 Phase 1 强 SFT**，直接跑同等步数 Math+Code Short-GRPO（关闭负向 `T=5` DCSD） | `gpu4s`（2×2-GPU） | 回答“重训强 Loop SFT 基座再 RL” vs “弱基座/极短热身纯 RL” 在 Math+Code 精度、压缩率与 8K 泛化上的差距 |
| **Arm-4：`SelfLoop-Qwen4-35B-A3B v2 @ control_t1`（纯推理消融，0 训练成本）** | 加载最终 `SelfLoop-Qwen4-35B-A3B` v2 权重，但推理时强制 `control_t1=True` 关断跨步通道 | Phase 3 顺手测 | 同权重剥离 LoRA 静态贡献，验证多步隐式循环的纯因果增益 |

---

### Phase 3：统一评测、统计显著性验证与模型发布（预计 4–6 小时）

#### Step 3.1：全套同口径评测矩阵（16×1-GPU 并行）
所有实验臂在**完全一致的 prompt 模板、贪心解码（`temperature=0.0`，AIME/LCB 额外补 `avg@3 @ temp=0.6` 降低小样本方差）、与上限预算**下评测：

1. **Math 套件**：
   - `eval_240 @ 4096`（GSM8K 80 + MATH-500 100 + AIME24/25 60）
   - `MATH-500 @ 4096`（全集 `n=500`）
   - `aime_60 @ 8192`（AIME24+25 全集 `n=60`）
2. **Coding 套件**：
   - `HumanEval+ @ 4096`（`n=164`）
   - `MBPP+ @ 4096`（`n=378`）
   - `LiveCodeBench v5/v6 @ 8192`（`n=150~300`）
3. **因果深度扫描**：对 `SelfLoop-Qwen4-35B-A3B` v2 跑 `T = 1, 2, 3, 4, 5` 完整深度曲线，同时输出配对 **McNemar exact p-value** 与 **1000-resample Bootstrap 95% CI**。

#### Step 3.2：SOTA 验收标准（Go / No-Go 发布门禁）

| 指标 | 原生 `T=1` / 旧 `s040` 参考 | **`SelfLoop-Qwen4-35B-A3B` v2 发布门槛（`T=3/4`）** |
| :--- | :---: | :--- |
| `eval_240 @ 4K` Acc | `88.33%` / `89.17%` | **`>= 91.5%`**（较原生 `T=1` 提升 `>= +3.0 pp`，且严格高于 `Control-NoLoop`） |
| `eval_240 @ 4K` `avg_think` | `840.4` / `793.1` | **`<= 620` tokens**（压缩 **`>= 22%`**，`</think>` 完结率 `>= 93%`） |
| `aime_60 @ 8K` Acc | `76.67%` / `78.33%` | **`>= 81.67%`**（`>= +5.0 pp` vs 原生 `T=1`，且 `T=4` 不低于 `T=3`，tokens 降 `>= 15%`） |
| Coding（`HE+` / `MBPP+` / `LCB`） | Phase 0 实测锚点 | **3 项宏平均较原生 `T=1` 提升 `>= +3.0 pp`**，且 `avg_think` 压缩 **`>= 20%`** |
| 因果深度与防作弊检验 | 旧版 `Δ(T=3 - T=1) = +0.00 pp` | **`T=3/4` 严格超越自身 `control_t1`（同权重关通道）与 `Control-NoLoop`**，McNemar `p < 0.05`（全池汇总） |

#### Step 3.3：仓库更新与 HF 发布（达标后执行）
- 先在 [`shibing624/SelfLoop-Qwen4-35B-A3B`](https://huggingface.co/shibing624/SelfLoop-Qwen4-35B-A3B) 打 `v0.1.0-paper` tag 保留旧版 `12.8M` 论文权重；
- 确认新权重达标后，将新权重与 `config/meta.json` 及完整双语 Model Card（YAML 头部显式声明 `base_model: Qwen/Qwen4-35B-A3B`，注明 `v0.1.0-paper` 对应论文 12.8M 版）替换发布到 **`shibing624/SelfLoop-Qwen4-35B-A3B`** `main`；
- 更新 `selfloop-rl` 仓库的 `README.md`、`README_zh.md`、`docs/guides/benchmarks.md`、`docs/guides/training.md`、`docs/models.md` 与 `CHANGELOG.md`（**不改动 `paper/` TeX**）。

---

## 5. 16×H20 集群排期、耗时估算与止损预案

### 5.1 总排期表（端到端约 `2.5–3.5 天`）

| 阶段 | 机器分工 | 预计耗时 | 关键风险与应对 |
| :--- | :--- | :---: | :--- |
| **代码改造 + Review + 冒烟** | 本地 + `gpu4` 单卡 5 分钟冒烟 | `2–3h` | 每次代码更新后必须先由 `code-review` subagent 审查并修复问题，再过 `pytest` + `check_ast.py` + 远端 2-step 冒烟才跑实验 |
| **Phase 0：Coding 数据 + 基线评测** | `devcloud` + `gpu8/gpu4/gpu4s` 16×1-GPU | `~2h` | 沙盒单测注意 `RLIMIT_AS=8G` 防 OpenBLAS 误超时 |
| **Phase 1.1：Math+Code Rejection Sampling** | `gpu8 + gpu4 + gpu4s`（16×1-GPU 并发） | `~5h` | 若某些 Coding 题采样通过率过低，动态扩充 TACO/KodCode 中等题 |
| **Phase 1.3：Two-Stage Channel-First SFT** | `gpu8`（4×2-GPU 跑主线 SFT）；`gpu4` 并行跑 `Control-NoLoop` SFT-T1 | `~14–18h` | **Step 150 硬门禁**：`mean|tanh(g_state)| < 0.12` 或 `nll_t3 >= nll_t2` 立即停机调 `gate_lr_mult` |
| **Phase 2：两阶段 RL + 对照实验** | `gpu8`（4×2-GPU 跑主线 Stage 2A→2B）；`gpu4` 跑 `Control-NoLoop` RL；`gpu4s` 跑 `Control-PureRL` | `~28–36h` | **Stage 2A Step 40 / Stage 2B Step 40 设中途检查点评测**：若 `aime@8K` 掉点 `> 3 pp` 或 `avg_think` 未降 `> 8%`，立即调 `beta_kl` / `target_think_tokens` / `lora_lr` |
| **Phase 3：全套四臂评测与显著性审计** | `gpu8 + gpu4 + gpu4s`（16×1-GPU 并发） | `~4–5h` | 同脚本同种子全量落盘 JSON + 配对统计表 |

### 5.2 分支止损策略（Stop-Loss）
1. **SFT 阶段止损（Step 150 / Step 300）**：
   - 若 Step 150 门控已充分打开（`>= 0.15`）但 Step 300 解冻 LoRA 后同深度 `state_gain_t2 = nll_anchor_only_t2 - nll_t2` 跌破 `+0.010` nats（发生 LoRA 捷径），立刻回退到 Step 150 权重，调低 `lora_lr`（`3e-5 → 1.5e-5`）、提高 `anchor_dropout`（`0.25 → 0.40`）并维持 `L36..39` 冻结重跑 Stage 1B。
2. **RL 阶段止损（Stage 2B Step 40）**：
   - 若压缩过于激进导致 `aime_60 @ 8K` / `LCB @ 8K` / `HE+` / `MBPP+` 相对 Stage 2A 跌超 `2.5 pp`：调高对应难度档 `target_think_tokens`（如难题 `850 → 1200`、常规 `350 → 500`）与 `beta_kl`（`0.005 → 0.01`）；
   - 若压缩仍不足（`< 10%`）：确认 `L36..39` Coda Attention LoRA 确实在 `opt.param_groups` 且 `grad_norm > 0`，将 `coda_lora` 学习率适当上调至 `6e-5`，并将常规档 `target_think_tokens` 下调至 `300`。
3. **最终科学分支诚实落盘**：
   - 若 `SelfLoop-Qwen4-35B-A3B` v2 在 Math+Code 精度与长度 Pareto 前沿上显著压过 `Control-NoLoop` 与 `Control-PureRL` → 正式替换发布到 `shibing624/SelfLoop-Qwen4-35B-A3B`；
   - 若 `Control-NoLoop` 在压缩率或某一子域打平 → 如实记录分域收益边界（例如高难算法/竞赛推理 vs 常规题），保留全部四臂原始日志以供消融分析。

---

## 6. 给实验 Agent 的执行纪律与规范

1. **代码质量与测试红线**：
   - 禁止滥用 `getattr(self, "_xxx", default)` 猜测属性；禁止过度 `try-except` 吞异常；禁止函数体内 `from x import Y as _Y` 别名导入。
   - **强制 Code Review 门禁**：每次代码更新完成（任何修改 `selfloop_rl/`、`scripts/` 或 `tests/` 后），**必须先调用 `code-review` subagent 对本次代码改动进行完整审查，并将检出的 bug 与隐患全部修复并复验**，严禁跳过 review 直接跑实验。
   - 审查修复通过后，在本地运行 `pytest -q` 与 `python ~/.agents/rules/check_ast.py .`，再在 `gpu4` 单机跑通 **2 步端到端冒烟（含 checkpoint 保存、重载与数值等价校验）**，全部绿灯后才允许提交正式实验或长训任务。
2. **脚本与文件同步规范**：
   - 新写 `.sh` 启动脚本必须以 `#!/usr/bin/env bash` + `set -euo pipefail` 开头，并通过 `bash -n <script.sh>` 语法检查。
   - **代码同步走 Git**：Mac 本地提交并 `git push` 后，在 `devcloud` 上对 Ceph 目录 `/apdcephfs_qy3/share_7435715/flemingxu/nlp/selfloop-rl/` 执行 `git pull` 同步到三台 GPU 机；不要走手写 `scp` 或内联大段 base64 decode。
   - **数据下载与环境复用**：数据集等大文件直接在 `devcloud` 或 GPU 机器上从外网下载落盘到 Ceph / 本地缓存；三台 GPU 机统一复用已装好的 `/root/envs/qwen4_loop/bin/python`（`transformers==5.26.0`、`fla-core==0.6.1`、`math-verify`），**严禁升级 `transformers` 或强装高版本 `vllm`**（高版本存在已知兼容 bug）。
   - 严禁触碰任何占卡守护进程，严禁修改 `loop_reasoning_exp/paper/` 现有 TeX，未经用户明确要求不执行 `git push`。
3. **长任务进度汇报规范（简体中文）**：
   - 每次汇报阶段进度或轮询结果时，**必须同时包含**：
     1. **当前进度**（已完成步数/题数、关键指标如 `acc / avg_think / end_think / nll / state_gain / |tanh(g_state)|`）；
     2. **预计剩余耗时（ETA）**（基于实测单步/单批耗时计算）；
     3. **当前效果与耗时风险**（是否逼近任何 Stop-Loss 门禁或显存/吞吐异常）。
