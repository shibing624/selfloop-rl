# RFC-002：`SelfLoop-Qwen4-35B-A3B` 全局复盘与 v2 最优冲榜方案（SOTA-First）

- **状态**：Draft for Decision（基于 2026-12-18 ~ 2026-12-20 约 48 小时集群实测与代码审计撰写；**不中断当前在跑任务**）
- **取代范围**：在战略排期、评测口径、SFT/RL 训练配方与算力分配上升级替换 `RFC-001-selfloop-35b-a3b.md`；底层 `LoopedQwen4Moe` 代码仓与 `shibing624/SelfLoop-Qwen4-35B-A3B`（保留 HF `v0.1.0-paper` tag）约束不变
- **核心原则**：**SOTA-First，Ablations-Second**——在 17×H20 有限算力下，先把 `Qwen4-35B-A3B` 的 SelfLoop v2 做到真实最强，再补齐严格同口径消融对照

---

## 0. 一句话结论

过去 48 小时不是 SelfLoop 方向不行，而是**执行与资源分配犯了 4 个结构性错误**：
1. **消融过早**：超过 **`~205+ GPU·h`** 烧在了提前并行的 `Control-NoLoop`、`Control-PureRL` 和带 Bug 的评测上，比主线 SFT+Stage 2A 总和（`~154 GPU·h`）还多；
2. **发现一个致命评测 Bug**：全部 `ctrl_t1` 对照评测漏写了第 4 段 `:control`（传成了 `ctrl_t1:1:0.0`），实际跑成了**冻结原生 Stock `T=1`（0 LoRA）**——不仅让 `sft_ctrl_t1`、`s450 ctrl_t1`、`rl_ctrl_noloop_2a` 全部作废，还直接误导上一轮得出了「RL 学习率小 10×、需要暴涨 LR」的**错误归因**；
3. **吞吐量差了 10×–20×**：主线 `gpu8` 纯 PyTorch `BatchedLoopedQwen4MoeGenerator`（叠加 `causal_conv1d_fn` 回退纯 PyTorch）跑 **`14.3 小时` 只采了 `180` 道独特题（`1,080` 条 rollout）**；而 `gpu1-private` 上现成 `vLLM 0.35.0rc1` 单卡 17.8 小时跑完 `2,000 × 4 = 8,000` 条 8K 轨迹；
4. **SFT Stage 1B 与 RL Stage 2B 各自存在真实训练失稳**：SFT Stage 1B 在 Step 151 无预热突开 `anchor_dropout=0.25` 引发 `ce` 从 `0.158 → 0.511` 炸裂；`Control-NoLoop` Stage 2B `Short-GRPO` 发生经典长度惩罚崩塌（`acc: 55% → 0%`，`think: 2255 → 3263` 截断死循环）。

**好消息**：在所有这些噪声和瓶颈之下，主线 SelfLoop（`gpu8`）依然是唯一稳健向上的信号——Stage 1A 纯通道 `Step 150` 在 `math100` / `he50` 上打出 `T=3 → T=4` 正向深度增益（`96% → 99%` / `88% → 92%`），Stage 2A 前 45 步训练准确率稳步爬升 **`74.2% → 77.5% → 78.3% → 80.0%`**（无崩塌），而 `Control-NoLoop` 同期已经掉点并在 Stage 2B 归零。**方向值得坚持，但路线必须升级为 v2。**

---

## 1. 48 小时全局复盘（实测证据与 Bug 清单）

### 1.1 真实基线与当前可信数据盘点（严格区分可信 vs 作废）

#### ✅ 可信基线（`results/baseline_scorecard.json`）

| 模型 | `eval_240` | `MATH-500` | `aime_60 @ 8K` | `HE+` | `MBPP+` | `LCB v5+v6 @ 8K` | `MMLU-Pro dev140` | `GPQA dev60` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock `T=1`** | `87.50%` (`832`) | **`97.00%`** (`453`) | **`78.33%`** (`4045`) | `89.02%` (`232`) | `76.72%` (`363`) | **`52.92%`** (`4005`) | **`79.29%`** (`656`) | `75.00%` (`1547`) |
| **ALESHA `T=3`**（12.8M 旧 SFT） | — | `96.60%` (`419`) | — | **`91.46%`** (`299`) | **`78.31%`** (`343`) | `52.63%` (`3997`) | — | **`80.00%`** |
| **S040 `T=3`**（12.8M 旧 RL） | — | `96.00%` (`443`) | — | **`91.46%`** (`332`) | `77.51%` (`359`) | `50.88%` (`3907`) | `78.57%` (`662`) | `76.67%` (`1546`) |

> 关键洞察：**`MATH-500`（`97.0%`）和 `HE+`（`89.0%`）已接近天花板，主战场在 `aime_60`（`78.3%`, `4045 tok`）、`LCB v5/v6`（`52.9%`, `4005 tok`, 截断率 `~40%`）、`MBPP+`（`76.7%`）和 `GPQA`（`75.0%`）。** 用 `max_new_tokens=4096` 做 RL 直接截断了最核心提分题的学习信号。

#### ✅ 可信的 v2 阶段性实测

| 模型 / 节点 | `math500_dev100` | `he_plus_dev50` | `aime_60 @ 8K` | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| `sft_v2 Step 150` `T=3`（纯通道） | `96.0%` (`357`) | `88.0%` (`199`) | `76.67%` (`3902`) | `mean\|tanh(gs)\|=0.037`, `lora_b_rms=0` |
| `sft_v2 Step 150` `T=4`（纯通道） | **`99.0%`** (`345`) | **`92.0%`** (`269`) | `75.00%` (`3574`) | 同权重 `T=3→4`：`math +3pp`, `he +4pp` |
| `sft_v2 Step 450` `T=3`（Stage 1B 后） | **`99.0%`** (`379`) | `88.0%` (`310`) | `75.00%` (`3605`) | `nll_t3=0.18925` 差于 s150 `0.18173` |
| `sft_v2 Step 450` `T=4`（Stage 1B 后） | `95.0%` (`374`) | `88.0%` (`246`) | `73.33%` (`3413`) | `ce` 曾炸到 `0.511` |
| `mainline Stage 2A s030` `T=3/T=4` | 评测中 | `88.0% (248)` / `90.0% (266)` | 评测中 | `end_think=98%`，确认 RL 已真实改变行为 |

#### ❌ 作废的评测数据（必须撤回，不得引用）

| 评测文件 | 实际跑了什么 | 证据 |
| :--- | :--- | :--- |
| `p1_gate_ctrl_{math100,he50,aime60}.json` | **Stock `T=1`（0 LoRA）** | JSON 中 `"mode": "normal"`（漏传 `:control`） |
| `p1_gate_s450_*.json` 中的 `ctrl_t1` 臂 | **Stock `T=1`（0 LoRA）** | JSON 中 `"mode": "normal"` |
| `p2_noloop_2a_s{010,020,030,050}_aime60.json` | **同一份 Stock `T=1` 跑了 4 遍** | 4 个文件 `mode="normal"`，且结果逐位相等（`76.67% / 3590.6 / 78.3%`） |

**直接纠正**：上一轮汇报中据此推导出的结论——*「当前 RL 学习率太小、不足以翻转任何 argmax，需要上调 10× 学习率」*——**完全错误，正式撤回**。事实是 `lora_b` 权重正常训练、主线 `s030` 在 `he50` 上输出长度已从 `198.9 → 247.8`、`end_think` 从 `100% → 98%`，说明 `lr=3e-5, lora_lr=4e-5` 是有效工作的；**盲目暴涨 10× LR 只会直接打爆训练。**

---

### 1.2 算力账本：为什么两天后 SOTA 进度反而落后了？

| 任务 | 节点（卡数） | 实测耗时 | GPU·h | 产出有效性 |
| :--- | :--- | :---: | :---: | :--- |
| Phase 1.3 主线 SFT (`sft_v2_35b`) | `gpu8` (8) | `5.06h` | `40.5` | ✅ 有效（拿到 `s150` 锚点） |
| Phase 1.3 Gate Eval (`s150` vs `s450`) | `gpu8` (8) | `5.13h` | `41.0` | ⚠️ 半无效（`s450 ctrl_t1` 臂作废） |
| **Phase 2 主线 Stage 2A (`45/60` 步)** | `gpu8` (8) | **`14.3h`+** | **`114.4`+** | ✅ 有效但仅覆盖 **180 道题**（吞吐瓶颈） |
| `Control-NoLoop` SFT-T1 | `gpu4` (4) | `5.25h` | `21.0` | ⏸️ **过早消融** |
| `Control-NoLoop` Gate Eval | `gpu4` (4) | `0.82h` | `3.3` | ❌ **Bug 作废** |
| `Control-NoLoop` RL `2A` | `gpu4` (4) | `7.47h` | `29.9` | ⏸️ **过早消融**（且还没真正评测过） |
| `Control-NoLoop` RL `2B` | `gpu4` (4) | `8.05h` | `32.2` | ❌ **策略崩塌到 0%** |
| `Control-NoLoop` `2A` ckpt 遴选 | `gpu4` (4) | `1.68h` | `6.7` | ❌ **Bug 作废**（4 遍 Stock） |
| `Control-PureRL` 首次慢配置中止 | `gpu4s` (4) | `~4.5h` | `~18.0` | ❌ 吞吐配置失误作废 |
| `Control-PureRL` fast `2A` | `gpu4s` (4) | `27.17h` (log sum) / `~15.5h` wall | `~62.0` | ⏸️ **过早消融** |
| `Control-PureRL` `2B`（进行中） | `gpu4s` (4) | `~3h`+ | `~12.0`+ | ⚠️ 高崩塌风险 |

> **小结**：提前并行消融 + Bug/崩塌返工已经吃掉了 **`~205+ GPU·h`**（占总投入一半以上）。如果这 `205 GPU·h` 全集中砸在主线 SOTA（16×H20 统一调度 + 修好 `vLLM` / `causal_conv1d`），今天中午我们应该早就拿到了一个覆盖 **1,000+ 独特难题**的强 SelfLoop v2 最终权重，而不是才刚跑到 `180` 题。

---

### 1.3 已定位的 7 个代码/配方/数据根因

1. **Bug #1：`eval_qwen4_loop.py` 静音模式陷阱**（`scripts/eval_qwen4_loop.py:158`、`qwen4_moe_loop.py:1658-1687`）
   - `--arms "ctrl_t1:1:0.0"` 未写第 4 段 `:control` 时默认 `mode="normal"`，走入 `num_passes == 1` 无 LoRA 分支，静音回退为冻结 Stock `T=1`。
2. **Bug #2：小样本单次贪心评测的 BF16 噪声巨大**
   - 同一个冻结 Stock `T=1` 在 `aime_60` 上，仅因切分 `n_workers` 不同（`8 / 4 / 1`），贪心准确率就在 **`73.33% ~ 78.33%`（5.0 pp！）** 之间剧烈波动。拿单次 `n=60` / `n=50` 贪心结果做「弃 `s450` / 选 `s030` / 开不开 DCSD」属于统计噪声驱动决策。
3. **瓶颈 #3：PyTorch 逐 token rollout 吞吐极低 + `causal_conv1d_fn` 回退**
   - 日志反复打印 `[transformers] causal_conv1d_fn is falling back to its reference PyTorch implementation`，GDN 线性注意力层在 rollout 和训练里都在跑慢路径。
   - 纯 PyTorch `BatchedLoopedQwen4MoeGenerator` 在 `gpu8` 上 14.3h 仅产 `1,080` 条 rollout（**`0.021` rollouts/s**）；而 repo 内其实**已有现成的 `selfloop_rl/qwen4_adapter/vllm_plugin/__init__.py`** 注册了 `LoopedQwen4MoeForCausalLM` / `LoopedQwen4MoeForConditionalGeneration`（含 vLLM V1 hybrid cache 与 PLE CPU-offload 支持）却没有用上！
4. **失稳 #4：`sft_v2` Stage 1B 突开 `anchor_dropout=0.25` 炸掉 NLL**
   - `scripts/sft_qwen4_loop.py:354-359` 在 Step 151 解冻 LoRA 的**同一瞬间**把 `force_carry` 从 `0%` 阶跃到 `25%`，叠加 `prog_w_d1=0.25` 与 `lora_lr=3e-5`：`Step 150 → 160 → 200` 的 `ce` 暴跳 `0.158 → 0.405 → 0.511`，`kl` 暴跳 `0.020 → 0.277 → 0.338`，`gnorm_lora` 飙到 `0.975`。到 Step 450 仍未追回 Step 150 的 `nll_t3`（`0.18925` vs `0.18173`）。
5. **偏差 #5：Stage 1A 门控开度远未达标 & 实际参数量与 RFC-001 不符**
   - `sft_v2` 实际参数量仅为 **`25.8M`**（桥接 `12.8M` + LoRA `13.0M`；RL 扩 `coda_lora_layers=12` 后 **`27.95M`**），并非 RFC-001 纸面估算的 `90–105M`；
   - Stage 1A 结束时 `mean|tanh(g_state)|` 仅 `0.0368`（远低于 RFC 门禁 `0.15`），因为 150 步在 `5,655` 样本上还不到 1 个 epoch 且 `gate_lr_mult=12.0` 仍偏保守。
6. **失稳 #6：`Short-GRPO` 过激配置导致 `Control-NoLoop` Stage 2B 策略崩塌**
   - `Control-NoLoop` Stage 2B：`acc` 从 `55% → 45.8% → 16.7% → 10.0% → 0.0%`（最后 10 步全 0% 且 `grad_norm=0`），`avg_think` 反升至 `3263`（截断死循环），`kl_ref` 峰值 `0.3285`。
   - 根因：`target_think_tokens` 从 `3800` 悬崖式砍到 `350 / 850` + `len_beta=0.35` + `min_correct_reward=0.55` + `beta_kl=0.005` 太弱 + `12` rollouts/步方差过大。
   - **紧急预警**：主线 `gpu8` Stage 2A 虽然 `acc` 在稳步上升（`74.2% → 80.0%`），但 `kl_ref` 已在爬升（`0.0038 → 0.0549`，Step 45 达 `0.0742`）。**绝对不能直接套用旧 Stage 2B 超参启动主线 2B，否则极易复现崩塌！**
7. **数据 #7：SFT/RL 池规模与难度分布不匹配目标**
   - `sft_merged_train.jsonl` 仅 **`5,655` 条**（其中 Coding `1,672` 还是 `1.5×` 上采样），远小于 RFC-001 原定的 `16K–24K`；但 `gpu1-private` 刚跑完的 `raw_dapo_gpu1_2k.jsonl`（**`178.6 MB`, `2,000 × 4 = 8,000` 条完整 8K 轨迹**）尚未挖掘利用！
   - `rl_hard_pool.jsonl`（`2,326` 条）里仍混有 **`503` 条 `pass_rate == 1.0` 容易题 + `336` 条未做通过率筛选的 `mmlu_pro` 题**，导致 `gpu8` Stage 2A 有 **`5 / 45` 步（11.1%）`grad_norm == 0`**，白白浪费 1.6 小时算力。

---

## 2. RFC-002：面向真实 SOTA 的 v2 最优技术方案

### 2.1 三大核心架构与方法决策

1. **坚持 SelfLoop v2 方向（不放弃 Loop），但用实测数据把“真增益”榨出来**
   - 现有最硬的正向信号：`sft_v2 Step 150` 在**零 LoRA 纯通道**状态下已经打出 `T=3 → T=4` 的 `+3.0 pp (math100)` / `+4.0 pp (he50)` 增益；`gpu8` Stage 2A 在极小步数内训练精度 `74.2% → 80.0%` 且无崩塌。
   - **目标升级**：不追求在已饱和的 `MATH-500 (97%)` 上硬挤精度，而是把 **8K 长程难题（`aime_60`, `LCB v5/v6`, `GPQA`）推向 SOTA（`aime_60 >= 83%`, `LCB >= 57%`, `GPQA >= 80%`）**，并在 `MATH-500` / `HE+` / `MBPP+` 上守住甚至提升精度的同时压缩思考 token **`-25% ~ -35%`**。
2. **先做「吞吐 10× 工程改造」，再跑大规模训练**
   - 与其花 30 小时跑 240 道题，不如花 2–3 小时修通 fast path，后面用同样的卡时跑 **`2,000–4,000` 道难题**：
     1. **评估并验证 `causal_conv1d` CUDA kernel**：检查与 `/root/envs/qwen4_loop`（PyTorch / CUDA / Triton）ABI 兼容性，消除 GDN 回退纯 PyTorch；
     2. **打通 `selfloop_rl/qwen4_adapter/vllm_plugin` 离线/异步批量 rollout**：先在 `gpu1-private`（`vllm 0.35.0rc1`, `nvfp4` KV cache）对 `sft_v2` ckpt 做 10 分钟 smoke test；跑通后将 RL 改为 **Iterative On-Policy vLLM Rollout + PyTorch Trainer**（每轮用 `vLLM` 在 16 卡上极速采 `400–800` 道 frontier 题 × `k=8` 条 `8K` 轨迹 -> 严格单测/数学验证 -> PyTorch 专注做 `ppo_epochs=1~2` 反向更新），**单位 GPU·h 有效样本量可提升 `10×–15×`！**
     3. 若 `vllm_plugin` 与 `vllm 0.35.0rc1` 存在 API 不兼容且短期修复成本高，则退化为 **Hybrid v2**：用原生 `vLLM`（无需插件）高速跑 **Multi-Round Verified RFT (SFT/DPO)** 扩充 `15K–25K` 强轨迹，再集中全部 16×H20 跑 **200–400 道 `0 < pr < 1` 难题的纯在线 SelfLoop-RL**（配合 `causal_conv1d` 提速）。
3. **修复 2 项基础设施红线（杜绝再次静默翻车）**
   - **修复 `eval_qwen4_loop.py` 臂解析**：去掉 `mode` 默认兜底猜行为——或者在检测到 `arm_name` 涉及 `ctrl` 但 `mode != "control"` 时显式抛 `ValueError`，并在每次 eval 报告头打印每个 arm 的 `mode` 与非零 `lora_b_rms`；
   - **升级内部评测口径**：废弃单次贪心 `n=60` 决策，改用固定 worker/batch 下的 **`math500_dev100` + `he_plus_dev50` + `lcb_dev100` + `aime_60 avg@4 (temp=0.6)`**，显著性门禁统一看配对 McNemar + Bootstrap CI。

---

### 2.2 17×H20 集群全新资源分配（SOTA-First）

| 阶段 | 机器分工 | 严禁事项 |
| :--- | :--- | :--- |
| **Phase A：当前任务收敛 + 基础设施修复** | `gpu4` 跑完 `s030` 探针后立即做 `vllm_plugin` / `causal_conv1d` 冒烟；`gpu8` 收完 `Stage 2A 60/60` 作为 **v1 保底权重** | 禁止再往 `Control-NoLoop` / `Control-PureRL` 投任何新卡时；若 `gpu4s` Stage 2B 出现连续掉点（`< 35%`）立即停机保住 `2A s050` |
| **Phase B：数据扩容（15K–25K 干净池）** | `gpu1-private` + 空闲节点全开 **`vLLM`** 挖掘 `raw_dapo_gpu1_2k.jsonl` + 补采 `TACO/KodCode/LCB-train` 8K 轨迹 + 精选 `MMLU-Pro/GPQA` 难知识题 | 禁止重复上采样凑数、禁止不经 `hy4` 抽检入库 |
| **Phase C：SelfLoop v2 主线强 SFT（`sft_v3_35b`）** | **16×H20（`8×2-GPU`）** 集中全力训练单个最强 SFT 基座 | 禁止同时开 `Control-NoLoop` SFT |
| **Phase D：SelfLoop v2 主线两阶段 RL（`2A → 2B`）** | **16×H20** 全部服务主线（`vLLM` 轮换高速 rollout + PyTorch 更新，或 `8×2-GPU` DP） | 禁止跳过 Stage 2A `avg@4` 门禁直接开 DCSD；禁止套用旧 `Short-GRPO` 过激参数 |
| **Phase E：终局全量评测 + 事后补干净消融** | 达标后先锁定并备份 SOTA 权重，再用 16×H20 集中 ~1 天补齐 **Arm-4 (`:control` 0 训练成本)** + **同口径 `Control-NoLoop`（含修复版 2B）** + 深度曲线 `T=1..5` | 禁止在未拿到 SOTA 主线结果前启动消融 |

---

### 2.3 SelfLoop v2 具体训练配方（逐项解决 v1 实测缺陷）

#### Step v2.1：高质量 15K–25K SFT 池 + 纯净 Frontier RL 池

1. **立即榨干已落盘的 `raw_dapo_gpu1_2k.jsonl`（`8,000` 条 8K 数学轨迹，0 GPU 成本）**：
   - 离线跑 `math_verify` 筛选：
     - 有正确闭合轨迹的题 → 按 **Shortest-Correct** 选入 SFT 扩容池（重点补足 `4K–8K` 高难推理覆盖）；
     - `0 < pass_rate < 1` 的题 → 直接进入 **Frontier RL 池**（彻底剔除 `pass_rate == 1.0` 送分题！）。
2. **用 `vLLM`（`nvfp4` KV cache）高速补齐 Coding 8K 与 Knowledge**：
   - 从 `TACO / KodCode / LCB-train`（已校验 `entry_point` & `check_code_main` 单测通过）补采 `~6,000–8,000` 条**独特无重复** Python 轨迹（目标 8K 截断率大幅下降），再经 `hy4` 非思考模式抽检去脏。
   - **目标 SFT 总量**：**`15,000–20,000` 条独特高质量轨迹**（Math `45%` + Coding `40%` + General/Knowledge `15%`）。
   - **目标 Frontier RL 总量**：**`1,500–2,500` 道严格 `0 < pass_rate < 1` 难题**（Math `50%` + Coding `45%` + Hard Knowledge `5%`），训练前执行 **Dynamic Sampling**（全对或全错 group 直接跳过反传）。

#### Step v2.2：稳态 Two-Stage Channel-First SFT（修复 Step 151 炸裂与门控未开）

- **架构容量升级选项（先在冒烟确认显存与吞吐）**：
  - 基础档（稳健）：保留 `25.8M`（`core_lora=16, coda_lora=16×8, gate_lora=8, 4 mixers`）；
  - **推荐冲榜档（SOTA-Candidate）**：**`core_lora=32, coda_lora=32×8, gate_lora=8` + `8 mixers (13,15,17,19,21,23,25,27)`**（约 **`~50M` 可训参数**，占 35B 仅 `0.14%`，显存仅增 `< 0.5 GiB`，256 路由专家依旧 100% 冻结）。
- **两阶段修复超参**（共 `600–800` 步，`16×H20` `8×2-GPU` 约 **`4–6 小时`**）：
  - **Stage 1A（Channel-First 充分开门，Steps `1–250`）**：
    - LoRA 全冻结在 `0`，仅训 `workspace_entry` + `cross_pass_mixers`；
    - 提高 `gate_lr_mult: 12.0 → 25.0`（`lr=3e-4`），`max_seq_len=6144`，采样 `T ∈ {2,3,4}`（`0.2 / 0.5 / 0.3`）；
    - **Gate**：`mean|tanh(g_state)| >= 0.08–0.15`（v1 仅 `0.037`），且 `nll_t4 <= nll_t3 < nll_t2 < nll_base_t1`。
  - **Stage 1B（Anti-Spike 平滑解冻，Steps `251–700`）**：
    - 解冻 Core + Early Coda LoRA（`L36..39` 仍冻结留给 RL）；
    - **核心修复**：`anchor_dropout` **从 `0.0` 线性爬坡 80 步至 `0.15`**（严禁阶跃 `0.25`！）；
    - `lora_lr` 下调至 **`1.5e-5`**（`phase_b_lora_warmup = 40`）；
    - `lam_kl` 上调至 **`0.25`**，`prog_w_d1` 下调至 **`0.12`**（消除与 KL 的剧烈对抗）；
    - **Gate**：`nll_t3` 必须严格**低于** Stage 1A 终点（杜绝 v1 `0.1817 → 0.1893` 的倒退），且 `state_gain_t2 >= +0.015` nats。
    - *备选简化路线*：若 Stage 1B 仍拉低 `aime_60`，则直接像本轮一样取 **Stage 1A 最优纯通道权重**进入 RL，把 LoRA 全部交给 Verifiable RL 驱动——但务必把 Stage 1A 门控撑到 `>= 0.10`！

#### Step v2.3：抗崩塌 SelfLoop v2 两阶段 RL（Stage 2A → 2B）

- **Stage 2A：Accuracy & 8K Long-Reasoning Push**（扩开 `coda_lora_layers: 8 → 12`）：
  - **分桶预算（彻底解决 4K 截断！）**：
    - Standard 桶（常规 MATH / KodCode）：`max_new_tokens=4096`；
    - Hard 桶（DAPO / AIME / LCB / TACO Hard）：**`max_new_tokens=6144~8192`**（占 batch 60%）。
  - **只训 Frontier 题（`0 < pass_rate < 1`）+ DAPO 动态采样**，零梯度步率目标 **`< 3%`**；
  - **大有效 Batch（依靠 `vLLM` 加速实现）**：`prompts_per_step = 8–16`, `group_size = 8`（`64–128` rollouts/step），`epochs/round = 1~2`；
  - Depth 采样：`T_s = 3`（25% 组混采 `T_s = 4`）；**`distill_weight = 0.0`**, `--no_short`, `unclosed_correct_reward = 0.25`；
  - `lr = 3e-5`, `lora_lr = 3e-5`, **`beta_kl = 0.008`**（比 v1 `0.003` 更稳，防止 `kl_ref` 失控冲破 `0.08`）。
  - **Stage 2A 门禁（决定是否进 2B & 是否开 DCSD）**：在 `aime_60 avg@4 @ 8K` + `lcb_dev100 @ 8K` + `math500_dev100` + `he_plus_dev50` 上实测 `T=3` 与 `T=4`；仅当 `T=4` 严格优于 `T=3`（配对 wins > losses 且显著）才在 2B 开条件 DCSD。

- **Stage 2B：防崩塌紧致化（Gentle SelfLoop-v2 Compression）**：
  - **严禁复用 v1 崩塌超参**！全部 4 处必须按以下约束收紧：
    1. **强 KL 锚定**：`--ref_ckpt` 锚定 Stage 2A 最优 ckpt，**`beta_kl = 0.020`**（v1 的 `4×`）；
    2. **渐进相对目标长度（取代悬崖截断）**：按难度桶从 Stage 2A 实测中位 `<think>` 长度的 **`0.85×`** 起步，平滑退火至 **`0.70×`**，不再从 `3800` 直接跳到 `850`；
    3. **保守奖励上下界**：**`min_correct_reward = 0.75`**（v1 为 `0.55`），**`len_beta = 0.15`**（v1 为 `0.35`），保证**“做对但稍长”永远远高于“做错”**；
    4. **自动熔断与回滚**：每 10 步检查滚动均值，若 `acc` 较 Stage 2A 下跌 `> 10 pp` 或 `end_think_rate < 50%` 或 `kl_ref > 0.08`，立即停止并回退上一个健康 checkpoint。
  - 若 Stage 2A 验证 `T=4 > T=3`：同步开启轻权重条件正向 DCSD **`T=4 → T=3` (`distill_weight = 0.03`)**（仅正确样本且 `mean_logp_t > mean_logp_s`）。

#### Bonus（v2.1 可选增益）：Depth-Adaptive Inference Routing
- SelfLoop 天然支持按题动态分配计算深度：在推理端用首遍 `T=1/2` 的 token 熵/置信度门控，简单题早退于 `T=2`（大幅降低延迟与 token），高难/不确定题路由至 `T=3/4`（拿满精度红利），形成相对任何固定深度 `T=1` LoRA 的结构性 Pareto 碾压。

---

## 3. Go / No-Go 验收标准与事后消融顺序

### 3.1 SOTA 发布门禁（全部以同脚本、同 worker 数、`avg@4` 降低方差后判定）

| 基准 | Stock `T=1` 锚点 | **`SelfLoop-Qwen4-35B-A3B v2` 目标** | 备注 |
| :--- | :---: | :---: | :--- |
| **`aime_60 @ 8K`**（`avg@4 @ t=0.6`） | `78.33%`（greedy） | **`>= 83.0%`** 且 `avg_think -20%+` | 核心提分战场 |
| **`LCB v5+v6 @ 8K`**（`n=342`） | `52.92%`（`4005 tok`） | **`>= 57.0%`** 且截断率大幅下降 | 核心提分战场 |
| **`MATH-500 @ 4K`**（`n=500`） | `97.00%`（`453 tok`） | **`>= 97.2%`** 且 `avg_think <= 330`（`-27%`） | 保精度 + 压长度 |
| **`HE+` / `MBPP+` @ 4K** | `89.02%` / `76.72%` | **`>= 91.5%` / `>= 80.0%`** 且 `avg_think -20%+` | 显著超越原生与旧版 |
| **`MMLU-Pro` / `GPQA-Diamond`** | `79.29%` / `75.00%` (dev) | **不掉点（`>= -0.5 pp`），GPQA 冲击 `>= 80%`** | 防推理过拟合掉知识 |
| **因果深度增益** | 旧版 `Δ(T3 - T1) ≈ 0` | `T=3/4` 严格超越同权重 `:control` 臂（McNemar `p < 0.05`） | 证明循环通道真有用 |

### 3.2 事后消融顺序（仅在主线达标后花 ~1 天跑完）
1. **`Arm-4`（0 训练成本）**：同一 v2 最优权重跑 `--arms ctrl_t1:1:0.0:control`（**务必带 `:control`！**）；
2. **深度曲线扫描**：`T = 1, 2, 3, 4, 5`（验证无 `T=5` 崩塌）；
3. **`Arm-2`（修复版 `Control-NoLoop`）**：用与 v2 完全相同的数据量、步数、防崩塌 `2B` 超参重跑 `T=1` LoRA；
4. **`Arm-3`（可选 `Control-PureRL`）**：仅当论文/报告需要证明「Strong Loop SFT 暖启动必要性」时补充。

---

## 4. 立即可执行的下一步（不打断现有运行的前提下）

1. **短线监控（接下来 4–6 小时）**：
   - 等 `gpu4` 的 `mainline Stage 2A s030` 探针（`math100` + `aime_60`）出分，确认当前 `s030` 相对 `s150` 的真实收益幅度；
   - 等 `gpu8` 跑完 `Stage 2A 60/60`（约 `~19:15`），留作 **v1 可复现保底基线**；
   - 紧盯 `gpu4s` `Control-PureRL` Stage 2B（已跑 7/50），若出现与 `gpu4` 类似的 `acc < 35%` 崩塌则立即停机释放 `gpu4s`（`2A s050` 已安全落盘）。
2. **零 GPU 干扰并行准备（立即可做）**：
   - 在 `devcloud` 修复 `scripts/eval_qwen4_loop.py` 静音 `mode="normal"` 陷阱并补单测（按仓库规范跑 `pytest` + `check_ast.py` + `code-review`）；
   - 在 CPU 离线挖掘 `raw_dapo_gpu1_2k.jsonl`（`8,000` 条 8K 轨迹），直接产出扩容版 Math SFT 候选与纯 `0 < pass_rate < 1` Frontier RL 池；
   - 在空闲后的 `gpu4` 上做 **`causal_conv1d` 兼容测试 + `vllm_plugin` 单卡 smoke test**，验证 `10×` 吞吐提速路径。
3. **汇报与拍板**：等 `gpu8` Stage 2A `60/60` 结束后，拿着**真实无 Bug 的 `s060` 评测分数**与 **`vllm_plugin` 冒烟结论**，正式启动 RFC-002 Phase B → C → D（16×H20 集中火力冲刺 SOTA）。
