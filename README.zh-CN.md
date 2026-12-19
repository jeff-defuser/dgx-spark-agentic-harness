# DGX Spark 本地大模型长周期智能体调度框架 (`v0.5.1`)

> **分支说明（`deepseek-v4.1-flash`）：** 本分支提供面向双机 `2× DGX Spark` **`DeepSeek-V4.1-Flash-1214`（`TensorFold-Surgical TP=2`）** 的标定模板与实测战报。`Qwen4-35B-A3B-FP8`（`Surgical V2.31`）版本请见 [`qwen4`](https://github.com/jeff-defuser/dgx-spark-agentic-harness/tree/qwen4) / [`main`](https://github.com/jeff-defuser/dgx-spark-agentic-harness/tree/main) 分支。
>
> **DeepSeek-V4.1-Flash 实测战报（`v0.7.3` 两分钟内 Turbo 与 `v0.6`）：** [**`v0.7.3` Sub-2-Min Code-First Turbo `100` 题战报（`100/100`、`100.0%` 零违规、`0` 升级、`0` 思考调用、**`113.6 秒` / `1.89 分钟`**、比 `v0.6` 快 **`20.4×`**、比 Qwen4 快 **`9.1×`**）→**](docs/receipts/v07_dsv41_turbo_codefirst_report.md) · [**`v0.6` 逐轮循环 `100` 题战报 →**](docs/receipts/v06_dsv41_full100_vs_qwen4_report.md) · [**`96` 题 `4×4` 前导实验 →**](docs/receipts/v06_dsv41_tensorfold_r2_efgh_validation_report.md)
> - **相对 Qwen4 的标定（`v0.7.3`）**：并行上限 `c <= 4`（`PrioritySemaphore` 匹配 `TF_DSV41_SLOTS=4`）；思考修复使用 TensorFold 顶层 `"thinking_budget": 512..1024` 硬限预算（`high` 档 `max_tokens >= 12288`）；`A_typing` 改用精简 JSON 行补丁 + 干净模块 3 合 1 并发生成；`B_etl` 4 调用单波次合成并共享 `to_cents`；盲审传入完整未截断代码。
> - **开箱即用模板**：[`templates/pi/`](templates/pi/)（`models.dsv41.snippet.json`、`worker-ds-{high,exec,judge}.md`、`local-dsv41-long-jobs`）· [`templates/hermes/`](templates/hermes/)（`config.model_map.dsv41.snippet.yaml`、`local-dsv41-long-jobs`）。


<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-v0.5.1-goldenrod.svg" alt="Version: v0.5.1">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
</p>

**面向 NVIDIA DGX Spark（`GB10 sm_121a`，128 GB 统一内存 `Unified Memory`）上 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的多小时自主智能体长稳压测与 8 组调度架构对照实验套件（`模型 + Surgical V2.31 引擎 + 调度框架`）—— 同样适用于 `DeepSeek V4.1 Flash`、`GLM 5.3 Flash` 等中档稀疏 MoE / Flash 模型。**

**贡献者 (`Contributors`)：** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Carbon** *（AI 联合架构与评测设计）* · **Gemini Neon** *（AI 联合工程师）*  
**关联仓库 (`Companion Repositories`)：** **[`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)** · **[`dgx-spark-custom-engine-flow`](https://github.com/jeff-defuser/dgx-spark-custom-engine-flow)** · **[`dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**

> **完整第一性原理报告：** [**本地大模型长周期自主执行第一性原理指南（`1,419` 个任务、约 `9,500` 次工具调用、`3.8 小时` `c=4` 并发实测）→**](docs/long-horizon-agentic-harness-v05.zh-CN.md)

---

## 为什么建立这个仓库

让本地开源权重模型无人值守地连续自主工作数小时，需要三层协同：**模型 (`Model`)**、**定制推理引擎 (`Inference Engine`)** 与 **外部调度框架 (`Agentic Harness`)**。
- 即便模型（`Qwen4-35B-A3B-FP8`）与底层推理服务（[`Surgical V2.31 Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)）在数值和内存上 100% 稳定，传统的单一长对话循环在连续执行 `500+` 轮工具调用后依然会跑偏——根源在于概率连乘衰减（$0.997^{500} \approx 22\%$）、`3B` 活跃参数在 `48K+` 长上下文下的注意力稀释、`<think>` 与写代码争抢单轮配额、以及同一上下文自我检查的确认偏见。
- 同时，主流通用智能体软件（Antigravity、Claude Code、Codex、Hermes、Pi）的出厂参数都是按“按量计费的云端超大模型”设定的（例如满 `50%` 上下文才压缩、全程开启高思考）——这与本地 `35B-A3B` 硬件的物理规律恰好相反：**本地 Token 零边际成本且前缀缓存命中率高达 `94.7%`，但单 Token 活跃参数仅 `~3B`**。

本仓库开源了涵盖四类真实生产负载（Python 严格类型补全与隐藏缺陷审计、多格式脏数据 SQLite 入库与坏数据隔离、破损杂志 HTML 清洗与零泄漏隐私脱敏 PDF 重建、中英双语纯只读 NAS 模型分片与 Linux 日志故障取证）的**金丝雀真值压测工具**与 **8 组架构（`A..D` 与 `E..H`）`4×4` 平衡拉丁方对照实验**，用实测数据给出本地模型实现 **`100.0%` 零违规长时自主执行**（且不污染各大厂软件原生 Harness）的完整工程方案。

---

## 核心实测结论（`1,419` 个任务 · 约 `9,500` 次工具调用 · `3.8 小时` `c=4` 并发）

1. **`Surgical V2.31` 引擎长稳验证通过：** 在 `ASUS Ascent GX10` 上连续 `3.8` 小时 `c=4` 并发实测中，记录到 **`0` 次 `O1 W8A16 -> Triton` 算子回退**、**`0` 次 CUDA/运行时报错**、**`0.0 MiB` Swap 增长**（可用内存稳定在 `23.09–23.23 GiB`），且两轮共 `800` 道竞赛任务的**原生工具调用 JSON 格式合法率达到 `100.0%`**。
2. **确定性提交前门禁显著优于纯提示词（第一轮对照赛，`400` 题）：** 纯提示词优化（`Arm B`）消除了心算误差并节省 `13.3%` 输出，但遵守率停在 `85.7%`；加入 `max_tokens=6144`、截断/卡死恢复与**确定性提交前硬门禁（`Arm C`）**后，达到 **`100/100` 完成与 `100.0%` 遵守率（`0` 违规）**。
3. **“按子任务重置短上下文 + 动态混合思考 + 关键代码跨会话盲审”综合最优（第二轮对照赛，`400` 题）：**
   - 每提交完一项即销毁对话（`Ralph` 循环 + 保存即查语法 `Lint-on-Edit` + 幂等原子提交 `submit_item`），将峰值上下文控制在 **`13.8K` Token 以内**（`0` 次压缩），避免了 `55.6K` 长会话（`Arm E`，遵守率回落至 `88.67%`）的注意力稀释。
   - **`G_ralph_hybrid_fast`**（仅在 `12%` 设计/报错轮次开思考、`88%` 常规执行轮次关思考）取得 **`100/100` 完成、`100.0%` 遵守率（`4/4` 陷阱局全过）**，输出词元比全程开思考的 `F_ralph_aci`（`92.85%`）减少 **`43%`**，消除了过度推理引发的改码回归。
   - **`H_poteto_mode`**（借鉴 Lauren Tan `@poteto` / `pstack` 的 12 行按需战术卡 + 先看证据禁盲改 + 无历史空白上下文独立盲审）同样在 **`4/4` 全部赛道实现 `100.0%` 零违规**（在无单测的脏数据赛道成功拦截 `16` 次脚本逻辑缺陷），并创下单赛道最快纪录（`425.4s` 完成 25 道双语取证）。
4. **Pi 与本地/NAS Hermes 真机极限压测（`v0.5.1` —— `504K` 超长上下文破限测试与三端 `c=16` 并发风暴）：**
   - **半百万 Token 单子代理破限对比：** 强制单个无 Harness 的 `Qwen4-35B-A3B` 会话连读 `40` 份故障日志，峰值上下文达到 **`504,117` Token**（`22` 轮 / `85` 次工具调用累计读取 `603.8 万` 缓存 Token，`212s` 全程 **V2.31 引擎 `0` 报错**，且 `23/23` 个故障节点 **100% 精确找对**），但脱离代码工具的纯心算在 `504K` 窗口下漏算了丢包总和（`16,042` vs `26,831`）；同样 `40` 份日志由 `v0.5.1` 的 `worker-q4-exec` 执行，仅需 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（缩小 `83` 倍）** 且 **零误差**。
   - **Pi (`c=8`) + 本地 Hermes + NAS Hermes (`c=4`) 三端同时满载风暴：** 连续 `34` 分钟将 GB10 打满在 `94%–96%` 利用率（峰值 `62 °C`、`42.45 W`、**全程 `0.0 MiB` Swap**），三端全部 `0` 通信/解析错误完成（6 模块耦合 Python 账务 Bug 修复通过全部 `7/7` 公开单测 + `3/3` 隐藏测试；嵌套 `gzip+base64` 下毒数据审计 100% 对齐真值），并将压测抓到的两处边界隐患固化为 **`v0.5.1` 规则**：
     1. **盲审强制先读文档反锚定（Spec-First Anti-Anchoring）：** 盲审员必须先根据需求文档写出独立验算脚本，最后才读工人代码，防止被工人代码里的脑补注释带偏。
     2. **单样本 `<= 12` 轮验收即停、单引号 `<< 'PY'` 脚本规范与 `oneshot_max_children: 64`：** 消除 `> 55K` 上下文下无引号 Heredoc 变量展开报错空转，并解除 Hermes 定时任务（`cronjob` / `--oneshot`）默认只许派 2 个子代理的限制。

---

## 开箱即用的 Pi 与 Hermes 配置模板 (`templates/`)

所有模板均不触碰主会话旗舰模型配置，仅在委派本地 `Qwen4-35B-A3B` 子任务时按需生效：
- **Pi (`~/.pi/agent/`)：** [`templates/pi/models.qwen4.snippet.json`](templates/pi/models.qwen4.snippet.json)、[`worker-q4-high.md`](templates/pi/agents/worker-q4-high.md)、[`worker-q4-exec.md`](templates/pi/agents/worker-q4-exec.md)、[`worker-q4-judge.md`](templates/pi/agents/worker-q4-judge.md) 与 [`skills/local-qwen-long-jobs/SKILL.md`](templates/pi/skills/local-qwen-long-jobs/SKILL.md)。
- **Hermes（本机与 NAS 容器）：** [`templates/hermes/config.model_map.snippet.yaml`](templates/hermes/config.model_map.snippet.yaml)（拆分 `local-exec` 关思考与 `local` 高思考，设置 `oneshot_max_children: 64`）与 [`skills/local-qwen-long-jobs/SKILL.md`](templates/hermes/skills/local-qwen-long-jobs/SKILL.md)。

---

## 快速开始

```bash
uv sync

# 指向本地 Qwen4 / OpenAI 兼容推理接口（可选配置 SPARK_SSH_HOST 采集 GPU/Swap 遥测）
export QWEN_LOCAL_URL="http://127.0.0.1:8000/v1"
export QWEN_LOCAL_API_KEY="EMPTY"

# 1. 四赛道 c=4 快速冒烟验证（约 4 分钟）
uv run python scripts/run_agentic_soak.py --mode smoke --items-per-worker 2 --compact-tokens 12000

# 2. 640 项 c=4 多小时基线长跑（约 1.6 小时）
uv run python scripts/run_agentic_soak.py --mode soak --concurrency 4 --items-per-worker 160 --compact-tokens 49152

# 3. 第一轮 4x4 拉丁方提示词与硬门禁对照赛（Arms A/B/C/D，400 题）
uv run python scripts/run_abcd_tournament.py --mode tournament --rounds 4 --items-per-cell 25

# 4. 第二轮 4x4 拉丁方进阶架构对照赛（Arms E/F/G/H，400 题）
uv run python scripts/run_efgh_tournament.py --rounds 4 --items-per-cell 25

# 5. 运行单元测试
uv run pytest -q
```

---

## 文档与原始实测战报

- **本地大模型长周期自主执行第一性原理指南 (`v0.5.1`)：** [English](docs/long-horizon-agentic-harness-v05.md) · [简体中文](docs/long-horizon-agentic-harness-v05.zh-CN.md) · [繁體中文](docs/long-horizon-agentic-harness-v05.zh-TW.md)
- **原始实验汇总战报 (`docs/receipts/`)：**
  - [640 项 `c=4` 基线长跑报告（`1.56h`，`4,121` 轮工具调用）](docs/receipts/v05_baseline_640_soak_report.md)
  - [第一轮 `A / B / C / D` 对照赛报告（`400` 题）](docs/receipts/v05_round1_abcd_tournament_report.md)
  - [第二轮 `E / F / G / H` 架构对照赛报告（`400` 题）](docs/receipts/v05_round2_efgh_tournament_report.md)
  - [`v0.5.1` Pi 与 Hermes 真机部署验证及 `504K` 上下文 / `c=16` 极限压测报告](docs/receipts/v051_beyond_limit_stress_report.md)

---

## 开源协议

Apache License 2.0 —— 详见 [LICENSE](LICENSE)。
