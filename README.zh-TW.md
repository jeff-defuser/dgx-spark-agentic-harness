# DGX Spark 本地大型語言模型長週期智慧體調度框架 (`v0.5.1`)

<p align="center">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-v0.5.1-goldenrod.svg" alt="Version: v0.5.1">
  <img src="https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: NVIDIA DGX Spark GB10">
  <img src="https://img.shields.io/badge/Model-Qwen4--35B--A3B--FP8-purple.svg" alt="Model: Qwen4-35B-A3B-FP8">
</p>

**面向 NVIDIA DGX Spark（`GB10 sm_121a`，128 GB 統一記憶體 `Unified Memory`）上 [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) 的多小時自主智慧體長穩壓測與 8 組調度架構對照實驗套件（`模型 + Surgical V2.31 引擎 + 調度框架`）—— 同樣適用於 `DeepSeek V4.1 Flash`、`GLM 5.3 Flash` 等中階稀疏 MoE / Flash 模型。**

**貢獻者 (`Contributors`)：** **[Jeff (`@jeff-defuser`)](https://github.com/jeff-defuser)** · **Gemini Carbon** *（AI 聯合架構與評測設計）* · **Gemini Neon** *（AI 聯合工程師）*  
**關聯儲存庫 (`Companion Repositories`)：** **[`Qwen4-DGX-Spark-Surgical-V2.31-Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)** · **[`dgx-spark-custom-engine-flow`](https://github.com/jeff-defuser/dgx-spark-custom-engine-flow)** · **[`dgx-spark-monitor`](https://github.com/jeff-defuser/dgx-spark-monitor)**

> **完整第一性原理報告：** [**本地大型語言模型長週期自主執行第一性原理指南（`1,419` 個任務、約 `9,500` 次工具呼叫、`3.8 小時` `c=4` 並行實測）→**](docs/long-horizon-agentic-harness-v05.zh-TW.md)

---

## 為什麼建立這個儲存庫

讓本地開源權重模型無人值守地連續自主工作數小時，需要三層協同：**模型 (`Model`)**、**客製化推論引擎 (`Inference Engine`)** 與 **外部調度框架 (`Agentic Harness`)**。
- 即便模型（`Qwen4-35B-A3B-FP8`）與底層推論服務（[`Surgical V2.31 Golden`](https://github.com/jeff-defuser/Qwen4-DGX-Spark-Surgical-V2.31-Golden)）在數值與記憶體上 100% 穩定，傳統的單一長對話迴圈在連續執行 `500+` 輪工具呼叫後依然會偏離指令——根源在於機率連乘衰減（$0.997^{500} \approx 22\%$）、`3B` 活躍參數在 `48K+` 長上下文下的注意力稀釋、`<think>` 與寫程式碼爭搶單輪配額、以及同一上下文自我檢查的確認偏誤 (`Confirmation Bias`)。
- 同時，主流通用智慧體軟體（Antigravity、Claude Code、Codex、Hermes、Pi）的出廠參數都是按「按量計費的雲端超大模型」設定的（例如滿 `50%` 上下文才壓縮、全程開啟高思考）——這與本地 `35B-A3B` 硬體的物理規律恰好相反：**本地 Token 零邊際成本且前綴快取命中率高達 `94.7%`，但單 Token 喚醒參數僅 `~3B`**。

本儲存庫開源了涵蓋四類真實生產負載（Python 嚴格型別補全與隱藏缺陷稽核、多格式髒資料 SQLite 匯入與壞資料隔離、破損雜誌 HTML 清洗與零外洩隱私去識別化 PDF 重建、中英雙語純唯讀 NAS 模型分片與 Linux 日誌故障鑑識）的**金絲雀真值壓測工具**與 **8 組架構（`A..D` 與 `E..H`）`4×4` 平衡拉丁方對照實驗**，以實測數據給出本地模型實現 **`100.0%` 零違規長時自主執行**（且不污染各大廠軟體原生 Harness）的完整工程方案。

---

## 核心實測結論（`1,419` 個任務 · 約 `9,500` 次工具呼叫 · `3.8 小時` `c=4` 並行）

1. **`Surgical V2.31` 引擎長穩驗證通過：** 在 `ASUS Ascent GX10` 上連續 `3.8` 小時 `c=4` 並行實測中，記錄到 **`0` 次 `O1 W8A16 -> Triton` 算子回退**、**`0` 次 CUDA/執行期報錯**、**`0.0 MiB` Swap 增長**（可用記憶體穩定在 `23.09–23.23 GiB`），且兩輪共 `800` 道競賽任務的**原生工具呼叫 JSON 格式合法率達到 `100.0%`**。
2. **確定性提交前門禁顯著優於純提示詞（第一輪對照賽，`400` 題）：** 純提示詞最佳化（`Arm B`）消除了心算誤差並節省 `13.3%` 輸出，但遵守率停在 `85.7%`；加入 `max_tokens=6144`、截斷/卡死恢復與**確定性提交前硬門禁（`Arm C`）**後，達到 **`100/100` 完成與 `100.0%` 遵守率（`0` 違規）**。
3. **「按子任務重置短上下文 + 動態混合思考 + 關鍵程式碼跨工作階段盲審」綜合最佳（第二輪對照賽，`400` 題）：**
   - 每提交完一項即銷毀對話（`Ralph` 迴圈 + 存檔即查語法 `Lint-on-Edit` + 冪等原子提交 `submit_item`），將峰值上下文控制在 **`13.8K` Token 以內**（`0` 次壓縮），避免了 `55.6K` 長對話（`Arm E`，遵守率回落至 `88.67%`）的注意力稀釋。
   - **`G_ralph_hybrid_fast`**（僅在 `12%` 設計/報錯輪次開思考、`88%` 常規執行輪次關思考）取得 **`100/100` 完成、`100.0%` 遵守率（`4/4` 陷阱局全過）**，輸出詞元比全程開思考的 `F_ralph_aci`（`92.85%`）減少 **`43%`**，消除了過度推論引發的改碼退化。
   - **`H_poteto_mode`**（借鑑 Lauren Tan `@poteto` / `pstack` 的 12 行按需戰術卡 + 先看證據禁盲改 + 無歷史空白上下文獨立盲審）同樣在 **`4/4` 全部賽道實現 `100.0%` 零違規**（在無單測的髒資料賽道成功攔截 `16` 次腳本邏輯缺陷），並創下單賽道最快紀錄（`425.4s` 完成 25 道雙語鑑識）。
4. **Pi 與本機/NAS Hermes 實機極限壓測（`v0.5.1` —— `504K` 超長上下文破限測試與三端 `c=16` 並行風暴）：**
   - **半百萬 Token 單子代理破限對比：** 強制單個無 Harness 的 `Qwen4-35B-A3B` 工作階段連讀 `40` 份故障日誌，峰值上下文達到 **`504,117` Token**（`22` 輪 / `85` 次工具呼叫累計讀取 `603.8 萬` 快取 Token，`212s` 全程 **V2.31 引擎 `0` 報錯**，且 `23/23` 個故障節點 **100% 精確找對**），但脫離程式工具的純心算在 `504K` 視窗下漏算了掉包總和（`16,042` vs `26,831`）；同樣 `40` 份日誌由 `v0.5.1` 的 `worker-q4-exec` 執行，僅需 **`26s`（快 `8.1` 倍）**、峰值上下文 **`6,085` Token（縮小 `83` 倍）** 且 **零誤差**。
   - **Pi (`c=8`) + 本機 Hermes + NAS Hermes (`c=4`) 三端同時滿載風暴：** 連續 `34` 分鐘將 GB10 打滿在 `94%–96%` 利用率（峰值 `62 °C`、`42.45 W`、**全程 `0.0 MiB` Swap**），三端全部 `0` 通訊/解析錯誤完成（6 模組耦合 Python 帳務 Bug 修復通過全部 `7/7` 公開單測 + `3/3` 隱藏測試；巢狀 `gzip+base64` 下毒資料稽核 100% 對齊真值），並將壓測抓到的兩處邊界隱患固化為 **`v0.5.1` 規則**：
     1. **盲審強制先讀文件反錨定（Spec-First Anti-Anchoring）：** 盲審員必須先根據需求文件寫出獨立驗算腳本，最後才讀工人程式碼，防止被工人程式碼裡的自創註解帶偏。
     2. **單樣本 `<= 12` 輪驗收即停、單引號 `<< 'PY'` 腳本規範與 `oneshot_max_children: 64`：** 消除 `> 55K` 上下文下無引號 Heredoc 變數展開報錯空轉，並解除 Hermes 排程任務（`cronjob` / `--oneshot`）預設只許派 2 個子代理的限制。

---

## 開箱即用的 Pi 與 Hermes 組態範本 (`templates/`)

所有範本均不觸碰主對話旗艦模型組態，僅在委派本地 `Qwen4-35B-A3B` 子任務時按需生效：
- **Pi (`~/.pi/agent/`)：** [`templates/pi/models.qwen4.snippet.json`](templates/pi/models.qwen4.snippet.json)、[`worker-q4-high.md`](templates/pi/agents/worker-q4-high.md)、[`worker-q4-exec.md`](templates/pi/agents/worker-q4-exec.md)、[`worker-q4-judge.md`](templates/pi/agents/worker-q4-judge.md) 與 [`skills/local-qwen-long-jobs/SKILL.md`](templates/pi/skills/local-qwen-long-jobs/SKILL.md)。
- **Hermes（本機與 NAS 容器）：** [`templates/hermes/config.model_map.snippet.yaml`](templates/hermes/config.model_map.snippet.yaml)（拆分 `local-exec` 關思考與 `local` 高思考，設定 `oneshot_max_children: 64`）與 [`skills/local-qwen-long-jobs/SKILL.md`](templates/hermes/skills/local-qwen-long-jobs/SKILL.md)。

---

## 快速開始

```bash
uv sync

# 指向本地 Qwen4 / OpenAI 相容推論介面（可選組態 SPARK_SSH_HOST 蒐集 GPU/Swap 遙測）
export QWEN_LOCAL_URL="http://127.0.0.1:8000/v1"
export QWEN_LOCAL_API_KEY="EMPTY"

# 1. 四賽道 c=4 快速冒煙驗證（約 4 分鐘）
uv run python scripts/run_agentic_soak.py --mode smoke --items-per-worker 2 --compact-tokens 12000

# 2. 640 項 c=4 多小時基線長跑（約 1.6 小時）
uv run python scripts/run_agentic_soak.py --mode soak --concurrency 4 --items-per-worker 160 --compact-tokens 49152

# 3. 第一輪 4x4 拉丁方提示詞與硬門禁對照賽（Arms A/B/C/D，400 題）
uv run python scripts/run_abcd_tournament.py --mode tournament --rounds 4 --items-per-cell 25

# 4. 第二輪 4x4 拉丁方進階架構對照賽（Arms E/F/G/H，400 題）
uv run python scripts/run_efgh_tournament.py --rounds 4 --items-per-cell 25

# 5. 執行單元測試
uv run pytest -q
```

---

## 文件與原始實測戰報

- **本地大型語言模型長週期自主執行第一性原理指南 (`v0.5.1`)：** [English](docs/long-horizon-agentic-harness-v05.md) · [简体中文](docs/long-horizon-agentic-harness-v05.zh-CN.md) · [繁體中文](docs/long-horizon-agentic-harness-v05.zh-TW.md)
- **原始實驗彙整戰報 (`docs/receipts/`)：**
  - [640 項 `c=4` 基線長跑報告（`1.56h`，`4,121` 輪工具呼叫）](docs/receipts/v05_baseline_640_soak_report.md)
  - [第一輪 `A / B / C / D` 對照賽報告（`400` 題）](docs/receipts/v05_round1_abcd_tournament_report.md)
  - [第二輪 `E / F / G / H` 架構對照賽報告（`400` 題）](docs/receipts/v05_round2_efgh_tournament_report.md)
  - [`v0.5.1` Pi 與 Hermes 實機部署驗證及 `504K` 上下文 / `c=16` 極限壓測報告](docs/receipts/v051_beyond_limit_stress_report.md)

---

## 開源授權

Apache License 2.0 —— 詳見 [LICENSE](LICENSE)。
