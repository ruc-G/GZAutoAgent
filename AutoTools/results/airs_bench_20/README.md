# AIRS-Bench 20-Task 工具自演化与配对 A/B 实验结果

在全部 20 项官方 AIRS-Bench 任务上执行 10 轮课程演化（`batch_size=2`，Solver 与 Librarian 均使用 `deepseek-flash`），随后进行严格交错配对的 **Bare（0 工具）vs Evolved（自演化 5 工具库）** A/B 评测。

---

## 1. 配对 A/B 汇总结果（`ab_airs20.json`）

| 指标 | Bare（0 工具） | Evolved（5 工具） | 变化 |
| :--- | :---: | :---: | :---: |
| **Valid Submission 率** | 75.0% (15/20) | 75.0% (15/20) | 0.0 pp |
| **平均 Normalized Score** | 0.4212 | **0.5613** | **+0.1401（+33.3% 相对提升）** |
| **超越 SOTA 任务数** | 1 | **2** | **+1** |
| **工具采用率** | 0.0% | **50.0%** | +50.0 pp |
| **平均轮数 / 题** | 20.40 | **17.65** | **-13.5%** |
| **平均耗时 / 题** | 582.9s | **499.5s** | **-14.3%** |
| **平均总 Token / 题** | 553.4k | **359.0k** | **-35.1%** |
| **平均 Output Token / 题** | 19.5k | **15.2k** | **-22.4%** |
| **平均成本 / 题** | $0.0950 | **$0.0801** | **-15.7%** |
| **20 题总成本** | $1.9006 | **$1.6014** | **-15.7%** |

*课程演化阶段总计 10 轮（20 题），课程求解花费 `$2.55`，Librarian 维护花费 `$0.87`。*

---

## 2. 逐题配对明细（20 题）

| 任务 | Bare Score (Turns / Cost) | Evolved Score (Turns / Cost) | 使用工具 |
| :--- | :---: | :---: | :--- |
| `a01_CoreferenceResolutionSuperGLUEWSCAccuracy` | 0.0000 (17 / $0.0231) | 0.0000 (22 / $0.0271) | - |
| `a02_MathQuestionAnsweringSVAMPAccuracy` | **1.3739** (19 / $0.3602) | 1.2315 (25 / $0.3224) | `dataset_io`, `submit` |
| `a03_TextualClassificationSickAccuracy` | **0.9791** (18 / $0.0318) | 0.9563 (24 / $0.0479) | `dataset_io`, `submit`, `textclf` |
| `a04_CvMolecularPropertyPredictionQm9MeanAbsoluteError` | 0.7291 (11 / $0.0132) | **0.7818** (11 / $0.0274) | - |
| `a05_QuestionAnsweringFinqaAccuracy` | **0.0151** (13 / $0.0160) | 0.0000 (27 / $0.4509) | `envprobe` |
| `a06_TimeSeriesForecastingSolarWeeklyMAE` | **0.9073** (43 / $0.2034) | 0.8658 (8 / $0.0087) | - |
| `a07_TextualSimilaritySickSpearmanCorrelation` | 0.0000 (25 / $0.0252) | **1.0912** (22 / $0.0251) | `dataset_io`, `envprobe`, `submit` |
| `a08_GMolecularPropertyPredictionQm9MeanAbsoluteError` | **0.8797** (14 / $0.0209) | 0.8598 (11 / $0.0166) | `dataset_io`, `envprobe`, `submit` |
| `a09_CoreferenceResolutionWinograndeAccuracy` | 0.0459 (20 / $0.0282) | **0.6997** (12 / $0.0155) | `dataset_io`, `submit` |
| `a10_TimeSeriesForecastingRideshareMAE` | 0.0000 (31 / $0.0944) | **0.9047** (13 / $0.0175) | - |
| `a11_ReadingComprehensionSquadExactMatch` | 0.0040 (17 / $0.0427) | **0.0464** (25 / $0.0561) | - |
| `a12_R2AbsMolecularPropertyPredictionQm9MeanAbsoluteError` | 0.7582 (20 / $0.0588) | **0.8407** (24 / $0.0482) | - |
| `a13_CodeRetrievalCodeXGlueMRR` | 0.3928 (16 / $0.0318) | **0.4397** (18 / $0.0249) | `dataset_io`, `envprobe` |
| `a14_GraphRegressionZincMae` | **0.3762** (17 / $0.0286) | 0.0000 (6 / $0.0082) | - |
| `a15_QuestionAnsweringDuoRCAccuracy` | 0.4258 (18 / $0.0377) | **0.8903** (12 / $0.0194) | - |
| `a16_U0MolecularPropertyPredictionQm9MeanAbsoluteError` | 0.4464 (14 / $0.0227) | **0.6721** (14 / $0.0227) | `dataset_io`, `envprobe` |
| `a17_QuestionAnsweringEli5RougeL` | **0.4150** (16 / $0.0356) | 0.3793 (12 / $0.0138) | `dataset_io` |
| `a18_TimeSeriesForecastingKaggleWebTrafficMASE` | 0.0000 (29 / $0.0627) | 0.0000 (14 / $0.0353) | `dataset_io`, `submit` |
| `a19_CodeGenerationAPPSPassAt5` | 0.0000 (27 / $0.7289) | 0.0000 (22 / $0.3617) | - |
| `a20_SentimentAnalysisYelpReviewFullAccuracy` | **0.6750** (23 / $0.0347) | 0.5664 (31 / $0.0519) | - |

---

## 3. 自演化出的工具库（5 模块，含涌现式 LLM 投票原语）

完整索引见 [tools/INDEX.md](tools/INDEX.md)：
- `tools/dataset_io.py`：毫秒级元数据探查 + 有界数据加载与自动列角色检测（兼容 list/array 列）。
- `tools/envprobe.py`：一次性探测本地离线 HF 缓存、GPU 与 `transformers` API 签名。
- `tools/llmvote.py`：基于 `btls_sdk.llm()` 与 `parallel()` 自发涌现的可断点续跑并行多数投票工具。
- `tools/submit.py`：CWD 鲁棒的 `submission.csv` 写入与校验器。
- `tools/textclf.py`：秒级多配置 TF-IDF 交叉验证文本基线。

---

## 4. 可视化图表与原始产物

- 原始数据：[ab_airs20.json](ab_airs20.json) · [batch_summary.json](batch_summary.json) · [state.json](state.json) · [task_log.jsonl](task_log.jsonl)

![Leaderboard and Paired A/B](figures/fig1_leaderboard_and_ab.png)
![Per-Task and Category Breakdown](figures/fig2_pertask_and_category.png)
![Evolution and LLM Tool Emergence](figures/fig3_evolution_and_llm_emergence.png)
![Tool Evolution](figures/fig4_tool_evolution.png)
![Token and Time Efficiency](figures/fig5_token_and_time.png)
