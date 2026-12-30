# AutoTools 已完成实验成果汇总

本目录收录已完成的两套大规模真实任务工具自演化实验的精简成果（包含实验报告、评估指标 JSON/JSONL、可视化图表及最终自演化出的完整 `tools/` 工具库与回归测试；原始大体积数据集与全量运行轨迹未纳入仓库）。

| 实验 | 规模与设置 | 核心结果（Bare → Evolved） | 终态自演化工具数 | 详情与产物 |
| :--- | :--- | :--- | :---: | :--- |
| **MLE-bench 120-Task GPU 演化 × 官方 OOD** | 120 课程题（30 批 × 4 题，6 大模态）+ 12 题严格零泄露官方 Kaggle MLE-bench OOD | Valid `66.7% → 91.7%` (+25.0 pp) · Above Median `41.7% → 58.3%` · **Medal `16.7% → 33.3%` (2.0×)** · 平均百分位 `42.82% → 59.42%` · 单奖牌成本 `-52.6%` | 9 模块（2,950 LOC） | [mlebench_gpu_120/REPORT.md](mlebench_gpu_120/REPORT.md) · [tools/](mlebench_gpu_120/tools/INDEX.md) |
| **AIRS-Bench 20-Task 演化与配对 A/B** | 20 项官方 AIRS-Bench 任务（10 批 × 2 题）+ 20 题交错配对 A/B | **平均归一化分 `0.4212 → 0.5613` (+33.3%)** · SOTA `1 → 2` · 总 Token `-35.1%` · 耗时 `-14.3%` · 成本 `-15.7%` | 5 模块（含涌现 `llmvote.py`） | [airs_bench_20/README.md](airs_bench_20/README.md) · [tools/](airs_bench_20/tools/INDEX.md) |
