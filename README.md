# 跨域垃圾图像识别：过度自信检测与选择性弃权

**Cross-Domain Garbage Image Recognition with Overconfidence Detection and Selective Deferral**

本科毕业设计项目。研究模型在跨域与分布偏移下的“过度自信”现象，构建从不确定性估计、风险–覆盖率评估到**预算约束下人机协同弃权**的可复现链路，最终给出“需要多少图片转人工复核、精度能提升多少”的量化结论。

## 研究问题

1. 跨域（源域 → 目标域）与分布偏移下，模型的置信度校准如何退化？退化能否在**无标签**条件下被预测？
2. MSP / MC Dropout / 深度集成 / EDL 等不确定性方法，在**风险–覆盖率（AURC）**与预算约束弃权下表现如何、何时失效？
3. 在有限人工预算下，如何选择弃权策略，使“自动通过集”的错误率与人工队列质量同时可控？

## 目录结构

| 目录 | 内容 |
| --- | --- |
| `data/` | M01–M02：类别对齐、固定划分、`samples.csv` / `mapping_report.md` 生成与复验 |
| `analysis/` | M05–M09：产物校验、温度标定、指标（ECE/NLL/Brier/AURC/AUROC/FPR@95TPR）、统计检验、图表报告 |
| `train/` | M03–M04：Colab/Kaggle 微调、logits/ONNX 导出（含隔离区与自检） |
| `app/` | M10–M12：投放引导服务（REST `/predict`、`/healthz`、`/model_card`）与网页演示 |
| `tools/` | 冒烟、ONNX 往返、效率基准、环境快照等工程脚本 |
| `docs/` | 00–17：契约、指标与统计规范、测试与验收、风险、排期等（中文） |
| `configs/` | 实验配置（数据划分比例、温度标定、应用参数） |
| `tests/` | pytest 用例（当前 208 个全部通过） |
| `raw/` `oa/` `txt/` | 调研阶段收集的公开资料（非代码） |
| `codex-prompts/` | 开发过程中的 AI 协作指令与独立评审记录（过程档案） |

## 环境与运行

- 环境：Windows + conda env `wood`（Python 3.13；CPU 版 torch / onnxruntime）
- 一键冒烟（合成数据、全链路 C11）：

```powershell
conda run -n wood python tools\run_smoke.py
```

- 测试：

```powershell
conda run -n wood python -m pytest tests -q --basetemp=.pytest_tmp
```

> 真实训练在 Colab / Kaggle 完成（数据与权重不进仓库）；本仓库保留代码、文档与可复现实验记录。

## 当前状态（2026-10-02）

- 工程链路 M01–M13 + 应用层完成，208 用例全绿，C11 冒烟 PASS
- 数据：源域 TrashNet、目标域 RealWaste（W1 下载与许可核对中）
- 下一步：真实数据跑通 → 温度标定 → 全量指标/图表 → 论文撰写

## 关键约定

- 概率不落盘；`analysis/lib/probs.py::to_probs` 为唯一 softmax 出口
- 风险–覆盖率与 AURC 采用 **kept-set** 口径（E-001/E-002 已裁决，见 `DECISIONS.md`）
- OOD 等两样本指标必须**分层 bootstrap**（`docs/07 §12.1`）
- 指标实现以解析解单测 + 独立复算为准（`tools/crossval_toolbox.py`）

## 反馈

欢迎通过 Issues 或 Pull Request 提出意见；过程性讨论记录在 `codex-prompts/`。
