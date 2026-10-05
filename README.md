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
| `clf4/` | **M12 四分类分支**：GB/T 19095-2019 四大类映射、数据划分、GCNet-EB3 + 4 基线训练/评估/导出（独立于冻结的 `train/`） |
| `data4/` | 四分类数据集区（`raw/` 不入 git；`splits/` 入库）；见 `data4/README.md` |
| `tools/` | 冒烟、ONNX 往返、效率基准、环境快照等工程脚本 |
| `docs/` | 00–18：契约、指标与统计规范、测试与验收、风险、排期、数据就位审计等（中文） |
| `configs/` | 实验配置（数据划分比例、温度标定、应用参数） |
| `tests/` | pytest 用例（当前 **395 个全部通过**，含 `tests/clf4` 26 个与 `tests/app4` 19 个） |
| `raw/` `oa/` `txt/` | 调研阶段收集的公开资料（非代码） |
| `codex-prompts/` | 开发过程中的 AI 协作指令与独立评审记录（过程档案） |

## 四分类投放引导分支（M12，与六类主线并行）

六类（材质口径）无法对应中国《生活垃圾分类标志》GB/T 19095-2019 的四大类
（无有害/厨余），直接把六类结论写成"投放引导"属过度声明。因此新增一条**并行**分支：

| 项 | 内容 |
| --- | --- |
| 类别 | 可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾（12 细类 → 4 大类冻结映射，`clf4/mapping.py`） |
| 数据 | Kaggle 12 细类数据集 → `data4/raw/garbage12/`（不入 git）；划分 `data4/splits/`（入库） |
| 模型 | GCNet-EB3（GCNet 块 + EfficientNet-B3）+ 4 基线（B3/B0/ResNet50/MobileNetV3），两阶段迁移学习 |
| 系统 | `/classify`（四分类 + 投放引导）、`/review`（人工审核落库）、原型记忆（人工确认后立即生效） |
| 界面 | `GET /dashboard`（M12 Dashboard，零 CDN 内联 SVG/CSS）；`GET /` 仍是 M11 六类页面 |
| 文档 | `docs\28` 映射 / `docs\29` 模型对比 / `docs\30` 人工审核 / `docs\31` Dashboard 规格 |

```powershell
# 数据就位后：划分 → 5 模型 × 3 seeds → 汇总评估 → 导出 ONNX
& $CONDA run -n wood python -m clf4.prepare --raw data4/raw/garbage12 --out data4/splits
& $CONDA run -n wood python -m tools.clf4_run_all --seeds 0,1,2 --fine-main
& $CONDA run -n wood python -m clf4.evaluate

# 无真实数据也能跑通工程链路（合成图冒烟；精度无数值意义）
& $CONDA run -n wood python -m clf4.synth --root .clf4_smoke/raw --per-class 14 --size 48

# 演示服务（冒烟权重；含人工审核闭环）
& $CONDA run -n wood python -m app.serve --config configs/app_demo_clf4.yaml --port 5071
# 浏览器打开 http://127.0.0.1:5071/dashboard
```

> 预训练权重（B3/B0/ResNet50/MobileNetV3）已缓存在 `~\.cache\torch\hub\checkpoints`，
> 可离线训练。**覆盖缺口必须如实声明**：有害/厨余各只有 1 个子类，见 `docs\28 §3`。

## 环境与运行

- 环境：Windows + conda env `wood`（Python 3.13；CPU 版 torch / onnxruntime）
- **本机 `conda` 不在 PATH**，且默认控制台为 GBK——先设这两项再跑任何命令（踩过两次，务必照抄）：

```powershell
$CONDA = "C:\Users\13399\anaconda3\Scripts\conda.exe"
$env:PYTHONIOENCODING = 'utf-8'   # 否则打印中文会 UnicodeEncodeError
```
- 一键冒烟（合成数据、全链路 C11）：

```powershell
& $CONDA run -n wood python tools\run_smoke.py
```

- **端到端实验编排**（M03→M04→M06→M07 一条命令，正式实验用）：

```powershell
# 先看计划（不执行）
& $CONDA run -n wood python -m tools.run_pipeline --methods msp,mcd,ens --seeds 0,1,2 --dry-run

# 单方法打通
& $CONDA run -n wood python -m tools.run_pipeline --methods msp --seeds 0

# 正式全矩阵（3 seeds × 3 方法 = 45 次导出）
& $CONDA run -n wood python -m tools.run_pipeline --methods msp,mcd,ens --seeds 0,1,2

# index.csv 异常时从产物 sidecar 无损重建
& $CONDA run -n wood python -m tools.run_pipeline --rebuild-index
```

> `run_pipeline` 的要点：M04 参数名是 `--samples-csv`（M03 是 `--splits-csv`，别写错）；
> `mcd` **复用 msp 权重、不单独训练**（契约 T7）；OOD 拒识只在 `tgt_test` 口径产出
> （ID 侧固定 `tgt_test`，docs\07 §8.1），`src_test` 下的 OOD 行会被剔除并留痕。

- **结果汇总**（metrics → 论文级表格 T1–T6）：

```powershell
& $CONDA run -n wood python -m tools.aggregate_results
# 产出 artifacts/tables/{METRICS_LONG,T1_main,T2_calibration,T3_selective,T6_ood}.csv
#      + SUMMARY.json（覆盖度体检）+ INDEX.md
```

- **配对 bootstrap 统计检验**（E2/E3 的完整矩阵）：

```powershell
# ① 生成 spec（E2: 3 方法两两比；E3: none/src/tgt_oracle 三口径两两比）
& $CONDA run -n wood python -m tools.make_stats_specs                 # 288 个
& $CONDA run -n wood python -m tools.make_stats_specs --list          # 只看会生成什么
& $CONDA run -n wood python -m tools.make_stats_specs --clean         # 删除生成的（不碰手写的）

# ② 批量执行 spec → artifacts/stats/*.json + artifacts/tables/T4_stats_specs.csv
& $CONDA run -n wood python -m tools.run_stats_specs --pattern 'e2__*'
& $CONDA run -n wood python -m tools.run_stats_specs

# ③ 或不做 spec，直接按 (指标, 方法对, seed) 现场跑
& $CONDA run -n wood python -m tools.run_stats --random-baseline
```

> 判据统一为 docs\07 §12.1：`paired=true`，`verdict=significant` ⇔ 差值 95% CI 不跨 0；
> CI 宽度 > 0.5×|点估计| → `inconclusive`。三处入口都调用 `analysis.stats` 的**同一套**实现。

- **一条命令重出全部论文素材**（实验跑完后的唯一入口）：

```powershell
# 索引重建 → 表格(T1–T6) → 统计spec → 配对统计(T4) → 图表(F1–F7)
& $CONDA run -n wood python -m tools.make_all
& $CONDA run -n wood python -m tools.make_all --dry-run           # 只看计划
& $CONDA run -n wood python -m tools.make_all --only tables,figures
```

产出：`artifacts/tables/`（T1–T6 + METRICS_LONG + SUMMARY + INDEX.md）、
`artifacts/stats/`（逐条 verdict）、`artifacts/figures/`（F1–F7 的 .png/.pdf + `manifest.csv`）。

- **服务端弃权阈值标定**（M10 部署前必跑，不要手填阈值）：

```powershell
# 按实测分位点定 threshold / entropy_threshold，并直接回填 configs/app.yaml
& $CONDA run -n wood python -m tools.calibrate_serving `
    --onnx artifacts/models/<run_id>.onnx --ts none --split tgt_val,tgt_test `
    --write-config configs/app.yaml
& $CONDA run -n wood python -m app.serve --config configs/app.yaml --check   # 应退 0
```

> **为什么必须标定**：温度 T 很大时 `softmax(z/T)` 近似均匀，输出熵恒为 $\ln 6\approx1.7915$。
> 若手工设 `entropy_threshold=1.20`，**任何输入都被判 OOD**、`/predict` 永远返回
> `class_name="unknown"`（A1 的 accept 分支不可达）。本机实测踩到过这个组合。

- 测试：

```powershell
& $CONDA run -n wood python -m pytest tests -q
```

> `pytest.ini` 固定 `--basetemp=.pytest_tmp`：系统临时目录下可能残留权限异常的
> `pytest-of-<user>` 目录，会让 `tmp_path` 在 setup 阶段就 `WinError 5`（本机踩到过）。

> 真实训练在 Colab / Kaggle 完成（数据与权重不进仓库）；本仓库保留代码、文档与可复现实验记录。

### GPU 训练环境（本机 RTX 4060）

本机**已经可以训练**（NVIDIA GeForce RTX 4060 Laptop，8 GB，driver 560.94），不再只能依赖 Colab/Kaggle：
独立 venv `D:\wood\_venv\gpu`（Python 3.13.16 + torch 2.14.1+cu126），入口统一走 `tools\gpu_python.cmd`。
**分析与验收仍以 conda env `wood`（CPU）为唯一已验证基线**，GPU 环境只用于训练与导出。
构建序列、三项验收实测与 5 个坑见 `docs\17_环境验证日志.md` §14（`requirements-gpu.txt` 顶部含可照抄命令）。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
tools\gpu_python.cmd -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"   # True / RTX 4060
tools\gpu_python.cmd -m pytest tests                     # GPU venv 内全绿（别再加 -q：会吞掉末尾汇总行）
tools\gpu_python.cmd -m train.finetune --config configs/train_msp.yaml --seed 0
```

> ⚠️ `docs\00 §5.1` 的「本机无 GPU / 本机不做训练」约定**已失效**（硬件事实见 `docs\17` §13/§14）；
> 训练主路径是否从 Colab 改到本机，需按 `DECISIONS.md` 流程修订——**未擅自改动基线**。

## 当前状态（2026-10-04）

- 工程链路 M01–M13 + 应用层完成；**304 用例全绿**
  （212 → +8 `test_run_pipeline` → +12 `test_aggregate_results` → +15 `test_runindex` → +11 `test_ood_score` → +4 `verdict_rule` → +12 `test_make_all` → +14 `test_calibrate_serving` → +16 `test_stratified_limit`）
- **数据层已闭环**（2026-10-03）：TrashNet 2527 + RealWaste 4752（含 OOD 1165）与官方计数一致；C1 `data.prepare` / C2 `data.validate` 退 0、D1–D10 全 PASS；划分产物已入库（`data/splits/`）——详见 `docs/18_数据就位审计报告.md` §7
- **M03 训练已实测**（2026-10-03，Colab T4）：1769 训练 / 379 验证，8 epochs 早停，**107 秒**，best val acc 0.9314；`docs\00 §8.3` 已据此从 10–17 h 下调到 5–10 h
- **端到端编排器已跑通**（2026-10-04）：`tools/run_pipeline.py` 串起 M03→M04→M06→M07，本机真实数据全链路退 0
- **结果汇总与统计入口已就位**（2026-10-04）：`tools/aggregate_results.py`（T1–T6 + 覆盖度体检）、
  `tools/make_stats_specs.py` + `tools/run_stats_specs.py`（288 个 E2/E3 spec 的生成与批量执行）、
  `tools/run_stats.py`（含随机基线）
- 下一步：在 Kaggle 跑 M04 全量 5-split 导出（`docs\21`）→
  `make_stats_specs` → `run_stats_specs` → `aggregate_results` → 论文图表

## 已知问题（待 Codex 定契约口径）

- `analysis.metrics` 在能于 `index.csv` 找到 `ood_test` 时会**自动补算 OOD 行**，
  即使当前产物是 `src_test`；而 docs\07 §8.1 规定 ID 侧恒为 `tgt_test`。
  编排器已剔除该行并写 `meta.ood_rows_removed` 留痕，但**契约层未定义**
  "源域 ID 侧的拒识指标"，需要补一句或明确不报。
- `src_acc` 不可得时 `loss_recovered@*` 走 bootstrap 会吞 268 次
  `TypeError: float() argument must be ... not 'NoneType'`（有 warning，值写 null 正确）——
  建议在算 CI 前先判空，避免无意义的重采样开销与噪音。

## 已修缺陷（有回归测试）

- **`--limit-train` 把训练集截成单类（2026-10-04 修）**：`data/splits/samples.csv`
  是**按类别分块排序**的，`src_train` 前 64 行全是 cardboard。早期实现取前缀，
  于是 `--limit-train 64 --limit-val 32` 把训练集与验证集都砍成单类 →
  模型"恒输出 cardboard"，`val_acc = 0.969` 是**单类验证集的假象**，
  而该权重在 src_test 上 accuracy 仅 0.145（6 类随机基线 0.167，**比随机还差**）。
  **修法**：`train/finetune.py::limit_rows_stratified()` 按类分层截断（各类差 ≤ 1、
  同 seed 可复现），日志新增 `data_loaded` 事件写逐类计数，单类退化一眼可见。
  **实测**：src_test acc 0.145 → **0.818**、tgt_test acc 0.132 → **0.416**、
  tgt_test ECE 0.606 → **0.167**。回归测试 `tests/train/test_stratified_limit.py`（16 例）。
  详见 `docs\17 §12`。

- **E6 的 OOD 分数跨量纲比较（2026-10-04 修）**：`docs\07` 有**两套**不确定性分数——
  §3.2 是 **E5 用**的方法专属分数（mcd=预测熵 ∈[0,log 6]、ens=互信息），
  §8.1 规定 **E6 用**统一的 `1 − max_c p` ∈[0,1]。早期实现让 E6 复用了 §3.2 的
  `_rank_score_for`，于是 **ID 侧是 `1−max p`、OOD 侧（mcd）却是预测熵**，
  两个不同量纲的数被塞进同一个 AUROC。
  **后果**：mcd 在 T≈78 时 OOD 侧均值 1.79 vs ID 侧 0.83，AUROC 虚高到 **1.000**
  （看起来"拒识完美"，实际只是比较了两种不同的量）。
  **修法**：新增 `_ood_score()` 统一用 `1 − max_c p`，只供 E6 使用；
  `_rank_score_for()` 保持 §3.2 行为不变（E5 仍按方法各取所长）。
  **实测**：msp 0.6666 / mcd **0.966 → 0.6671**。
  回归测试见 `tests/analysis/test_ood_score.py`（含"混用会虚高"的缺陷复现测试）。

## 关键约定

- 概率不落盘；`analysis/lib/probs.py::to_probs` 为唯一 softmax 出口
- 风险–覆盖率与 AURC 采用 **kept-set** 口径（E-001/E-002 已裁决，见 `DECISIONS.md`）
- OOD 等两样本指标必须**分层 bootstrap**（`docs/07 §12.1`）
- 指标实现以解析解单测 + 独立复算为准（`tools/crossval_toolbox.py`）

## 反馈

欢迎通过 Issues 或 Pull Request 提出意见；过程性讨论记录在 `codex-prompts/`。
