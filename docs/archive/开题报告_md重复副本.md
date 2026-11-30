# 轻量化迁移学习驱动的垃圾投放引导系统

**A Lightweight Transfer-Learning Driven Garbage Disposal Guidance System**

本科毕业设计（论文题目已定稿）。本仓库同时是**论文的实现载体**与**可运行的演示系统**。

> 定位：**工程型系统论文**——研究并实现一个 CPU 可跑、离线可用、模型 ≤10 MB、单张 ≤150 ms 的
> GB/T 19095-2019 四分类投放引导系统，核心是「模型选型与压缩 + 系统实现 + 人机协同审核闭环 + 系统评测」。
> 不再研究跨域校准 / 过度自信 / 选择性弃权（旧方案已归档，见 `docs/_archive_算法研究线/`）。

## 1. 系统能力

| 能力 | 说明 |
| --- | --- |
| 四大类识别 | 可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾（GB/T 19095-2019） |
| 细类识别 | 12 细类（如「纸张」「棕色玻璃瓶」），回答「具体是什么东西」 |
| 投放指引 | 每类 3 步操作 + 桶色 |
| 无法识别转人工 | 低置信/高熵 → 「无法识别 · 待人工补充」，审核台自动激活 |
| 人工审核闭环 | 四类按钮 + 细类 + 备注 + 幂等落库；**人工结论下一张图即生效**（原型记忆热加载） |
| 纠正回流再训练 | 审核记录导出 → 低 lr 微调 + rehearsal 防遗忘 → 新模型 |
| 模型卡与统计 | run_id / 骨干 / 阈值 / 标定状态 / 覆盖缺口 / 复核率 / 混淆矩阵 |
| 离线演示 | 前端零 CDN，断网可用；支持公网隧道演示 |

## 2. 当前状态（最近一次记录）

| 项 | 值 |
| --- | --- |
| 训练池 | 39,147 样本 / 4 类（可回收 18,198、其他 7,589、厨余 2,682、有害 1,619） |
| 主模型 | MobileNetV3-L 蒸馏学生，FP16，8.07 MB；粗类 test 0.9180（n=2,830） |
| 兜底模型 | EfficientNet-B0，FP16，7.72 MB；粗类 test 0.9304 |
| 自动学习 | 首轮新类增益未达门槛，离线门禁判拒绝；随后人工放行 `auto_20261029_2333`（canary 0.1，审计可追溯）；第 2 轮被 holdout 门禁拒绝 |
| 在线性能 | 模型 P50 4.0 / P95 5.9 ms；HTTP 端到端 P50 37 / P95 59 ms（n=300） |
| 自动化测试 | **1,029 项全绿**（2026-10-30） |
| 上线审计 | `promotion.mode=manual_override`；证据见 `artifacts/clf4/tables/T-A1_auto_model_audit.json` |
| 开放集边界 | T-A2：3% 已知误拒下，TACO 真 OOD 拒识 19.4%→22.2%（95% CI 重叠），见 `T-A2_novelty_holdout.json` |

## 3. 目标（v2 方案）

| 指标 | 目标 |
| --- | --- |
| 部署模型 | 单模型多任务（4 类 + 12 细类），FP16 ≤ 10 MB（INT8 实测不可用，见 docs/51） |
| 单张延迟 | CPU P95 ≤ 150 ms（224 px，4 线程） |
| 域内准确率 | ≥ 96%（相对 GCNet-EB3 下降 ≤ 1.5 个点） |
| 稳定性 | 72 h 连续运行无线程/内存增长 |

## 4. 架构（简）

~~~
Dashboard(零 CDN 单页) -> Flask 服务 -> ONNX Runtime(CPU, FP16) -> 多任务轻量骨干
                                   |-> SQLite(WAL) 审核记录 -> 原型记忆 -> 回流再训练 -> 新模型
                                   |-> 自动学习候选池 -> 离线门禁 -> canary -> 在线监控/回退
~~~

## 5. 目录结构

| 目录 | 内容 |
| --- | --- |
| `app/` | 服务层：`serve.py`（路由）、`classify4.py`（决策）、`canary.py`（在线护栏）、`review_store.py`（审核+记忆）、`infer.py`（单所有者推理线程）、`fine4.py`/`clip4.py`/`detect4.py`（可选通道）、`web2/index.html`（Dashboard） |
| `clf4/` | 模型层：数据加载、5 个骨干、两阶段训练、评估、ONNX 导出 |
| `gbt/` | GB/T 四分类与细类语义、投放文案（单一语义来源） |
| `data4/` | 数据集与划分清单（`raw/` 不入 git，`splits/` 入库） |
| `tools/` | 训练队列、量化、基准、评测、探针、截图等工程脚本 |
| `configs/` | `app.yaml`（完整版）/ `app_lite.yaml`（轻量版） |
| `tests/` | 自动化测试（1,029 项） |
| `docs/` | 现行文档见 `docs/01`；旧方案归档于 `docs/_archive_算法研究线/` |
| `analysis/` `train/` | **legacy**：旧算法研究线代码，保留作历史证据，论文不引用 |

## 6. 快速开始

~~~powershell
# 启动服务（轻量 profile）
& "D:\wood\_venv\gpu313\Scripts\python.exe" -m app.serve --config configs/app_lite.yaml --port 5080
# 浏览器打开 http://127.0.0.1:5080/dashboard

# 全量测试
& "D:\wood\_venv\gpu313\Scripts\python.exe" -m pytest tests -q --basetemp=D:\wood\.tmp\pt -p no:cacheprovider

# 训练（GPU 环境）与量化
& "D:\wood\_venv\gpu313\Scripts\python.exe" -m clf4.train --model mobilenet_v3_large --seed 0 --multi-task
& D:\wood\_venv\gpu313\Scripts\python.exe -m tools.quantize_onnx --input <fp32.onnx> --mode dynamic --out <int8.onnx>
~~~

## 7. 文档导航

| 文档 | 内容 |
| --- | --- |
| `docs/00_项目总方案_轻量化系统.md` | **总纲**：定位、保留/降级/删除清单、架构、里程碑 |
| `docs/48_论文大纲_系统实现.md` | 7 章大纲 + 图表绑定 + 写作禁区 |
| `docs/49_系统需求与测试规格.md` | F1–F8 / N1–N6 / 测试矩阵 / 验收判据 |
| `docs/50_测试与性能评估执行手册.md` | 怎么跑测试、怎么出图、怎么回填 |
| `docs/51_轻量化选型与部署.md` | **核心实验**：5 模型选型、量化、基准 |
| `docs/52_自动学习闭环设计.md` | 候选池、Path A/B 自动标注、增量训练、holdout 与门禁 |
| `docs/54_canary运行监控与自动回退.md` | 在线 unknown/error 与延迟监控、自动回退、指针审计 |
| `docs/55_判别性留出集与开放集评估.md` | T-A2 真 OOD holdout、区间与局限 |
| `docs/04_系统接口契约.md` | v2 系统 API |
| `docs/31_Dashboard设计规格.md` | 前端设计规范 |
| `docs/28/30/39` | 类别映射、审核闭环、数据集与覆盖缺口 |
| `docs/_archive_算法研究线/` | 旧方案（17 份，历史归档，论文不引用） |

## 8. 诚实边界（不得省略）

- 覆盖缺口：废灯管、陶瓷、大骨头/贝壳/榴莲壳、卫生纸/尿不湿**无训练覆盖**；废电池/过期药品/油漆桶/杀虫剂只有代理类；
- 准确率必须按同一模型、同一数据集并列标注 n 与口径；不得把旧 GCNet-EB3 六类线的域内/严格未见数字与当前多任务模型混成一组；
- 轻量主线必须同时披露 test 粗类 0.9180 与三级决策后的 0.9337，不能把级联结果写成单模型精度；
- 自动学习第 1 轮是门禁拒绝后人工放行，不能写成“门禁通过”；第 2 轮被自动拒绝。两者都应如实披露；
- `*_demo.onnx` / `*_smoke` 是未训练权重，任何精度数字不得引用。

