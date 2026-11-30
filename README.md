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
| 分拣线三态指令 | 结论确定 -> sort（按类分拣）；不确定 -> temp_zone（临时分类区，待人工），并提供临时区导出 |
| 纠正回流再训练 | 审核记录导出 → 低 lr 微调 + rehearsal 防遗忘 → 新模型 |
| 模型卡与统计 | run_id / 骨干 / 阈值 / 标定状态 / 覆盖缺口 / 复核率 / 混淆矩阵 |
| 离线演示 | 前端零 CDN，断网可用；支持公网隧道演示 |

## 2. 当前状态（最近一次记录）

| 项 | 值 |
| --- | --- |
| 训练池 | 39,147 样本 / 4 类（可回收 18,198、其他 7,589、厨余 2,682、有害 1,619） |
| 主模型（现有，偏重） | GCNet-EB3，3 seeds：Accuracy 0.9864 ± 0.0026、macro-F1 0.9793 ± 0.0054 |
| 域内准确率 | household30:test 融合 97.73%（macro-F1 0.9721） |
| 严格未见域 | 19,604 张真实照片：kNN 72.77%，oracle 融合 74.31% |
| 现场实测 | 40 张从未入库真实照片：39 正确接受 / 0 错误接受 / 1 正确弃权 |
| 自动化测试 | 876 项（最近记录） |
| **现状瓶颈（本课题要解决）** | 部署链路合计 **≈540 MB**（41.9+41.9+72.5+337+50），CPU 端到端 **1.6–2.1 s/张** |

## 3. 目标（v2 方案）

| 指标 | 目标 |
| --- | --- |
| 部署模型 | 单模型多任务（4 类 + 12 细类），INT8 ≤ 10 MB |
| 单张延迟 | CPU P95 ≤ 150 ms（224 px，4 线程） |
| 域内准确率 | ≥ 96%（相对 GCNet-EB3 下降 ≤ 1.5 个点） |
| 稳定性 | 72 h 连续运行无线程/内存增长 |

## 4. 架构（简）

~~~
Dashboard(零 CDN 单页) -> Flask 服务 -> ONNX Runtime(CPU, INT8) -> 多任务轻量骨干
                                   |-> SQLite(WAL) 审核记录 -> 原型记忆 -> 回流再训练 -> 新模型
~~~

## 5. 目录结构

| 目录 | 内容 |
| --- | --- |
| `app/` | 服务层：`serve.py`（路由）、`classify4.py`（决策）、`review_store.py`（审核+记忆）、`infer.py`（单所有者推理线程）、`fine4.py`/`clip4.py`/`detect4.py`（可选通道）、`web2/index.html`（Dashboard） |
| `clf4/` | 模型层：数据加载、5 个骨干、两阶段训练、评估、ONNX 导出 |
| `gbt/` | GB/T 四分类与细类语义、投放文案（单一语义来源） |
| `data4/` | 数据集与划分清单（`raw/` 不入 git，`splits/` 入库） |
| `tools/` | 训练队列、量化、基准、评测、探针、截图等工程脚本 |
| `configs/` | `app.yaml`（完整版）/ `app_lite.yaml`（轻量版） |
| `tests/` | 自动化测试（876 项） |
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
& D:\wood\_venv\gpu\Scripts\python.exe -m tools.quantize_onnx --input <fp32.onnx> --mode dynamic --out <int8.onnx>
~~~

## 7. 文档导航

| 文档 | 内容 |
| --- | --- |
| `docs/00_项目总方案_轻量化系统.md` | **总纲**：定位、保留/降级/删除清单、架构、里程碑 |
| `docs/48_论文大纲_系统实现.md` | 7 章大纲 + 图表绑定 + 写作禁区 |
| `docs/49_系统需求与测试规格.md` | F1–F8 / N1–N6 / 测试矩阵 / 验收判据 |
| `docs/50_测试与性能评估执行手册.md` | 怎么跑测试、怎么出图、怎么回填 |
| `docs/51_轻量化选型与部署.md` | **核心实验**：5 模型选型、量化、基准 |
| `docs/04_系统接口契约.md` | v2 系统 API |
| `docs/31_Dashboard设计规格.md` | 前端设计规范 |
| `docs/28/30/39` | 类别映射、审核闭环、数据集与覆盖缺口 |
| `docs/_archive_算法研究线/` | 旧方案（17 份，历史归档，论文不引用） |

## 8. 诚实边界（不得省略）

- 覆盖缺口：废灯管、陶瓷、大骨头/贝壳/榴莲壳、卫生纸/尿不湿**无训练覆盖**；废电池/过期药品/油漆桶/杀虫剂只有代理类；
- 域内 97.73% 与严格未见 72.77% **必须并列**，不得只引用其一；
- `*_demo.onnx` / `*_smoke` 是未训练权重，任何精度数字不得引用。
## 9. 2026-11-30 更新：场景收窄为垃圾处理厂分拣流水线

按开题答辩意见，应用场景限定为**中小型垃圾处理厂的分拣流水线**：垃圾逐份经摄像头 → 系统判类 → 分拣装置；
没把握的送入**临时分类区**，人工分拣并标注，标注结果入库作为后续模型升级依据（不自动训练）。

新增能力：

| 能力 | 说明 |
| --- | --- |
| 三态分拣指令 | `/classify` 返回 `dispatch.action = sort | temp_zone`，`sort_target` 取四大类之一或 `temp_zone` |
| 临时分类区队列 | `GET /review/temp_zone`；人工标注后台 |
| 临时区标注导出 | `GET /review/temp_zone.csv`（UTF-8 BOM），审核台提供“导出临时区标注表”按钮 |
| 吞吐指标 | `/classifier_card` 报 `throughput_img_s`（实测约 200 张/秒，CPU 4 线程） |
| 演示辅助 | `GET /demo/sample/<paper|battery|biological|shoes|noise>`；仪表盘 `?auto=paper` / `?auto=noise` 自动跑一次 |

三口径评测（T-L12，临时区率≤10% 约束）：域内 test 级联准确率 0.9318（复核 5.8%）、
换数据集严格未见 0.9222（复核 1.7%）；详见 `artifacts/clf4/tables/T-L12_scene_eval.json`。
