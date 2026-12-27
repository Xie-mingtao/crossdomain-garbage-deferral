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
| 社区投放页 | `/community`：居民拍照 → 四类/细类 + 三步建议；不确定时提示咨询督导员，不下发分拣动作 |
| 访问口令登录 | `WOOD_ACCESS_PASSWORD` 启用 `/login`；`wood_session` Cookie 默认 30 天滑动续期、HttpOnly/SameSite=Lax；`/logout` 退出；受保护路由见 docs/62 |
| 审核队列按类别筛选 | `/review/queue?category=recyclable|hazardous|kitchen|residual|unknown`；审核台下拉显示各类数量，默认前 5 条可展开 |
| 反馈建议 | `/feedback` 公开收集导师/同学建议（身份、1–5 分、文字）；`/feedback/list` 登录后可读 |
| 无法识别转人工 | 低置信/高熵 → 「无法识别 · 待人工补充」，审核台自动激活 |
| 人工审核闭环 | 四类按钮 + 细类 + 备注 + 幂等落库；**人工结论下一张图即生效**（原型记忆热加载） |
| 分拣线三态指令 | 结论确定 -> sort（按类分拣）；不确定 -> temp_zone（临时分类区，待人工），并提供临时区导出 |
| 标注沉淀与离线升级 | 审核记录导出 → 人工评估后离线微调（低 lr + rehearsal 防遗忘）→ 新模型；不自动训练 |
| 模型卡与统计 | run_id / 骨干 / 阈值 / 标定状态 / 覆盖缺口 / 复核率 / 混淆矩阵 |
| 离线演示 | 前端零 CDN，断网可用；支持公网隧道演示 |

## 2. 当前状态（2026-12-18，终稿口径）

| 项 | 值 |
| --- | --- |
| 训练池 | 39,147 样本 / 4 类（可回收 18,198、其他 7,589、厨余 2,682、有害 1,619） |
| 部署模型 | MobileNetV3-Large 多任务学生（4 类 + 12 细类），知识蒸馏自两个 EfficientNet-B0 种子集成 |
| 域内 test | 蒸馏学生四类 0.9180（2,830 张）；级联后 0.9318，复核率 5.8% |
| 换数据集严格未见 | 级联 0.9222，复核率 1.7%（garbage12 + trashnet，5,023 张） |
| 模型体积 / 延迟 | 学生 FP16 8.07 MB；CPU 四线程 P50 4.16 ms、P95 9.13 ms；吞吐约 200 张/秒 |
| 单任务/多任务消融 | ST 四类 0.9111、ST 细类 0.9088；MT 0.9060 / 0.9052（低 0.51/0.35 点）；双单任务 16.18 MB / 7.49 ms，多任务 8.07 MB / 3.84 ms |
| 新类增量 | 新类留出 +1.98 点 < +5 门限，门禁 reject，未替换线上模型 |
| 72 h 长跑 | 墙钟 72.0 h（主机休眠 9.51 h，有效活跃 62.5 h）；209,456 请求、0 错误、0 重启；VMS 漂移 +0.77 MB |
| 自动化测试 | **1,053 项全通过**（2026-12-23，含 scene、登录会话、队列筛选与反馈测试） |
| 访问与分享 | 访问口令登录 + 30 天滑动会话；审核队列按类别筛选；公开反馈页；长期公网入口见 docs/62（需域名/Cloudflare Named Tunnel 或 VPS） |
| 论文终稿 | 45 页、22,144 字、17 表、13 图（`论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.pdf`）；6.2.6 为访问控制/分享/反馈新节 |

> 搁置项（用户 2026-12-18 指示）：SUS 有效问卷、严格连续 72 h 长跑复跑暂不处理；
> 论文 6.6/7.2 已如实披露有效问卷为 0、72 h 墙钟含 9.51 h 主机休眠，不写成严格连续 72 h。

## 3. 目标（v2 方案）

| 指标 | 目标 |
| --- | --- |
| 部署模型 | 单模型多任务（4 类 + 12 细类），INT8 ≤ 10 MB |
| 单张延迟 | CPU P95 ≤ 150 ms（224 px，4 线程） |
| 域内准确率 | ≥ 96%（相对 GCNet-EB3 下降 ≤ 1.5 个点） |
| 稳定性 | 72 h 连续运行无线程/内存增长 |

> 达成情况（终稿）：模型 8.07 MB 与 P95 9.13 ms 达标；域内级联 0.9318 未达到 ≥96% 的开题目标，论文 7.2 已如实说明；
> 72 h 为墙钟计时、含 9.51 h 主机休眠（有效活跃 62.5 h），未观察到泄漏，但不能称为严格连续 72 h。

## 4. 架构（简）

~~~
社区投放页 / 分拣线看板(零 CDN 单页) -> Flask 服务 -> ONNX Runtime(CPU, FP16) -> MobileNetV3-Large 多任务学生
                                   |-> SQLite(WAL) 审核记录 -> 原型记忆 -> 人工标注导出 -> 离线评估升级（不自动训练）
~~~

## 5. 目录结构

| 目录 | 内容 |
| --- | --- |
| `app/` | 服务层：`serve.py`（路由）、`classify4.py`（决策）、`review_store.py`（审核+记忆）、`infer.py`（单所有者推理线程）、`fine4.py`/`clip4.py`/`detect4.py`（可选通道）、`web2/index.html`（分拣线看板）、`web2/community.html`（社区投放页） |
| `clf4/` | 模型层：数据加载、5 个骨干、两阶段训练、评估、ONNX 导出 |
| `gbt/` | GB/T 四分类与细类语义、投放文案（单一语义来源） |
| `data4/` | 数据集与划分清单（`raw/` 不入 git，`splits/` 入库） |
| `tools/` | 训练队列、量化、基准、评测、探针、截图等工程脚本 |
| `configs/` | `app.yaml`（完整版）/ `app_lite.yaml`（轻量版） |
| `tests/` | 自动化测试（1,053 项） |
| `docs/` | 现行文档见 `docs/01`；旧方案归档于 `docs/_archive_算法研究线/` |
| `analysis/` `train/` | **legacy**：旧算法研究线代码，保留作历史证据，论文不引用 |

## 6. 快速开始

~~~powershell
# 启动服务（轻量 profile）
& "D:\wood\_venv\gpu313\Scripts\python.exe" -m app.serve --config configs/app_lite.yaml --port 5080
# 浏览器打开 http://127.0.0.1:5080/dashboard
# 社区投放页 http://127.0.0.1:5080/community

# 全量测试
& "D:\wood\_venv\gpu313\Scripts\python.exe" -m pytest tests -q --basetemp=D:\wood\.tmp\pt -p no:cacheprovider

# 登录保护 + 分享（生成随机口令/会话密钥 → 启动）
& "D:\wood\_venv\gpu313\Scripts\python.exe" tools\share_setup.py
& "D:\wood\_venv\gpu313\Scripts\python.exe" tools\start_shared.py
# 浏览器打开 http://127.0.0.1:5195/login（口令见 artifacts\share\access.txt）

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
| `docs/62_长期访问与分享方案.md` | 长期 HTTPS 入口、登录会话、审核筛选、反馈与分享步骤 |

## 8. 诚实边界（不得省略）

- 覆盖缺口：废灯管、陶瓷、大骨头/贝壳/榴莲壳、卫生纸/尿不湿**无训练覆盖**；废电池/过期药品/油漆桶/杀虫剂只有代理类；
- 最终轻量口径必须并列：域内蒸馏学生 **0.9180**、域内级联 **0.9318**（复核 5.8%）、换数据集严格未见 **0.9222**（复核 1.7%）；早期重模型 0.9864 / 97.73% / 72.77% 只作历史参照，不是最终系统指标；
- 72 h 长跑为墙钟计时，主机休眠 9.51 h、有效活跃 62.5 h，**不能写成严格连续 72 h**；SUS 有效问卷为 0，**不写 SUS 均值**；
- `*_demo.onnx` / `*_smoke` 是未训练权重，任何精度数字不得引用。
## 9. 2026-12-14 更新：双场景（社区投放 + 分拣线自动分拣）

应用场景明确为两类，**共用同一套轻量模型与服务**，差异只在前端交互与异常处置：

1. **社区投放引导**：普通居民对某件垃圾拿不准时，用手机拍照（`/community`），系统返回四类、细类与三步投放建议；
   系统没有把握时提示补拍或咨询社区垃圾分类督导员，不给出确定的错误类别。
2. **垃圾处理厂分拣线**：垃圾逐份经摄像头 → 系统判类 → 分拣装置；没把握的送入**临时分类区**，
   人工分拣并标注，标注结果入库作为后续模型升级依据（不自动训练）。

分拣线仍是异常处置与样本沉淀的重点；社区场景复用同一模型与 `/classify`，通过 `scene=community|line` 区分。

新增能力：

| 能力 | 说明 |
| --- | --- |
| 三态分拣指令 | `/classify` 返回 `dispatch.action = sort | temp_zone`，`sort_target` 取四大类之一或 `temp_zone` |
| 社区投放页 | `GET /community`；`scene=community` 时响应回显 `scene.mode/audience` |
| 临时分类区队列 | `GET /review/temp_zone`；人工标注后台 |
| 临时区标注导出 | `GET /review/temp_zone.csv`（UTF-8 BOM），审核台提供“导出临时区标注表”按钮 |
| 吞吐指标 | `/classifier_card` 报 `throughput_img_s`（实测约 200 张/秒，CPU 4 线程） |
| 演示辅助 | `GET /demo/sample/<paper|battery|biological|shoes|noise>`；仪表盘 `?auto=paper` / `?auto=noise` 自动跑一次 |
| SUS 问卷 | `python tools/sus_server.py --port 5196` → `http://<局域网IP>:5196/sus`；`tools/sus_score.py` 汇总 |

三口径评测（T-L12，临时区率≤10% 约束）：域内 test 级联准确率 0.9318（复核 5.8%）、
换数据集严格未见 0.9222（复核 1.7%）；详见 `artifacts/clf4/tables/T-L12_scene_eval.json`。
