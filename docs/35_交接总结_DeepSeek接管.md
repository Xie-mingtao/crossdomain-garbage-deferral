# docs\35 交接总结（DeepSeek 接管，2026-10-05 17:2x 暂停点）

> **口径声明（2026-11-30 起生效）**：本文件的应用场景统一为**垃圾处理厂分拣流水线**，
> 识别不确定的样本进入**临时分类区**、由人工标注后沉淀（不自动训练）。
> 文件中较早段落若出现“社区居民 / 自动学习闭环”等表述，属历史记录，以本条为准。


> 用途：**暂停交接**。谁接手、做了哪些改动、实测到什么程度、还有哪些没做完、怎么继续。
> 配套阅读：docs\34（闭环与运行手册）、docs\28/29/30/31/33（分项设计）、DECISIONS.md §四（D-7…D-17）。

## 0. 一句话结论

在**不动论文主线**（六类 /predict、45 个 .npz、E1–E7、契约 docs\04 §7）的前提下，把 GB/T 四分类产品面从「只有骨架」做到「**主模型训练完成并已接入服务、四类识别实测全对、人工审核闭环两级打通、Dashboard 重做上线**」；
剩余的是「把模型对比表跑满（4 条基线 × 3 seeds）」和「训练 TACO 多目标检测权重」。

## 1. 本轮 7 个提交（全部已 push 到 origin/main，工作区干净）

| commit | 内容 |
| --- | --- |
| 4d92bbe | 四分类数据与工具链闭环（D-10..D-16）：划分按内容去重、gbt taxonomy、三数据集清单、检测/标定/回流工具 |
| 9d65ff8 | 后端闭环 v2 + Dashboard 重做（细类/多目标/审核回流 UI 全链路） |
| 8b23d31 | 训练运维加固（计划任务 + 互斥锁 + 断点续跑）、e2e 验收脚本、docs\34、D-17 决策 |
| 24c3df3 | D-17 记忆 margin 守卫（退化画像不再 accept_memory） |
| fd6f663 | GCNet-EB3 训练完成并接入服务（T8–T11/T17 + F8/F10） |
| 6e1fdfb | 纠正回流再训练读取整数 category_id |
| 45aceed | 队列 stop flag 改为「暂停」而非「结束」 |

## 2. 改了哪些东西（按层）

### 2.1 数据与语义（新增为主）

- 三数据集归位 `data4/raw/`（gitignore）：garbage12（15 515 张，四分类 + 12 细类）、TrashNet（2 527 张，跨域评测）、TACO（COCO 检测，4 784 框 / 1 500 图）。
- 新增 `gbt/`：`taxonomy.py`（四分类 + 12/6/60 细类映射 + 投放文案 + 语义色，**规范 key = residual**，other 仅入参别名）、`garbage12.py`、`trashnet.py`、`taco.py`；`tools/gbt_build.py` 一键重建/自检。
- **缺陷修复 D-16**：`clf4/prepare.py` 原按样本独立分层，实测有 **6 组同 sha1 图片跨 train/test 泄漏**（测试集污染）；改为按 `file_sha1` 分组分配，重划后 10 855/2 330/2 330、`split_leakage()=={}`，补 2 条回归单测。
- 产物：`data4/splits/{samples4.csv,samples_trashnet.csv,taco_objects.csv,taco_images.csv,mapping_report4.md,mapping_report4_taco.md,gbt_manifest4.json}`。

### 2.2 模型与训练

- `clf4/`（GCNet-EB3 主 + EfficientNet-B3/B0、ResNet50、MobileNetV3 基线）：两阶段迁移学习（冻结骨干 5 ep → 全解冻差分 lr 20 ep，cosine + early-stop 5 + AMP + 逆频率类权重 + macro-F1 选模型）；`--fine` 跑 12 细类附录。
- 新增工具：`tools/wire_clf4_config.py`（val 分位点标定 τ_conf/τ_entropy 并回填 configs/app.yaml 且置 calibrated=true）、`tools/eval_clf4_cross.py`（TrashNet 跨域 T17/F10）、`tools/retrain_from_reviews.py`（纠正回流再训练 T16）。
- 训练运维：`tools/clf4_queue.ps1`（顺序跑 5 模型 × 3 seeds，失败重试 3 次后中止）、`tools/clf4_watchdog.ps1`（全局互斥锁 + 单实例）、Windows 计划任务 `wood_clf4_queue`（每 3 分钟守护，**被杀自动续跑**）、`--skip-existing` 断点续跑。
- 导出：`artifacts/clf4/models/gcnet_eb3.onnx`（opset 17 + dynamic batch，**双输出 logits/embedding**，43.9 MB）。

### 2.3 后端（additive，/predict 一字未改）

- `/classify` 升 `schema_version=2`：coarse4{code,label_zh,label_en,conf,probs}、fine(top-3)、detections、n_items、memory、research6、timing_ms、guidance、fallback 及原因明细；
- **三态决策**：accept / accept_memory / unknown（主标签「**无法识别 · 待人工补充**」，模型猜测降级为次要 chip，审核台自动激活）；
- 新增 `app/fine4.py`（12 细类头，ONNX/torch 双后端）、`app/detect4.py`（TACO FRCNN 检测，权重缺失时全图单框回退且 fallback=true）、`app/taxonomy4.py`（gbt.taxonomy 薄转发，语义单一来源）；
- 审核闭环：`/review` 幂等落库（SQLite WAL）、原型记忆热重建与热加载、`/review/queue`、`/review/image/<sha1>`、`/review/stats`（含 4×4 混淆）、`/review/export?format=jsonl`（再训练输入）、`/classifier_card` 扩展覆盖缺口；
- **D-17 缺陷修复**：原型记忆加二级 margin 守卫（accept_memory 需 cos1≥τ 且 cos1−cos2≥memory_margin=0.02）。实测证据：未训练 demo 权重画像退化时 battery 图被判「可回收物」、biological 图被判「有害垃圾」——加守卫后正确落到 unknown 交人工。

### 2.4 前端

- `app/web2/index.html` 全量重写为 **Dashboard v2**：玻璃拟态为核心 + 新拟态按钮；白/橙/蓝单色体系；字号层级 12/13/15/17/22/34；12 列栅格五面板（上传 | 四类识别结果+置信环+细类 top-3+投放指引 | 六类研究面板 | 人工审核台 | 统计与混淆矩阵）；
- 多目标：预览图上叠加 SVG 检测框 + 逐项列表（类别色/名称/置信度）；unknown 态主标签严格显示「无法识别 · 待人工补充」；
- **零 CDN**（0 外链 / 0 script src / 0 link）；`?demo=1&case=accept|memory|multi|unknown` 离线四态演示；`?motion=0` 供无头截图；`docs/31` 升 v2.0。

## 3. 实测结果（可引用）

### 3.1 四分类主模型（GCNet-EB3，garbage12 test n=2330，split seed=0）

| 指标 | 值 |
| --- | --- |
| Accuracy | **0.9893** |
| macro-F1 | **0.9850** |
| weighted-F1 | 0.9893 |
| macro-Precision | 0.9780 |
| macro-Recall | 0.9923 |
| 训练耗时 | 1 806 s（含 5+20 阶段早停于 ep18） |

每类（T9）：可回收物 P 0.9975 / R 0.9884 / F1 0.9929（1 638）；有害垃圾 0.9726 / 1.000 / 0.9861（142）；厨余垃圾 0.9735 / 0.9932 / 0.9833（148）；其他垃圾 0.9683 / 0.9876 / 0.9778（402）。

### 3.2 跨域（TrashNet test，T17/F10）

- 域内 acc 0.9893 → 域外 acc **0.9420**（Δacc −0.0473）；macro-F1 0.2429（TrashNet 的 trash→residual 口径导致，acc 才是可读指标）。

### 3.3 人工审核闭环系统级模拟（T11，目标复核率 10%，oracle 标签）

- 复核触发率 **0.1039**；记忆命中率 **0.2727**；记忆建议准确率 **1.000**；弃权样本上模型本来正确的比例 0.9669；自动处理率 0.9245。
- 标定（T15，val 分位点）：τ_conf=0.5592、τ_entropy=1.1526 → 已回填 configs/app.yaml 且 calibrated=true。

### 3.4 端到端 HTTP 实测（真实权重，tools/e2e_accept.ps1）

| 图片 | 结果 |
| --- | --- |
| paper | accept / **可回收物** |
| battery | accept / **有害垃圾** |
| biological | accept / **厨余垃圾** |
| trash | accept / **其他垃圾** |

四类全对（不再是「全是 paper」）；`/review` 幂等（created=false）、原型记忆热重建、`/review/export` 5 行、`/review/stats` defer 20% / 记忆命中 100%。

### 3.5 测试

- `pytest tests -q`：**575 项 / 44 文件全绿**（新增 tests/clf4 42、tests/gbt 42、tests/detect4 40、tests/app4 101；原基线 395）。
- `python -m app.serve --check`：exit 0，contract_schema_version=2，taxonomy_source=gbt.taxonomy。
- `/predict`（六类主线）行为由回归单测锁定，未改变。

## 4. 当前运行状态（暂停点）

| 项 | 状态 |
| --- | --- |
| 训练队列 | 计划任务 `wood_clf4_queue` 每 3 分钟守护；当前 gcnet_eb3 组：**s0 完成、s1 完成（早停 ep18）、s2 训练中**；之后 app 12 类附录 ×3，再跑 4 条基线 ×3 seeds |
| 已完成 run | gcnet_eb3-s0、gcnet_eb3-s1（best.pt + log/curves/val_logits/test_logits/test_embed） |
| 服务 | 计划任务 `wood_serve` → http://127.0.0.1:5080/dashboard （configs/app.yaml，真实权重，calibrated=true） |
| 演示服务 | 同端口可换 configs/app_demo_clf4.yaml（demo 权重，仅链路演示，其精度无意义） |

### 怎么暂停 / 继续 / 观察

~~~powershell
# 暂停训练（下一个模型边界生效；不会写 done flag）
New-Item -ItemType File D:\wood\artifacts\clf4\logs\queue_stop.flag
# 继续（移除 flag，watchdog 3 分钟内自动续跑；--skip-existing 保证断点续跑）
Remove-Item D:\wood\artifacts\clf4\logs\queue_stop.flag
# 看训练日志
Get-Content (Get-Content D:\wood\artifacts\clf4\logs\queue_current.txt) -Tail 20
# 彻底停掉守护
schtasks /End /TN wood_clf4_queue ; schtasks /Change /TN wood_clf4_queue /DISABLE
# 停服务
schtasks /End /TN wood_serve ; schtasks /Change /TN wood_serve /DISABLE
~~~

## 5. 未完成（按优先级）

1. **12 细类头**：等 gcnet_eb3 组的 3 个 `-fine` run 完成后，导出 `artifacts/clf4/models/gcnet_eb3-fine.onnx`（`--n-classes 12`）并把 `configs/app.yaml` 的 `fine_run_id` 回填 → 界面才会显示「具体是什么东西」（现在 fine=null，界面如实标注）。
2. **模型对比表跑满**：4 条基线 × 3 seeds 完成后重跑 `python -m clf4.evaluate` → T8 完整对比 + F8_1 重出（现 T8 只有 gcnet_eb3 的 s0）。
3. **多目标检测**：把 GPU 让出来跑 `python -m tools.train_detect4 --device cuda --epochs 15 --batch 4 --seed 0`（约 1 h）→ `artifacts/clf4/models/detect4_taco.pt` → `/classify` 的 detections 才从 fallback 变成真实多目标（app 侧已按契约接好，只等权重）。
4. **文档收口**：docs\29 补「§8 实测结果」；docs\23 结果章绑 T8–T17 / F8–F10；docs\34 §5 证据补全。
5. **终验**：全量 `pytest tests -q` + `app.serve --check` + 真实浏览器走查（headless 截图已可用：`tools/shot_dashboard.ps1`），然后最后一次 commit+push。
6. **Figma 设计稿**：本会话未连接 Figma MCP，**未产出** Figma 源文件；设计规格与 token 已落 docs\31 v2.0，且有可直接运行的高保真实现（app/web2）。若要 Figma 源文件，需在能访问 Figma 的环境里把 /dashboard 反推。

## 6. 已知问题与风险（不要过度声明）

1. **覆盖缺口**：训练集只覆盖 可回收物（8 细类）/ 有害（电池）/ 厨余（生物质）/ 其他（杂类 + 鞋）；**灯管、过期药品、油漆桶、杀虫剂等完全无覆盖**，界面与模型卡已声明；
2. **类不均衡**：可回收物 8 细类 vs 有害/厨余各 1 细类 → 主指标用 macro-F1，不用 accuracy 单指标；
3. **TACO 检测极不均衡**：hazardous 12 框 / kitchen 8 框 → 这两类的 AP 不可信（docs\33 已写明）；
4. **人工 = oracle 假设**：T11 的「系统最终准确率」恒为 1.0，可比较的是触发率/命中率/记忆准确率；
5. **原型记忆是实例级**，泛化靠二级再训练（tools/retrain_from_reviews.py，实测 1 epoch 不遗忘：test 0.9893→0.9893）；
6. **`*_demo.onnx` 是未训练权重**（probs 近均匀、画像近常量），只能验证链路，**禁止引用其任何精度**；
7. **训练进程被宿主清理过 3 次**（两次会话中断 + 一次误杀 python）→ 已用「计划任务 + 互斥锁 + 断点续跑」加固；接手后请勿用 `Get-Process python | Stop-Process` 这种全量杀法（会误杀训练）。

## 7. 接手人第一小时建议

1. `git log --oneline -8` 看本轮提交；读 docs\34（闭环与手册）+ 本文；
2. 打开 http://127.0.0.1:5080/dashboard 看真实系统（服务不在就先 `schtasks /Run /TN wood_serve`）；
3. `Get-Content (Get-Content D:\wood\artifacts\clf4\logs\queue_current.txt) -Tail 30` 看训练到哪了；
4. 按上文 §5 的 1→3 顺序继续；每完成一项跑一次 `pytest tests -q` 再 commit+push。

---

## 8. 接手更新（Codex，2026-10-05 傍晚）

> 本节由接手方追加，记录**在 DeepSeek 暂停点之后**发生的事；上文 §1–§7 保持原样。

### 8.1 发现并修复一个会误导论文的缺陷（D-18）

原 T17 只报 `cross_acc = 0.9420`，读起来像"跨域只掉 4.7 个点"。实测拆开看：

| 事实 | 数值 |
| --- | --- |
| TrashNet test 覆盖的大类 | 只有 2 个（可回收物 359 / 其他垃圾 20） |
| **多数类基线**（全 predict 可回收物） | **0.9472** |
| s0 / s1 跨域 accuracy | 0.9420 / 0.9367 → **lift = −0.0053 / −0.0106（低于零成本基线）** |
| macro-F1 双口径 | all4 = 0.2429 / 0.2422；present = 0.4857 / 0.4843 |
| 域外弃权诊断（新增 **T18 / F11**） | 错误捕获率由域内 0.320/0.378 降到 **0.227/0.292**；域外 **mean_conf(错) > mean_conf(对)**（0.5992>0.5735、0.5768>0.5751）——两个 seed 同向的**符号翻转** |

即：**域外不是"稍微变差"，而是塌到多数类、且错得更自信**。这正是本文"分布偏移下过度自信"
最直接的四分类证据；若沿用旧口径会写成假结论。改动：`metrics_from_logits` 增出多数类基线 /
lift / `macro_f1_present` / `classes_present|absent` / `pred_counts`，新增 T18 与 F11，
`--selective` 按已标定 `tau_conf` 复算（softmax 只走 `analysis.lib.probs.to_probs`）。
docs\29 §8 已记录。**`in_acc / cross_acc` 不得直接相减当结论。**

### 8.2 收口流水线（D-19），解决 §5 的 1–3 项

新增 `tools/clf4_finalize.py`（幂等、可 dry-run）：逐 seed 标定（`--no-config` 只更 T15）
→ 按 test macro-F1 选优并回填 `configs/app.yaml` → 有 12 类附录 run 时按 val macro-F1 选优
导出 `gcnet_eb3-fine.onnx` 并回填 `fine_run_id`（**仅在字段为空时**填；若本次**真的重新导出了 ONNX**，则同步成实际导出的 run，避免「配置写 s0-fine、权重实际来自 s1-fine」的溯源错位，见 D-19 补充） → `clf4.evaluate`
→ `eval_clf4_cross --selective` → 可选 `--detect`（TACO 检测头）→ 落 `T19_finalize_report.json`。

配套新增计划任务 **`wood_clf4_finalize`**（每 5 分钟检查一次；只有 `queue_done.flag`
出现后才动作，且只成功执行一次）：

```powershell
schtasks /Query  /TN wood_clf4_finalize
schtasks /Change /TN wood_clf4_finalize /DISABLE      # 停用
New-Item artifacts\clf4\logs\finalize_skip_detect.flag   # 只收口、不训 TACO
```

也就是说：**队列跑完后无需人盯**，12 细类头、对比表、跨域表、TACO 检测会依次自动完成。

### 8.3 顺手修掉的测试卫生问题

`tests/analysis/test_ood_scope.py` 原先把重算产物写进**已入库**的 `artifacts/metrics/`，
每跑一次全量测试就把 `code_commit` / `created_at` 重打一遍（工作区脏时会写成
`<sha>+dirty`，等于污染已入库产物的溯源）。已改为写 `tmp_path`，断言语义不变；
验证：连跑两次全量测试后 `git status artifacts/metrics` 为空。

### 8.4 当前状态（截至 2026-10-05 下午；第二轮更新见 §8.5）

- 测试：**595 passed / 46 文件**（新增 `tests/clf4/test_cross_metrics.py` 10 例、
  `tests/clf4/test_finalize.py` 10 例）；
- 训练队列仍在跑（`gcnet_eb3-s2`），基线与其后的 12 类附录未开始；
- `T8` 已含 2 seeds（acc 0.9867 ± 0.0036、macro-F1 0.9797 ± 0.0075）；
- **仍未完成**：基线对比表、12 细类 ONNX（等 `-fine` run）、TACO 检测权重（等队列结束由
  `wood_clf4_finalize` 自动触发）、Figma 源文件（需能访问 Figma 的环境）。

### 8.5 二轮接手：残留工作清零（Codex，2026-10-05 晚）

> §8.4 是当时的快照，不改写；本节记录在这个基线之上又做了什么。

**提交 `5f60607`**（已 push，工作区干净），改动四处：

| 编号 | 改动 | 为什么 |
| --- | --- | --- |
| **D-20** | `app/fine4.py` 兜底候选必须带 `-fine` 后缀 | `fine_run_id` 为空时会回退到四类 `run_id`，拿 4 类 head 去 load 12 类权重，报 `size mismatch head.3.weight [4,1536] vs [12,1536]` |
| D-19 补 | `tools/clf4_finalize.py` 新增 `current_fine_run_id()`；真重导出时同步 `fine_run_id` | 否则会出现「配置写 s0-fine、ONNX 实际来自 s1-fine」的溯源错位 |
| 卫生 | `tools/wire_clf4_config.py` 的 banner 写入改为幂等 | 收口流水线会反复调用，原来会把 banner 叠成多份 |
| 产物 | T8 补齐 3 seeds；新增 **T19** 收口报告；F8_1..F8_4 / F10(s2) / F11 刷新 | 与实测一致 |

**第一项待办已完成（docs\35 §5 第 1 条）**：`gcnet_eb3-s0-fine` 训练完成（early stop @ep16），
导出 `artifacts/clf4/models/gcnet_eb3-fine.onnx`（Δlogits 6.9e-05），`configs/app.yaml` 回填
`run_id: gcnet_eb3-s0` / `fine_run_id: "gcnet_eb3-s0-fine"` / `calibrated: true` / `tau_conf: 0.559178`，
服务已重启。**界面上「具体是什么东西」的细类不再是 `null`。**

**端到端实测（本轮重做：真实权重 + `http://127.0.0.1:5080/classify`）**：

| 图片 | 四类结果 | conf4 | 细类 |
| --- | --- | --- | --- |
| `battery1.jpg` | 有害垃圾 | 0.962 | 废电池 0.773 |
| `paper1.jpg` | 可回收物 | 0.569 | 纸张 |
| `biological1.jpg` | 厨余垃圾 | 0.962 | 生物质 |
| `trash1.jpg` | 其他垃圾 | 0.858 | 其他杂物 |
| `shoes1.jpg` | 其他垃圾 | 0.857 | 旧鞋 |
| `metal1.jpg` | 可回收物 | 0.585 | 金属 |

六张图片**四类全对**；`/classifier_card` 回报 `model_loaded=true`、`fine_head.loaded=true`、
`code_commit=5f60607`（与 HEAD 一致）。检测头仍为 `backend=full_image_fallback`
（`detect4_taco.pt` 尚未生成，等队列结束自动训练）。

**测试：603 passed / 47 文件**（新增 `tests/app4/test_fine4_fallback.py` 5 例、
`tests/clf4/test_finalize.py` +3 例）；连跑两次全量后 `git status artifacts/metrics` 仍为空。

**仍未完成**（均由后台队列绑定，无需人盯）：基线 4 模型 × 3 seeds；剩余 `-fine` run；
`queue_done.flag` 出现后 `wood_clf4_finalize` 自动跑标定/导出/T8–T19 + TACO 检测。
此外，Figma 源文件仍无环境可做（本仓无 Figma MCP），只有规格 docs\31 + 可运行高保真实现。
