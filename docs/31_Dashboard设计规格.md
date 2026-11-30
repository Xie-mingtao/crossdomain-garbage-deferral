# docs\31 Dashboard 设计规格（v3 · 浅色极简瑞士风）

> **口径声明（2026-11-30 起生效）**：本文件的应用场景统一为**垃圾处理厂分拣流水线**，
> 识别不确定的样本进入**临时分类区**、由人工标注后沉淀（不自动训练）。
> 文件中较早段落若出现“社区居民 / 自动学习闭环”等表述，属历史记录，以本条为准。


> 状态：**v3.0**（2026-10-29，主题「Light Swiss Minimal · 浅色极简瑞士」）。
> 实现：`app\web2\index.html`（**单文件自包含**，约 2100 行；单 `<style>` + 单内联 `<script>`）。
> 验收：`tests\app4\test_web2_dashboard.py`（静态验收，含 4 项四类语义色参数化子用例）+
> `tests\app4\test_web_api_base.py`（零 CDN / 基址注入 / 路由字面量）。
> 变更：v1 初版 → v2 深色「Obsidian Lab」→ **v3 浅色极简瑞士 + 面板③ 改为「模型与性能」**（六类研究面板退役）。

---

## 1. 硬约束：零 CDN（不可协商）

页面**不得出现任何外部资源引用**，答辩与离线演示必须断网可跑（`docs\25 §1.4`）。

| 禁止项 | 本页做法 | 自动校验 |
| --- | --- | --- |
| 外链 `<script src>` / `<link>` | 单个内联脚本 + 单个内联样式表 | `test_single_self_contained_style_and_script` |
| 任何 `http://` / `https://`（含注释） | 全文 0 处 | `test_no_external_resource_references` |
| 外部字体 / `@font-face` / `@import` | 单一系统字体栈，不下载 webfont | 同上 |
| 图表库（Chart.js / ECharts / Tailwind） | 全部图表为**内联 SVG**（置信度环、混淆矩阵）或纯 CSS | 同上 |
| 图片外链 | 上传预览用 `URL.createObjectURL`；演示图是**内联 SVG 绘制的静物** | 同上 |

`xmlns` 亦被禁用：内联 SVG 在 HTML 解析下不需要命名空间声明，写上反而会引入 w3.org 的 URL。

---

## 2. 设计语言：浅色极简瑞士（Swiss / International Typographic Style）

依据 GitHub 星标最高的 UI skill `ui-ux-pro-max` 的 **Minimalism & Swiss Style** 指南：

- **风格为内容服务**：12 列严格栅格、充足留白、发丝分隔线；卡片不叠特效。
- **一个强调色**：深翡翠 `--brand`，只用于品牌、主按钮、聚焦环、选中态与矩阵对角线。
- **四类语义色冻结**：可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾，颜色永远与文字/数字同时出现。
- **无渐变按钮、无重阴影**：唯一阴影 `0 1px 2px rgba(16,22,20,.04)`；按钮/卡片平直（flat）。
- **玻璃只出现在两处**：顶栏与结果卡（轻玻璃），其余面板是白底发丝卡片。
- **图标全部内联 SVG**，`stroke-width:1.5`、尺寸 20px，**禁止 emoji**。

### 2.1 Token（唯一真源：`:root`）

| 类别 | Token |
| --- | --- |
| 底色 / 表面 | `--bg:#F6F7F5`、`--surface:#FFFFFF` |
| 墨色 | `--ink:#101614`、`--ink-2:#3F4A45`、`--muted:#6B7671` |
| 发丝线 | `--line:#E4E8E5`、`--line-strong:#CFD6D1` |
| 品牌（单强调） | `--brand:#0E7C66`、`--brand-ink:#0B6152`、`--brand-soft:#D9F2EA` |
| 信息蓝 | `--info:#2563EB` |
| 四类语义（冻结） | `--c-recyclable:#2563EB`、`--c-hazardous:#DC2626`、`--c-kitchen:#16A34A`、`--c-residual:#6E7A93` |
| 语义正文变体 | `--c-*-ink`：`#1D4ED8 / #B91C1C / #15803D / #4B5565`（浅底小字的 4.5:1 版本，原色仍用于色块/描边） |
| 轻玻璃 | `--glass:rgba(255,255,255,.62)` + `backdrop-filter:blur(18px) saturate(140%)`（含 `-webkit-` 前缀）+ `1px solid rgba(255,255,255,.85)` |
| 背景光斑 | 两枚极淡 radial-gradient：`#EAF3EE`（左上）、`#EEF2FA`（右上），不叠加纹理 |
| 字号 | `--fs-12 / 13 / 15 / 17 / 22 / 34` px |
| 字重 | `--fw-4 / 5 / 6 / 7`（400 / 500 / 600 / 700） |
| 数字 | `font-variant-numeric:tabular-nums`（`.mono`，所有指标 / 阈值 / 耗时 / 计数） |
| 圆角 | 卡片 `--r-card:20px`、chip `--r-chip:999px`、按钮/内层块 `--r-btn:14px` |
| 间距 | `--s4 / 8 / 12 / 16 / 24 / 32` px |
| 阴影 | `--shadow:0 1px 2px rgba(16,22,20,.04)`（唯一一档，禁止重阴影） |
| 字体栈 | `-apple-system,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif`（单一栈，不混排、不下载） |
| 聚焦环 | `:focus-visible{outline:2px solid var(--brand);outline-offset:2px}` |
| 动效 | 只动 `transform` / `opacity`，曲线 `cubic-bezier(.16,1,.3,1)`；`prefers-reduced-motion` 与 `?motion=0` 全局降级 |

---

## 3. 布局

```
顶栏   品牌标记 + 标题 + 副标题 ｜ 服务状态 pill + 离线演示开关 ｜ 模型 chips（run_id / backbone / P95 / 校准状态）
第一行  ① 上传(4 列)        ② 识别结果与投放指引(4 列，玻璃)    ③ 模型与性能(4 列)
第二行  ④ 人工审核台(7 列)                                       ⑤ 统计与混淆矩阵(5 列)
```

| 断点 | 栅格 | 说明 |
| --- | --- | --- |
| ≥ 1120px | `repeat(12,minmax(0,1fr))`，最大宽 1320px | 4 / 4 / 4 + 7 / 5 |
| 760 – 1119px | `repeat(6,minmax(0,1fr))` | `.span4 → span 3`（两栏）；`#cardModel / .span5 / .span7 → span 6`（整行，避免半行空白） |
| < 760px | `grid-template-columns:1fr` | 单列；顶栏纵向；cats 2 列；form 单列；矩阵不放大 |

`minmax(0,1fr)` 而非 `1fr`：否则栅格轨道的最小内容宽度会撑破容器（本项目窄屏实测过该溢出）。
实测 1440 / 1000 / 620 三档均**无横向滚动**（截图见 §9）。

---

## 4. 面板规格

### ① 上传卡（`#cardUpload`，白底）
点击 / 键盘 / 拖拽三种选择方式；`URL.createObjectURL` 预览；`开始识别`（`POST /classify`）与 `清除`。
识别中给 `.stage.is-loading` 柔光遮罩（非转圈 spinner）。演示模式下 `开始识别` 置灰并说明原因。

### ② 识别结果与投放指引（`#cardResult`，**玻璃卡**）
- **四分类大徽章**：34px / 700、语义色实心填充 + 白色文字（未知态为浅灰虚线框），英文副标 12px；
- **置信度环**：内联 SVG（`viewBox 0 0 120 120`，`stroke-dasharray:301.6`），发丝灰轨道 + 语义色进度弧，环心 22px tabular 数字；
- **细类**：物品名 17px + 细类置信度（12px 右对齐）+ top-3 chips（首项 `.is-top` 品牌浅底）；
- **投放指引**：`guidance.title_zh` + `steps_zh[]` 编号列表（品牌浅底圆标）+ `bin_color` 色块；
- **多目标**：`detections.length > 1` 时在预览图上叠加**归一化坐标 SVG 框**（`viewBox="0 0 1000 1000"` + `preserveAspectRatio="none"` + `vector-effect:non-scaling-stroke`），框标签为白底 + 语义色左边条；下方逐项列表（色点 / 中文名 / 大类·英文 / 分数，tabular），并显示 `n_items`；开关可隐藏检测框；
- **未知态（关键）**：主标签**必须**是「无法识别 · 待人工补充」（自动 `is-long` 降到 17px）；模型猜测降级为红边次要 chip「模型猜测（已降级，仅供参考）」，绝不作为主标签；`fine` 显示「待人工补充细类」；`decision_reason_zh` 以文案给出依据；
- **证据通道**（D-21/D-39/D-45）：四分类头 / 12 细类头 / 嵌入 kNN / CLIP 开放词表 / CLIP 检索，`channels.length >= 2` 才显示；kNN 必带相似度与一致性；D-28 新颖度门未过时显示「最近邻相似度 x &lt; 门限 y，已转人工」。

### ③ 模型与性能（`#cardModel`，替换原六类研究面板）
六项读数（2×3 栅格，前两项通栏以免长标识换行）+ 本次耗时 + 级联路由行：

| 项 | 数据来源 | 缺失时 |
| --- | --- | --- |
| run_id | `/classify.model.run_id` → `/classifier_card.run_id` | — |
| 骨干 backbone | `/classify.model.backbone` → `/classifier_card.backbone` | — |
| 模型体积 | `/classifier_card.performance.model_size_mb`（可选；附 `params_m` 参数量） | — |
| P95 延迟 | ① 模型卡 `performance.latency_p95_ms` → ② `/review/stats.latency_p95_ms` → ③ **本会话 ≥5 次 `/classify.timing_ms.total` 的 P95** | —；副标注明来源与本会话样本数 |
| 标定状态 | `calibrated`（classify 优先，其次模型卡）+ 温度 T 副标 | — |
| 级联阈值 τ / 升级率 | τ_conf / τ_ent 取 `decision_policy`；升级率取 `/review/stats.cascade_escalation_rate`，否则本会话 `cascade.escalated/n` | — |
| 本次耗时 | `/classify.timing_ms`（预处理 / 前向 / 端到端） | — / — / — |
| 级联路由 | `/classify.cascade`（enabled / escalated / reason / final_model / teacher_label_zh / stage1-2 ms） | 「识别后显示…」 |

面板底部固定一行数据源说明；模型卡不可用时明写「/classifier_card 未返回（已尝试 /model_card）」。

### ④ 人工审核台（`#cardReview`）
**自动激活**：`decision === "unknown"` 时整卡进入 `.is-armed`（品牌色描边），提示条转品牌浅底并写明原因；点击 `纠正 / 补充` 也会激活并平滑滚动到位。
四类大按钮（语义色圆点 + 中文 + 英文，`role=radio` + `aria-checked`，选中为品牌浅底 + 品牌描边）+ 细类下拉（来自 `/classifier_card.fine_space`）+ 审核人 + 备注 + `提交人工确认`（`POST /review`）；下方为待审队列（缩略图 / 模型标签 / 快捷四类按钮）。

### ⑤ 统计与混淆矩阵（`#cardStats`）
弃权率 `defer_rate` / 记忆命中率 `memory_hit_rate` / 追回准确率 `recovered_accuracy`（信息蓝）+ 人工确认样本数 `n_confirmed` + **内联 SVG 混淆矩阵**（行 = 模型预测、列 = 人工确认；品牌浅绿热力、对角线品牌描边、每格数字）+ 四类图例。**颜色不单独表意**：每格都有数字，零值格用中性灰。

---

## 5. 状态矩阵

| 状态 | 触发 | 主标签 | 审核台 | 模型面板级联行 |
| --- | --- | --- | --- | --- |
| 接受 `accept` | conf ≥ τ_conf 且 ent ≤ τ_ent | 四分类中文名（语义色实心） | 待命 | 未升级（confident） |
| 记忆命中 `accept_memory` | 原型记忆命中且二级守卫通过 | 四分类中文名 | 待命 | 未升级（memory_hit） |
| 弃权 `unknown` | 阈值不过 / 新颖度门不过 / 级联冲突 | **无法识别 · 待人工补充** | **已自动激活** | 已升级教师 / 教师置信不足维持转人工 |
| 多目标 | `n_items > 1` | 主目标徽章 + 逐项列表 + SVG 框 | 同左 | 正常 |

---

## 6. 接口契约与优雅降级

| 端点 | 用途 | 缺字段时的行为 |
| --- | --- | --- |
| `POST /classify` | 四分类 + 细类 + 多目标 + 决策 + 记忆 + 指引 + 模型/耗时/级联 | `adaptClassify()` 逐字段兜底；`coarse4` 缺失整体判为不可渲染并内联报错 |
| `POST /review` | `{sha1, coarse4, fine?, reviewer, note?, detections?, decision}` | 提交后自动刷新统计与队列（有文件时重放 `/classify` 验证记忆生效） |
| `GET /review/queue?status=pending&limit=50` | 待审队列 | 不可用显示「待审队列不可用（HTTP xxx）」而非空白 |
| `GET /review/stats` | 闭环统计 + 升级率/P95（可选） | 无矩阵时画空网格并标注「已确认 n = 0」；统计不可用明确标出 |
| `GET /classifier_card` | 模型卡（run_id / backbone / τ / fine_space / 可选 performance） | 回退 `/model_card`；再失败 chips 显示「–」，面板③ 只显示本次识别字段 |
| `GET /healthz` | 服务在线探测 | 失败 → 自动降级为离线演示 |

**v3 已移除 `/predict` 调用**：六类研究面板退役后，仪表盘不再为面板③ 补一次六类前向（减少一次无谓推理）；
`tests/app4/test_web_api_base.py` 的路由字面量清单同步去掉 `/predict`（其余接口断言未动）。

**类别 key 规范（Lead 裁决）**：第 4 类 canonical key 为 `residual`（GB/T 19095-2019 官方英文 Residual Waste，与冻结的 `clf4\mapping.py` 一致）。
`other` 仅作为**输入别名**接受；渲染前用 `COARSE_ALIAS` + `normalizeProbs()` 做 `residual | other` 归一化，概率字典键序按 `{recyclable, hazardous, kitchen, residual}`；`unknown` 只表示决策态，不参与概率字典。

**v1 兼容**：`adaptClassify()` 在缺少 `coarse4` 时回退读取 v1 的 `prediction / decision / memory / timing`，新旧后端都能渲染。

---

## 7. 离线演示模式（`?demo=1`）

| 触发 | 行为 |
| --- | --- |
| `?demo=1` | **不发起任何网络请求**（`init()` 提前返回），全部面板由内置样例渲染 |
| `?demo=1&case=accept\|memory\|multi\|unknown` | 直接进入指定样例 |
| 后端不可达（`/healthz` 失败） | 自动降级为演示数据，状态 pill 转蓝标「离线演示（未连后端）」，横幅说明非真实数据 |
| 手动开关 | 顶栏「离线演示」开关；关闭即回到真实后端 |

四个样例覆盖全部状态：`accept`（高置信单目标 + 证据通道）、`memory`（`accept_memory` + cos 0.973）、
`multi`（`n_items=3` + 三个归一化框）、`unknown`（弃权 + 审核台自动激活 + 级联冲突）。
演示数据自带 `performance`（45.2 MB / 12.4 M 参数 / P95 338 ms）与 `cascade_escalation_rate: 0.058`，
使面板③ 在无后端的情况下也能完整评审。

---

## 8. 可访问性与稳健性

- 图表均带 `aria-label`；`role=status` 用于状态 / 提示；四类按钮为 `role=radio` + `aria-checked`；
- 所有用户可见文本经 `esc()` 转义；无 `eval` / `new Function` / `document.write`；
- 颜色永不单独承载语义：弃权态同时有文字「弃权 unknown / 无法识别 · 待人工补充」，矩阵每格有数字，检测框每项有色点 + 名称 + 分数；
- 队列图片 `loading="lazy"`；空队列、空统计、接口不可用均有明确文案；
- 键盘可达：上传区 `tabindex` + Enter/Space，`:focus-visible` 统一 2px 品牌描边；开关自带聚焦环；
- **低动效 / 静态快照**：`prefers-reduced-motion` 自动降级；`?motion=0` 显式关闭全部动画与过渡（`html.no-motion *{animation:none!important}`），用于 headless 截图、投屏与录屏；
- 网络层带 `AbortController` 超时（健康检查 3.5s、识别 25s、审核 15s），失败有内联错误提示；
- 正文对比度：`--ink` / `--ink-2` / `--muted` 于白底均 ≥ 4.5:1；34px 语义徽章满足大字号 3:1。

---

## 9. 验收与自检

```powershell
# 静态验收（零 CDN / token / id / 面板③ / 演示模式 / 契约字段 / JS 语法）
& D:\wood\_venv\gpu313\Scripts\python.exe -m pytest tests/app4 -q -p no:cacheprovider --basetemp=D:\wood\.tmp\pt_ui2

# 离线视觉审阅（?demo=1 不发起网络请求；motion=0 保证静态截图）
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url 'file:///D:/wood/app/web2/index.html?demo=1&motion=0&case=multi' -Out D:\wood\.tmp\shots\ui_v3_multi.png -W 1440 -H 2000
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url 'file:///D:/wood/app/web2/index.html?demo=1&motion=0&case=unknown' -Out D:\wood\.tmp\shots\ui_v3_unknown.png -W 1440 -H 2000
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url 'file:///D:/wood/app/web2/index.html?demo=1&motion=0&case=accept' -Out D:\wood\.tmp\shots\ui_v3_accept_1000.png -W 1000 -H 3100
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url 'file:///D:/wood/app/web2/index.html?demo=1&motion=0&case=accept' -Out D:\wood\.tmp\shots\ui_v3_accept_620.png -W 620 -H 4600

# 真实后端（GET /dashboard 行为不变，docs\04 §7.2 冻结契约）
& D:\wood\_venv\gpu313\Scripts\python.exe -m app.serve --config configs\app_demo_clf4.yaml --port 5071
```

视觉基线（`.tmp\shots\ui_v3_*.png`，已逐张肉眼复核）：

| 截图 | 视口 | 覆盖 |
| --- | --- | --- |
| `ui_v3_multi.png` | 1440×2000 | 三列首行 + 多目标框/列表 + 面板③ 全字段 |
| `ui_v3_unknown.png` | 1440×2000 | 弃权主标签 + 审核台自动激活 + 级联冲突 |
| `ui_v3_memory.png` | 1440×2000 | `accept_memory` + 记忆 chip |
| `ui_v3_accept_1000.png` | 1000×3100 | 760–1119 断点：2 栏 + 面板③ 整行 |
| `ui_v3_accept_620.png` / `ui_v3_unknown_620.png` | 620×4600 | 单列断点：无重叠、无横向滚动、矩阵不放大 |

---

## 10. 变更历史

| 版本 | 时间 | 主题 | 面板③ |
| --- | --- | --- | --- |
| v1 | M12 初版 | 白底玻璃拟态 + 四张引导卡 | 六类研究（单条） |
| v2 | 2026-10-05 | 白/橙/蓝 + 玻璃 + 受限新拟态 | 六类研究（校准双条 → 三态条） |
| v2.1–v2.3 | 2026-10-05 | 视觉精修 / 口径澄清 / 三态并列 | 六类研究 |
| v3.0 实验（已回退） | 2026-10-05 | 深色「Obsidian Lab」科技主题（仅存档，不再使用） | 六类研究（三态并列） |
| **v3（当前）** | **2026-10-29** | **浅色极简瑞士 + 轻玻璃 + 单强调深翡翠** | **模型与性能（六类研究面板退役）** |

> 版本编号说明：本轮交付按任务代号为 **Dashboard v3 / ui_v3**；旧文档里同名的「v3.0 Obsidian Lab」
> 是一次已被回退的深色实验，保留在历史表里仅作追溯。当前文件描述的是浅色极简瑞士风。

本轮同步更新 `tests\app4\test_web2_dashboard.py` 的 token / 面板③ / KEY_IDS 断言（这是规格变更，不是「改测试凑过」：
旧测试把深色 Obsidian Lab 主题写成了硬约束）。**未放松**：零 CDN、单样式表 / 单脚本、四类语义色冻结、字号层级、
`tabular-nums`、圆角 20/999/14、间距 4/8/12/16/24/32、12 列栅格 + 1120/760 断点、未知态主标签、演示四样例、
结构闭合、内联 JS 过 `node --check`。

---

## 11. 仍未做 / 已知取舍

- **未用 Figma**：本会话无 Figma MCP 通道，设计稿以「可运行的高保真实现 + 本规格」承担；
  `?demo=1&motion=0` 的四组样例即为可截图复现的视觉基线。
- **未引入外部字体**：零 CDN 是硬约束（§1），「瑞士感」由栅格、留白、字重层级与等宽数字承担。
- **模型体积 / P95**：后端 `/classifier_card` 当前不上报 `performance`，真实链路下这两项显示「—」；
  面板③ 已实现三级来源解析（模型卡 → `/review/stats` → 本会话 `/classify.timing_ms` P95），
  后端补字段后无需改前端即可显示。
- **未做深/浅双主题切换**：全站统一浅色（用户要求整套界面风格统一，不混搭）。

## v3.1 术语与场景更新（2026-11-30）

- 顶部模型卡：“级联阈值 τ / 升级率”改为“级联阈值 τ / 复核率”；
- 面板③“模型与性能”增加吞吐字段（张/秒）；
- 审核台增加“临时分类区”语义说明：不确定样本进入临时区，人工确认后入库；
- 页面文案不再出现“社区居民”，统一为“垃圾处理厂分拣流水线”。
