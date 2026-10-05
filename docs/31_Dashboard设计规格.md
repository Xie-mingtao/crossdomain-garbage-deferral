# docs\31 Dashboard 设计规格（v2 · M12 前端重做）

> 状态：**v2.0**（2026-10-05）。实现：`app\web2\index.html`（**单文件自包含**，约 1800 行）。
> 验收测试：`tests\app4\test_web2_dashboard.py`（25 项静态验收）。
> 变更：v1 为 M12 初版；v2 按用户指定设计语言整体重做，并升级到 API 契约 v2（细类 / 多目标 / 研究面板 / 审核回流 / 离线演示）。

---

## 1. 硬约束：零 CDN（不可协商）

页面**不得出现任何外部资源引用**，答辩与离线演示必须断网可跑（`docs\25 §1.4`）。

| 禁止项 | 本页做法 | 自动校验 |
| --- | --- | --- |
| 外链 `<script src>` / `<link>` | 单个内联 `<script>` + 单个内联 `<style>` | `test_single_self_contained_style_and_script` |
| 任何 `http://` / `https://`（含注释） | 全文 0 处 | `test_no_external_resource_references` |
| 外部字体 / `@font-face` / `@import` | 单一系统字体栈，不下载 webfont | 同上 |
| 图表库（Chart.js / ECharts / Tailwind） | 全部图表为**内联 SVG**（置信度环、双条、混淆矩阵）或纯 CSS | `test_inline_svg_charts` 等价断言 |
| 图片外链 | 上传预览用 `URL.createObjectURL`；演示图是**内联 SVG 绘制的静物** | 同上 |

`xmlns` 亦被禁用：内联 SVG 在 HTML 解析下不需要命名空间声明，写上反而会引入 `http://www.w3.org/2000/svg`。

---

## 2. 设计气质与 token（唯一真源：`:root`）

**approachable sophistication（亲和精致感）**：白底 + 橙色主强调 + 玻璃质感为核心纹理。
核心原则：**风格为内容服务**——每个面板必须一眼可读，不堆砌特效。

| 类别 | 取值 |
| --- | --- |
| 底色 | `#F7F8FA` + 两枚低饱和光斑（橙 `#FFE7D1` / 蓝 `#E8F0FF`）——玻璃需要可模糊的底 |
| **玻璃拟态（核心）** | `rgba(255,255,255,.62)` + `backdrop-filter:blur(18px) saturate(140%)` + `1px solid rgba(255,255,255,.85)` + `inset 0 1px 0 rgba(255,255,255,.9)` 折射亮边 + 柔阴影 |
| **新拟态（受限）** | `--neu` 仅用于三类：**按钮**（`.btn` / `.cat` / `.case-btn`）、**开关**（`.toggle-track`）、**进度环底座**（`.ring-base` + `.ring-base-hl`）。玻璃卡与卡片一律不用 |
| 橙阶（单色主色） | `#FFEDD5 / #FDBA74 / #F97316 / #EA580C / #C2410C` |
| 信息蓝 | `#2563EB`，只用于可追溯 / 次要信息（记忆命中、追回准确率、矩阵对角线、GB/T 标签） |
| 四类语义色（冻结） | 可回收物 `#2563EB`、有害垃圾 `#DC2626`、厨余垃圾 `#16A34A`、其他垃圾 `#6E7A93` |
| 语义色文字变体 | 浅底上的**正文**用 `--c-*-ink`（`#1D4ED8 / #B91C1C / #15803D / #4B5565`）以满足 ≥4.5:1；原色只用于**填充块**（大号加粗字，≥3:1）与色点 |
| 字号层级 | `--fs-12 / 13 / 15 / 17 / 22 / 34` px（正文 15、卡标题 17、指标 22、结论徽章 34） |
| 权重 | `400 / 500 / 600 / 700` |
| 数字 | `font-variant-numeric:tabular-nums`（`.mono`，所有指标 / 阈值 / 耗时 / 计数） |
| 圆角 | 卡片 `20px`、chip `999px`、按钮 `14px`、内层块 `16px` |
| 间距 | `4 / 8 / 12 / 16 / 24 / 32` px |
| 动效 | 仅 `transform` / `opacity`；曲线 `cubic-bezier(0.16,1,0.3,1)`（入场）与 `cubic-bezier(0.32,0.72,0,1)`（弹簧）；**无 linear / ease-in-out**；`prefers-reduced-motion` 全局降级 |
| 字体栈 | `"Segoe UI","Microsoft YaHei","PingFang SC","Hiragino Sans GB","Noto Sans SC",system-ui,...`（**单一栈，不混排**） |
| 正文对比度 | ≥ 4.5:1（`--ink` / `--ink-2` / `--ink-3` 均满足；`--ink-4` 只用于装饰性提示） |

---

## 3. 布局

```
顶栏   标题 + 服务状态 pill + 「离线演示模式」开关 + 模型卡 chips（run_id / backbone / T / tau_conf / calibrated）
第一行  ① 上传(4 列)            ② 识别结果与投放指引(4 列)      ③ 研究面板 · 六类弃权(4 列)
第二行  ④ 人工审核台(7 列)                                       ⑤ 统计与混淆矩阵(5 列)
```

| 断点 | 栅格 | 说明 |
| --- | --- | --- |
| ≥ 1120px | `repeat(12, minmax(0,1fr))` | 4 / 4 / 4 + 7 / 5 |
| 760 – 1119px | `repeat(6, minmax(0,1fr))` | `.span4 → span 3`（两栏）；`.span5/.span7 → span 6`（整行），避免单栏全宽把预览图拉得过高 |
| < 760px | `minmax(0,1fr)` | 单列堆叠；顶栏改为纵向；`cats` 2 列；`stat-row` 2 列；队列项换行 |

`minmax(0,1fr)` 而非 `1fr`：否则栅格轨道的最小内容宽度会撑破容器（本项目在窄屏实测过该溢出）。

---

## 4. 面板规格

### ① 上传卡（`#cardUpload`）
点击 / 键盘 / 拖拽三种选择方式；`URL.createObjectURL` 预览；`开始识别`（`POST /classify`）与 `清除`。
识别中给 `.stage.is-loading` 斜向 shimmer（非转圈 spinner）。演示模式下 `开始识别` 置灰并说明原因。

### ② 识别结果与投放指引（`#cardResult`）
- **四分类大徽章**：34px 加粗、语义色填充（`#2563EB/#DC2626/#16A34A/#6E7A93`）+ 英文副标；
- **置信度环**：内联 SVG，新拟态凹槽底座 + 语义色进度弧（`stroke-dasharray`，0.8s 过渡），环心 22px tabular 数字；
- **细类**：具体物品名（如 `棕色玻璃瓶`）+ top-3 chips（首项 `is-top` 橙色高亮）；
- **投放指引**：`guidance.title_zh` + `steps_zh[]` 有序列表 + `bin_color` 色块；
- **多目标**：`detections.length > 1` 时在预览图上叠加**归一化坐标 SVG 框**（`viewBox="0 0 1000 1000"` + `preserveAspectRatio="none"` + `vector-effect:non-scaling-stroke`），框标签按 `coarse4` 语义色；下方逐项列表（色点 / 中文名 / 英文名 / 类别 / 分数），并显示 `n_items`；开关可隐藏检测框；
- **未知态（关键）**：主标签**必须**是 `无法识别 · 待人工补充`；模型猜测降级为橙色次要 chip「模型猜测（已降级，仅供参考）」；`fine` 显示「待人工补充细类」而不是臆测；`decision_reason_zh` 以文案给出依据。

### ③ 研究面板 · 六类弃权（`#cardResearch`）
三态徽章（`accept` 橙 / `accept_memory` 信息蓝 / `unknown` 橙）+ `raw_top1` chip；六类**校准前 / 校准后双条**（raw 橙条、cal 蓝条）；缺 `raw_probs` 时 raw 条画斜纹并标「raw 未提供」（不伪造数值）；预测熵、温度 `T`、`τ_conf`、`τ_ent` 四宫格；预处理 / 前向 / 端到端耗时（ms，tabular）。

### ④ 人工审核台（`#cardReview`）
**自动激活**：`decision === unknown` 时整卡进入 `.is-armed`（橙色描边 + 柔光），提示条转为橙色并写明原因；点击 `纠正 / 补充` 也会激活并平滑滚动到位。
四类大按钮（语义色实心选中态、`role=radio` + `aria-checked`）+ 细类下拉（来自 `/classifier_card` 的 `fine_space`）+ 审核人 + 备注 + `提交人工确认`（`POST /review`）；下方为**待审队列**卡片（缩略图 / 模型标签 / 快捷四类按钮）。

### ⑤ 统计与混淆矩阵（`#cardStats`）
弃权率 `defer_rate` / 记忆命中率 `memory_hit_rate` / 追回准确率 `recovered_accuracy`（信息蓝）+ 人工确认样本数 `n_confirmed` + **内联 SVG 混淆矩阵**（行 = 模型预测、列 = 人工确认，单色橙深浅 + 信息蓝对角线描边 + 每格数字）+ 四类图例。**深色不单独表意**：每格都有数字。

---

## 5. API 契约 v2 与优雅降级

| 端点 | 用途 | 缺字段时的行为 |
| --- | --- | --- |
| `POST /classify`（multipart `image`） | 四分类 + 细类 + 多目标 + 决策 + 记忆 + 指引 + 研究指标 + 耗时 | `adaptClassify()` 逐字段兜底；`coarse4` 缺失则整体判为不可渲染并给出内联错误，不静默 |
| `POST /review` | `{sha1, coarse4, fine?, reviewer, note?, detections?, decision}` | 提交后自动重放 `/classify` 验证记忆立即生效 |
| `GET /review/queue?status=pending&limit=50` | 待审队列 | 不可用时队列区显示「不可用（HTTP xxx）」而非空白 |
| `GET /review/stats` | 闭环统计 | 无 `confusion*` 时矩阵画空网格并标注「已确认 n = 0」 |
| `GET /classifier_card` | 模型卡 chips / 细类空间 | 失败回退 `/model_card`；再失败则 chips 显示 `–` |
| `GET /predict` | 六类主线 | **仅在 `research6` 缺失时**补一次，用于填研究面板；失败不影响其余面板 |

**类别 key 规范（Lead 裁决）**：第 4 类 canonical key 为 `residual`（GB/T 19095-2019 官方英文 Residual Waste，与冻结的 `clf4\mapping.py` 一致）。
`other` 仅作为**输入别名**接受；渲染前用 `COARSE_ALIAS` + `normalizeProbs()` 做 `residual | other` 归一化，概率字典键序按 `{recyclable, hazardous, kitchen, residual}`。`unknown` 只表示决策态，不参与概率字典。

**v1 兼容**：`adaptClassify()` 在缺少 `coarse4` 时回退读取 v1 的 `prediction / decision / memory / timing`，因此新旧后端都能渲染（测试 `test_api_v2_contract_surface` + 运行时探针验证）。

---

## 6. 离线演示模式（`?demo=1`）

| 触发 | 行为 |
| --- | --- |
| `?demo=1` | **不发起任何网络请求**（`init()` 提前返回），全部面板由内置样例渲染 |
| `?demo=1&case=accept\|memory\|multi\|unknown` | 直接进入指定样例 |
| 后端不可达（`/healthz` 失败） | 自动降级为演示数据，状态 pill 转蓝标「离线演示（未连后端）」，横幅说明非真实数据 |
| 手动开关 | 顶栏「离线演示模式」开关；关闭即回到真实后端 |

四个样例覆盖全部状态：`accept`（高置信单目标）、`memory`（`accept_memory` + cos 0.973）、`multi`（`n_items=3` + 三个归一化框）、`unknown`（弃权，主标签 `无法识别 · 待人工补充` + 审核台自动激活）。
演示横幅内置样例切换按钮，可**在没有后端的情况下评审全部五面板与全部状态**。

---

## 7. 可访问性与稳健性

- 图表均带 `aria-label`；`role=status` 用于状态 / 提示；四类按钮为 `role=radio` + `aria-checked`；
- 所有用户可见文本经 `esc()` 转义；无 `eval` / `new Function` / `document.write`；
- 颜色永不单独承载语义：弃权态同时有文字「弃权 unknown / 无法识别 · 待人工补充」，矩阵每格有数字，检测框每项有色点 + 名称 + 分数；
- 队列图片 `loading="lazy"`；空队列、空统计、接口不可用均有明确文案；
- 键盘可达：上传区 `tabindex` + Enter/Space，`:focus-visible` 统一橙色描边；
- **低动效 / 静态快照**：`prefers-reduced-motion` 自动降级；`?motion=0` 显式关闭全部动画与过渡（`html.no-motion *{animation:none!important}`），用于 headless 截图、投屏与录屏；
- 网络层带 `AbortController` 超时（健康检查 3.5s、识别 25s、审核 15s），失败有内联错误提示。

---

## 8. 验收与自检

```powershell
# 静态验收（零 CDN / token / id / 演示模式 / 契约字段 / JS 语法）
& D:\wood\_venv\gpu\Scripts\python.exe -m pytest tests/app4 -q

# 离线视觉审阅（无需后端；?demo=1 不发起网络请求）
# 注意：截图请带 &motion=0 —— 状态点的无限呼吸动画会让 headless Chrome 的
# --virtual-time-budget 提前到期，入场动画停在半途，截出「下半页发灰」的假象。
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url "file:///D:/wood/app/web2/index.html?demo=1&motion=0" -Out D:\wood\.tmp\shots\demo.png
powershell -NoProfile -File D:\wood\tools\shot_dashboard.ps1 -Url "file:///D:/wood/app/web2/index.html?demo=1&case=unknown&motion=0" -Out D:\wood\.tmp\shots\unknown.png

# 真实后端（GET /dashboard 行为不变，docs\04 §7.2 冻结契约）
& D:\wood\_venv\gpu\Scripts\python.exe -m app.serve --config configs\app_demo_clf4.yaml --port 5071
# 浏览器打开 http://127.0.0.1:5071/dashboard
```

---

## 9. 与主线前端的关系（未变）

- `GET /dashboard` → **本页 v2**（`app\web2\index.html`）；
- `GET /` 与 `GET /legacy` → 仍返回 **M11** 六类研究原型页（`app\web\index.html`），遵守冻结契约 `docs\04 §7.2`；
- 两套前端共用同一后端：M12 用 `/classify` + `/review` + `/classifier_card`，M11 用 `/predict` + `/model_card`，互不影响。

---

## 10. v1 → v2 变更摘要

| 项 | v1 | v2 |
| --- | --- | --- |
| 数据契约 | 单层 `prediction/decision` | `coarse4 / fine / detections / research6 / timing_ms`（同时兼容 v1） |
| 结果卡 | 四张引导卡平铺 | 大徽章 + 置信度环 + **细类 top-3** + 单条投放指引 |
| 多目标 | 无 | **归一化 SVG 检测框** + 逐项列表 + `n_items` |
| 研究面板 | 六类单条 | **校准前后双条** + 熵 / T / τ_conf / τ_ent + 三态徽章 |
| 统计 | 复核触发 / 一致率 | **弃权率 / 记忆命中率 / 追回准确率** + 确认数 + 混淆矩阵 |
| 审核台 | 手动 | `unknown` **自动激活** + 激活态视觉 + 纠正入口 |
| 离线 | 需后端 | **`?demo=1` + 后端不可达自动降级** |
| 窄屏 | 单列 | **760–1119px 两栏**，<760px 单列；`minmax(0,1fr)` 防溢出 |

## 11. v2.1 视觉精修（2026-10-05）

只动表现层，**契约、id、token 名与数值一律未变**（`tests/app4/test_web2_dashboard.py` 全绿）。

| 项 | 改前 | 改后 | 为什么 |
| --- | --- | --- | --- |
| 六类双条配色 | raw = 橙、calibrated = 蓝 | **raw = 中性石墨 `--graphite-1/2`、calibrated = 主橙** | 原方案里「蓝」既是可回收物语义色又是 calibrated，橙既是主强调又是 raw，同一页同一个颜色承担 3 种含义，读者无法建立稳定映射 |
| 统计数字 | 三个数字分别是橙 / 蓝 / 蓝 | 统一 `--ink` + 等宽 `--font-mono` + `tabular-nums` | 指标读数属"仪器刻度"，不该与动作按钮抢强调色；等宽让小数点对齐 |
| 数据字体 | 仅 `tabular-nums` | 新增 `--font-mono` 令牌，用于指标/双条读数 | 零 CDN 前提下用系统等宽栈（Cascadia Mono / Consolas / ui-monospace） |
| 卡片交互 | 无悬停反馈 | `translateY(-2px)` + `--sh-lift`，**仅** `prefers-reduced-motion:no-preference` 下启用 | 微交互提升"可点"感知；低动效偏好下自动降级为静止 |
| 模型卡 chip | `GB/T GB/T 19095-2019` | `标准 GB/T 19095-2019` | 原文案标签与值重复 |
| 混淆矩阵 | 图注与下方图例重复；轴标题与列头重叠 | 图注压缩为「对角线 = 预测与人工一致 · n = N」；「人工确认 →」右对齐到末列 | 同一信息说三遍是噪声 |

> 精修依据：`ui-ux-pro-max` 的 `color`/`chart` 规则（"不依赖颜色单独表意"、"一个页面一个强调色"）
> 与 `frontend-design` 的内容纪律（标签必须承载真实信息）。

## 12. v2.2 数值可读性与口径澄清（2026-10-05）

起因：自测反馈两点——① 左侧细类显示「金属」、右侧 03 面板显示「玻璃」，看着像自相矛盾；
② 面板里一串数字（熵、T、τ、耗时、弃权率…）缺少解释，非本专业读者看不懂。
**契约字段 / 元素 id / 设计 token / 任何数值一律未动**，只加说明层。

| 改动 | 位置 | 说明 |
| --- | --- | --- |
| 口径标签 | 03 面板标题下 | 明确「03 = TrashNet 六类独立模型（EfficientNet-B0），与左侧 GCNet-EB3 四分类是**两个不同模型**」；两者分歧本身就是论文要观测的过度自信信号，不是错误 |
| 徽章三态说明 | 03 面板 | 接受 / 记忆命中 / 弃权 各自含义 |
| 双条说明 | 03 面板 | 上＝未校准 raw、下＝校准后 calibrated；T=1（服务口径）时必然重合，属配置口径而非故障 |
| 逐数值通俗解释 | 03 面板 5 个指标 + 3 段耗时、05 面板 3 项统计 | 每个数字旁新增 `.metric-h` / `.stat-h` 小字（熵、T、τ_conf、τ_ent、弃权率、记忆命中率、追回准确率、预处理/前向/端到端） |
| 顶部状态条读法 | 状态条下 | run_id / backbone / T / tau_conf / calibrated 逐项释义 |
| 02 面板读法 | 细类块下 | 环内数字＝四大类把握；细类＝具体是什么东西；top-3＝最可能的三个细类 |
| 温度 T 口径分离 | 服务 + 面板 | 服务 `ts_setting: none` ⇒ T=1.0（不施加校准，`/predict` 冻结）；面板另列该 run 的**离线拟合 T**，两者分开陈述 |

**温度 T 结论：保留，不删。** T 是校准曲线的自变量，ECE 与可靠性图随 T 变化，属实验分析范畴
（docs\04 §3 T7/T8：T 按方法各自拟合、禁止跨方法套用、禁止用 *_test 拟合）。
新增后端字段 `research6.temperature_fit = {source, primary, T, settings}` 为**只读展示**，
文件缺失即 `null`；不参与任何推理，`/predict` 的行为与字段一字未改。
`primary` 取 `src`（源域验证集标定，非 oracle）；`tgt_oracle` 使用目标域标签，仅作上限分析。

**前端行为**：`setTHint()` 在静态口径文案后追加该 run 的实测拟合值；无 `temperature_fit`
（离线 `?demo=1` 之外的降级场景）时回落到静态文案。离线演示数据已补 `temperature_fit`，
使 `?demo=1` 同样覆盖该元素。

## 13. v2.3 校准三态对比 + 面板③ 判定口径修正（2026-10-05）

### 13.1 新增：三态校准对比条（替换原「校准前 / 校准后」双条）

| 条 | 含义 | 口径 |
| --- | --- | --- |
| 未校准 raw | T=1，模型原样输出 | — |
| T_src 校准 | 在源域验证集上拟合的温度（本 run 1.3354） | 可部署口径 |
| T_tgt_oracle † 校准 | 用目标域**标签**拟合（2.7166） | **仅上限参考，不作部署口径** |

- 斜纹填充 = oracle 参考态，与实色可部署态在视觉上区分；图例三项，`.dual-head` 允许换行。
- 概率一律由 `analysis.lib.probs.to_probs(logits, T)` 计算（契约 P5）。新增只读字段
  `research6.raw_probs`、`research6.calibration_variants{src, tgt_oracle}`。
- 温度 > 1 会把过度自信的分布压平：图中 top-1 逐级变短、长尾变长，这正是校准在做的事。
- 温度文件缺失时自动退回「raw + 服务口径 calibrated」双态，说明文字同步降级。

### 13.2 修正：面板③ 的判定与阈值改用六类线自己的口径

原实现中面板③ 的徽章与 τ 取自**四分类线**（`res.decision` 与 `res.model.tau_*`），
与面板内展示的六类熵不是同一口径。现改为：

| 项 | 修正前 | 修正后 |
| --- | --- | --- |
| 徽章 / head-note | 四分类决策（含 `accept_memory`） | 六类线自己的 `accept` / `defer` |
| τ_conf / τ_ent | 四分类阈值 0.5592 / 1.1526 | 六类线阈值 0.5029 / 1.6084（`deferral` 段） |
| 判定来源 | 无 | 服务端按 `/predict` 同一规则计算（先熵、后置信度） |

- 新增只读字段：`research6.tau_conf`、`tau_ent`、`decision`、`decision_reason`。
- 徽章读法明示「这里是六类线自己的弃权判定；人工审核闭环与原型记忆属于四分类线」。
- 面板② 的四分类结论、审核台落库行为**未改**（`res.decision` 仍是四分类判定）。

### 13.3 演示数据自洽化

`?demo=1` 的四组样例原先数值不自洽（六类熵与 `raw_probs` 对不上；`calibrated_probs`
在温度 > 1 时反而更尖锐）。现按 `H(softmax(a·z)) = 目标熵` 反解缩放系数 `a`，
使 `raw_probs` / `entropy` / 三态 variants / 阈值判定互相自洽：

| 样例 | 六类熵 | 判定 |
| --- | --- | --- |
| accept | 1.18 | accept（< τ_ent 1.61，且 top 0.62 ≥ τ_conf 0.50） |
| memory | 1.64 | defer（> τ_ent）→ 四分类线命中原型记忆 |
| multi | 1.29 | accept |
| unknown | 1.74 | defer（> τ_ent） |

**测试**：`tests/app/test_serve.py` +2（三态概率与 `to_probs` 逐位对齐、无温度文件返回 None）、
`tests/app4/test_classify4_v2.py` +4 断言；全量 **607 passed / 47 文件**。
`/predict` 行为与字段一字未改。
