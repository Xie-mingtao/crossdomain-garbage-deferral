# docs\31 Dashboard 设计规格（v2 · M12 前端重做）

> 状态：**v3.0**（2026-10-05，主题「Obsidian Lab」深色科技重做，见 §14）。实现：`app\web2\index.html`（**单文件自包含**，约 1990 行）。
> 验收测试：`tests\app4\test_web2_dashboard.py`（26 项静态验收，含 4 项四类语义色参数化子用例）。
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

---

## 14. v3.0「Obsidian Lab」深色科技重做（2026-10-05）

用户要求四条：① 面板③ 三态条改**逐类横向并列**（宽屏一屏看全六类、纵向高度减半）；
② **删掉冗余文字介绍**；③ 换**高级配色**；④ 整体重画为**科技高端风格**。
本轮**重写全部 CSS（§1–§15 全量替换）**，并同步更新
`tests\app4\test_web2_dashboard.py` 中锁定旧浅色 token 的 4 处断言（这是必要的规格变更，
不是「改测试凑过」：测试原本就把 v2 浅色主题钉死，见 §14.5）。

### 14.1 主题与 token（唯一真源仍是 `:root`）

| 类别 | 旧（v2.x 浅色） | 新（v3.0 Obsidian Lab） |
| --- | --- | --- |
| 底色 | `#F7F8FA` | `#06080D`（近黑石墨） |
| 极光光斑 | 橙 `#FFE7D1` / 蓝 `#E8F0FF` | 青 `#12E0F0` / 紫 `#6D5EF8`（`opacity:.30` + `blur(80px)`，`radial-gradient` 收敛到 68%） |
| 玻璃（核心纹理） | `rgba(255,255,255,.62)` + 亮边 `.85` | `rgba(255,255,255,.045)` + 发丝边 `.10`（**深色玻璃**） |
| 主强调 | 橙阶 `#FFEDD5 / #FDBA74 / #F97316 / #EA580C / #C2410C` | 科技青阶 `--a1..--a5`：`#082A33 / #0E7490 / #06B6D4 / #22D3EE / #A5F3FC` |
| 次要强调（注意力 / 待人工 / 告警） | — | 琥珀阶 `--o1..--o5`：`#2E1D06 / #B45309 / #F59E0B / #FBBF24 / #FCD34D` |
| 记忆 / 人工回流通道 | — | 紫罗兰 `--mem2:#8B7CF6` / `--mem3:#C4B5FD` |
| 信息蓝 | `#2563EB` | `#3B82F6` |
| 墨色 | 深色文字（`#1B2233`…） | 反相：`--ink:#E9EFF9` / `--ink-2:#A8B6CB` / `--ink-3:#7C8BA1` / `--ink-4:#5A6779` |
| 阴影 | 半透明黑 + 白色亮边 | 纯黑投影 + `--sh-edge:inset 0 1px 0 rgba(255,255,255,.06)` 发丝高光 |
| 新拟态 | 亮底内阴影（白高光 + 深投影） | 深底内阴影：`inset 1px 1px 2px rgba(255,255,255,.07), inset -2px -2px 6px rgba(0,0,0,.55)` |

**四类语义色仍冻结**：`--c-recyclable:#2563EB` / `--c-hazardous:#DC2626` /
`--c-kitchen:#16A34A` / `--c-residual:#6E7A93`，`test_four_semantic_colors_are_frozen` **未改**。
为解决近黑底上的对比度，新增两族**深底可读变体**（不替换原 token）：

| 变量族 | 用途 | 取值 |
| --- | --- | --- |
| `--c-*-br` | 小色块 / 描边 / 置信度环 / 图例点 / 矩阵轴标签 | `#5B93FF` / `#FF6363` / `#34D96F` / `#A9B7C9` |
| `--c-*-ink` | 深色表面上的**文字** | `#9DC0FF` / `#FFA8A8` / `#86E9AC` / `#C6D1E0` |

`COARSE` 数组新增 `br` 字段（`color` 保留，仍用于审核队列缩略图的实心占位底 + 白字）。
`.cat[data-c=...]` 的四个 dot 与 `.is-on` 渐变**仍直接写冻结字面量**，
保证 `#2563EB / #DC2626 / #16A34A / #6E7A93` 在文件中始终可被断言到。

### 14.2 面板③ 三态条：上下堆叠 → 逐类横向并列（本次核心）

| 项 | v2.3 | v3.0 |
| --- | --- | --- |
| 结构 | `.dual-row`：类别名 + 一行数值 + **3 根上下堆叠**的 `.bar-track` | `.c6`：左 92px 类别名 ｜ 右 `.c6-grid`（**3 列并排**：数值行在上、3 根横条在下） |
| 单类高度 | ≈ 49 px | ≈ 22 px |
| 六类总高 | ≈ 300 px | ≈ 165 px（**减少约 45%**） |
| 数值与条的关系 | 三类挤在一行、以「·」分隔，需对照图例猜 | 每列独立、`text-align:left`，**数值正对各自横条起点** |
| 旧结构 | `dual-row` / `dual-name` / `dual-vals` | 已从 CSS 与 JS 中**移除**（断言 `test_panel3_three_state_bars_are_side_by_side` 反向校验 `.dual-row{` 不存在） |

- 新增 CSS：`.c6`（`grid-template-columns:92px minmax(0,1fr)`）、`.c6-name`（`.is-top` 青色高亮）、
  `.c6-grid`（`repeat(3,minmax(0,1fr))`，`column-gap:5px`、`row-gap:3px`）、`.c6-v`（`.is-na` 灰化）；`.bar-track` 高度 7→6px。
- 三态顺序与图例一致：`raw 未校准`（石墨渐变）/ `T_src`（实心青，**可部署口径**）/ `T_oracle †`（斜纹青，**仅上限参考**）。
- 每行 `title` 保留完整读法（例：`未校准 raw 62.0% · T_src 校准 50.3% · T_tgt_oracle † 校准 31.5%`），
  鼠标悬停可查，正文不再占位。
- `<760px` 断点类别列收窄到 78px，三列横条仍可读（已在 820px 实测）。

### 14.3 删冗余文字（只删**叙述**，不删**信息**）

| 位置 | 处理 |
| --- | --- |
| 顶栏「状态条读法：`run_id`＝… `tau_conf`＝… `calibrated`＝…」整段 | **删**（chip 自身即标签，无需逐项解释） |
| 面板① 底部 `POST /classify` / `POST /predict` 说明段 | **删**（契约字段仍在 JS 中引用，`test_api_v2_contract_surface` 仍通过） |
| 面板②「读法：环内数字＝… top-3＝…」段 | **删**（环中心自带「置信度」caption，细类块自带标签） |
| 面板③ `.scope-tag` 口径长段（约 4 行） | **删** → 压缩为单行 `.r6-scope`：「论文研究线 · TrashNet 六类独立模型，与左侧四分类互为对照」；完整解释（含「细类说金属、这里说玻璃不是错误」）移入 `title` |
| 面板③「徽章读法」+「三态对比」+「耗时分解」三段 `.tech-hint` | **删** → 说明分别移入 `.dual-head` / `.timing` 的 `title` |
| 面板③ 4 个 `.metric-h` 长解释 | **删** → 移入各 `.metric` 的 `title` |
| 面板③ 温度卡 `.metric-h` | **保留 `#tHint`**：显示该 run 的**拟合 T**（`拟合 T_src 1.335 · T_oracle† 2.717`）。这是**数据**不是叙述，且 `KEY_IDS` 要求该 id 存在 |
| 面板⑤ 3 个 `.stat-h` 长解释 | **删** → 移入各 `.stat` 的 `title` |
| 面板③ 耗时块 | 3 行竖排 → **单行横排**（`预处理 12 ms · 前向 88 ms · 端到端 110 ms`） |

新增静态断言 `test_no_redundant_prose_blocks`：`scope-tag` / `tech-hint` 类名不得回归，
同时要求 `metric-h`（拟合 T 行）仍在，防止「净化过头」把数据行一起删掉。

### 14.4 视觉细节（科技高端）

- 顶栏顶部 1px 渐变发丝线（青 → 紫），替代原先 2px 橙蓝渐变条；状态点加外发光 `0 0 10px`。
- **四分类大徽章**：由满饱和实心块改为**深色半透明渐变 + 同色描边 + 同色投影**
  （例：`linear-gradient(150deg,rgba(37,99,235,.55),rgba(29,78,216,.20))` + `border-color:rgba(91,147,255,.45)` + `0 16px 34px rgba(37,99,235,.22)`），
  大字号亮色文字——深底上更"贵"，且不刺眼。
- 置信度环底座改 `rgba(255,255,255,.08)` + 12px 青色 `drop-shadow` 外发光。
- **三态语义色分工**：`.state.is-accept`＝青、`.is-memory`＝紫罗兰、`.is-unknown`（含 defer）＝琥珀、默认（等待）＝中性。
- **混淆矩阵**改为青色热力图：`rgba(34,211,238, 0.12 + 0.42·t)`，数字统一亮色 `#EAF9FF`，
  对角线额外加 `#22D3EE` 1.6px 描边；**零值格 `rgba(255,255,255,.05)` + 灰字**，仍坚持「数字始终标注、不依赖颜色深浅单独表意」。
- 离线演示插画（内联 SVG 静物）整体改为**暗室棚拍**色调：天空 `#0C1622→#0A1017→#101B2C`、
  台面 `#16212F→#0C141E`、阴影 `rgba(0,0,0,.55)`；未识别态模糊团压到 `opacity:.5` + `blur(10px)`。
- `input[type=text]` / `select` 深色化，并**显式给 `select option` 深底**（否则 Windows 下下拉列表会是白底白字）。
- 字体栈、字号层级、圆角、间距、动效曲线、`motion=0` / `prefers-reduced-motion` 全部**未改**（仍受原断言约束）。

### 14.5 规格变更登记（为什么动了测试）

`tests\app4\test_web2_dashboard.py` 原本**把 v2 浅色主题写成硬约束**，故本轮必须同步 4 处：

| 断言 | 旧期望 | 新期望 |
| --- | --- | --- |
| `test_glassmorphism_tokens` | `rgba(255,255,255,.62)` / `.85` | `rgba(255,255,255,.045)` / `.10` |
| `test_background_and_glow_spots` | `--bg:#F7F8FA` / `#FFE7D1` / `#E8F0FF` | `--bg:#06080D` / `#12E0F0` / `#6D5EF8` |
| `test_orange_scale_and_info_blue` → `test_accent_scales_and_info_blue` | 橙阶 5 色 + `--info:#2563EB` | 琥珀阶 5 色 + 科技青阶 4 色 + `--info:#3B82F6` |
| 新增 3 项 | — | `test_tech_cyan_scale_present` / `test_panel3_three_state_bars_are_side_by_side` / `test_no_redundant_prose_blocks` |

**未改的硬约束**：零 CDN、单 `<style>`/`<script>`、四类语义色冻结、字号层级、`tabular-nums`、
圆角与间距尺度、新拟态仅限按钮/环/开关（`.glass` 与 `.card` 不得含 `var(--neu)`）、
12 列栅格 + 1120/760 断点、`KEY_IDS` 全量、未知态主标签、演示模式四样例、结构闭合、内联 JS 过 `node --check`。

### 14.6 验收证据

| 项 | 结果 |
| --- | --- |
| `pytest tests -q` | **610 passed**（基线 607 + 新增 3；`--basetemp` 见 §8） |
| 真机端到端（真实权重 `POST /classify`） | `paper→可回收物`、`battery→有害垃圾`、`biological→厨余垃圾`、`trash→其他垃圾`、`metal→可回收物`、`brown-glass→可回收物`——**六张全对** |
| 细类输出 | 纸张 / 废电池 / 生物质（剩饭菜叶果皮等）/ 其他杂物 / 金属 / 棕色玻璃瓶——**是具体物体，不再是「全是 paper」** |
| 真实请求的 `research6` | 含 `raw_probs` + `calibration_variants{src,tgt_oracle}` + `temperature_fit`；例 metal：raw 99.26% → T_src 1.335 → T_oracle 2.717，三态条在真实链路成立 |
| 端到端耗时（真实） | `preprocess 0.6 ms` / `forward 177.8 ms` / `total 337.7 ms`（含细类头 150 ms） |
| 零 CDN 复检 | `http://`、`https://`、`<link`、`@import`、`@font-face`、`xmlns`、`url(...//` 全部 0 处 |
| 内联 JS 语法 | `node --check` 退出码 0（60099 chars） |
| 截图 | `.tmp\shots\v11_multi.png`（1560×1240 宽屏）/ `.tmp\shots\v11_w820.png`（820px 断点） |

### 14.7 未做 / 已知取舍

- **未用 Figma**：本会话无 Figma MCP 通道，设计稿以「可运行的高保真实现 + 本规格 §14」承担；
  `?demo=1&motion=0` 的四组样例即为可截图复现的视觉基线。
- **未引入任何外部字体**：零 CDN 是硬约束（§1），「科技感」由字重层级 + 等宽数字 + 字距 + 玻璃质感承担，
  而非换字体。若后续允许自托管字体，应作为 **v4 独立议题**另外评估（会破坏「断网可用」）。
- **未做深色/浅色双主题切换**：全站统一为深色（用户明确「整套界面风格保持统一，不要混搭冲突效果」）。
