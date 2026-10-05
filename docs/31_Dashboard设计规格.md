# docs\31 Dashboard 设计规格（M12 前端）

> 状态：v1.0（2026-10-05）。实现：`app\web2\index.html`（单文件）。
> **硬约束：零 CDN**（不引 Tailwind / Chart.js / 外部字体 / 外部图标），
> 所有图表为**内联 SVG / CSS**。理由：答辩与离线演示必须可断网运行（`docs\25 §1.4`）。

## 1. 设计气质与 token

设计哲学：**approachable sophistication（亲和精致感）**——白底 + 橙色主强调 + 玻璃质感为核心。
原则：**风格为内容服务**，不堆砌特效。

| 类别 | 取值 |
| --- | --- |
| 底色 | `#F7F8FA` + 两枚低饱和光斑（橙 `#FFE7D1` / 蓝 `#E8F0FF`）——玻璃需要可模糊的底 |
| 玻璃卡 | `rgba(255,255,255,.62)` + `backdrop-filter: blur(18px) saturate(140%)` + `1px solid rgba(255,255,255,.85)` + 柔阴影 |
| 新拟态 | **只用于**按钮、进度环底座、开关；不承载语义 |
| 橙阶（单色体系） | `#FFEDD5 / #FDBA74 / #F97316 / #EA580C / #C2410C` |
| 信息蓝 | `#2563EB`，**只用于**可追溯/次要信息 |
| 四类语义色（冻结） | 可回收物 `#2563EB`、有害垃圾 `#DC2626`、厨余垃圾 `#16A34A`、其他垃圾 `#6E7A93` |
| 字号层级 | 12 / 13 / 15 / 17 / 22 / 34 px；权重 400 / 500 / 600 / 700 |
| 数字 | `font-variant-numeric: tabular-nums`（所有指标、阈值、耗时） |
| 圆角 | 卡片 20px、chip 999px、按钮 14px |
| 间距 | 4 / 8 / 12 / 16 / 24 / 32 px |
| 对比度 | 正文 ≥ 4.5:1；**语义不得只靠阴影或颜色**（每处同时有文字标签） |

## 2. 布局

- ≥1120px：12 列栅格，`gap 16px`；
- <1120px：各面板占满一行；
- <760px：单列堆叠，`guide` / `cats` 两列，`stats` 两列。

```
顶栏    标题 · 服务状态 pill · 模型卡 chips（run_id / 骨干 / τ_conf / 记忆阈值 / GB/T）
第一行  ① 上传卡(4)          ② 四分类结果(4)                ③ 六类研究面板(4)
第二行  ④ 人工审核台(7)                                      ⑤ 统计与混淆矩阵(5)
```

## 3. 面板规格

| 面板 | 内容 | 数据来源 |
| --- | --- | --- |
| ① 上传 | 点击/拖拽、预览、`开始识别`、`清除`；提示"同时调用 /classify 与 /predict" | 本地 |
| ② 四分类结果 | 大类大徽章（类别色）+ 置信度环（SVG）+ 四张投放引导卡（命中项高亮并展开示例）+ 语义色图例 | `/classify` 的 `prediction/guidance/decision` |
| ③ 六类研究面板 | 六类 **raw vs cal 双条**（raw 橙、cal 蓝）+ 预测熵 + 弃权阈值 + OOD 熵阈值 + 三态徽章 + 预处理/推理/端到端耗时 | `/predict`（主线模型） |
| ④ 人工审核台 | 四类按钮（语义色）+ 12 细类下拉 + 审核人 + 备注 + `提交人工确认` + 待审队列卡片（缩略图 + 快捷四类按钮） | `/review`、`/review/queue`、`/review/image/<sha1>` |
| ⑤ 统计 | 复核触发率 / 记忆命中率 / 人工-模型一致率 + 已记录·已复核·待人工 + 原型库规模 + 4×4 矩阵（行=模型预测，列=人工确认） | `/review/stats` |

## 4. 交互流程

```
选图 → [开始识别]
        ├─ /classify → accept            → ② 展示类别 + 引导；④ 提示"可随时改判"
        │             → accept_memory    → ② 展示记忆标签 + 相似度来源
        │             → unknown          → ②「无法识别 · 待人工补充」+ 模型猜测 chip（次要）
        └─ /predict  → ③ 校准条形 / 熵 / 弃权徽章 / 耗时
[提交人工确认] → POST /review → 刷新队列与统计 → **自动重放 /classify**（验证记忆立即生效）
```

- 模型弃权时，审核台提示条高亮（`reviewNote`），并把"是否弃权"作为**文案**而非仅靠颜色表达；
- `/classify` 或 `/predict` 返回 422/错误时，**另一侧面板仍照常渲染**（互不阻塞），
  错误以 `#notice` / 徽章文本显式呈现，不静默。

## 5. 可访问性与稳健性

- 所有图表都带 `aria-label`；矩阵单元格同时有数字（不靠颜色深浅单独表意）；
- 数字列统一 `tabular-nums`，避免跳动；
- 队列图片 `loading="lazy"`；空队列有明确文案而不是留白；
- 无外部请求：断网可用；无 `eval`，用户输入仅作为文本插入（`textContent` / `innerHTML` 仅用于自建模板）。

## 6. 与主线前端的关系

- `GET /dashboard`：**M12 Dashboard**（`app/web2/index.html`）；
- `GET /` 与 `GET /legacy`：仍返回 **M11** 六类研究原型页面（`app/web/index.html`）——
  为遵守冻结契约 `docs\04 §7.2`（`GET /` 返回 M11 前端）**不改其行为**；
- 两套前端共用同一后端：M12 用 `/classify`+`/review`+`/classifier_card`，
  M11 用 `/predict`+`/model_card`；互不影响，可同时打开对照。

## 7. 演示

```powershell
# 演示配置（指向冒烟权重；精度无数值意义，仅验证链路）
& C:\Users\13399\anaconda3\envs\wood\python.exe -m app.serve --config configs/app_demo_clf4.yaml --port 5071
# 浏览器打开 http://127.0.0.1:5071/
```

真实训练完成后把 `configs/app.yaml` 的 `classifier4.run_id` / `calibrated` 回填即可上线同一界面。
