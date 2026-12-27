# 63 给 GPT 的接手文档（轻量化垃圾投放引导系统）

> 交接日期：2026-12-26  
> 工作目录：`D:\wood`（Windows PowerShell / 原生 Windows 路径）  
> Python：`D:\wood\_venv\gpu313\Scripts\python.exe`  
> 本文件是接手入口；细节以 `README.md`、`docs/59`、`docs/60`、`docs/61`、`docs/62` 为准。

## 1. 项目主题与定位

- **论文题目**：《轻量化迁移学习驱动的垃圾投放引导系统研究与实现》
- **类型**：本科毕业设计 / 工程型系统论文（不是算法理论创新论文）。学校：珠海科技学院，模板为 2027 届（2023 级）信息系统开发类。
- **核心问题**：在 CPU、离线、模型 ≤10 MB、单张 P95 ≤150 ms 的约束下，用**同一套轻量模型与服务**支撑两类场景：
  1. **社区投放引导**（`/community`）：居民对垃圾拿不准时拍照，返回四类、细类、置信度、三步投放建议与桶色；不确定时提示补拍或咨询社区垃圾分类督导员，**不显示分拣动作**。
  2. **分拣线自动分拣**（`/dashboard`）：传送带 + 摄像头 + 系统 + 分拣装置；确定时输出 `sort` 指令；不确定时输出 `temp_zone`，进入**临时分类区**，由人工分拣并在审核台标注；标注结果结构化沉淀，供**人工评估后的离线升级**使用，**不自动训练**。
- **技术主线**：MobileNetV3-Large 多任务学生（4 大类 + 12 细类）← 知识蒸馏自两个 EfficientNet-B0 种子集成；FP16 ONNX Runtime；Flask + SQLite；原型记忆热加载 + 人工审核；三级决策（阈值 → 第二级复核 → 三态指令）。
- **术语/口径**：双场景共用同一模型与 `/classify`，通过 `scene=community|line` 区分；社区页只渲染 `guidance`，分拣线渲染 `dispatch`。人工标注只做样本沉淀，不写“自动训练/自动学习”。

## 2. 已经完成的工作

### 2.1 论文终稿（截至 2026-12-23 最后导出）

- [终稿 PDF](<D:/wood/论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.pdf>)：**45 页、22,144 字、17 表、13 图**。
- [终稿 docx](<D:/wood/论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.docx>)：同上，目录由 Word 更新。
- [草稿 docx](<D:/wood/论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx>)：`tools/build_thesis.py` 的直接输出，导出终稿时以它为输入。
- 已有结构（按章）：摘要/英文摘要 → 第 1 章绪论 → 第 2 章相关技术 → 第 3 章需求分析（双场景、四角色、12 项功能、9 项非功能、用例图 3-1、DFD 图 3-2/3-3、可行性）→ 第 4 章设计（架构图 4-1、E-R 图 4-2、数据表 4-1~4-3、接口表 4-4、双场景决策/临时区）→ 第 5 章实验（5.1 设置、5.2 骨干选型、5.3 蒸馏/量化、5.4 单任务/多任务消融、5.5~5.7 三口径/阈值、5.8 新类增量、5.10 小结）→ 第 6 章实现与测试（6.1 环境、6.2.1~6.2.6 模块、6.3 功能测试、6.4 性能/稳定性、6.5 系统演示、6.6 可用性、6.7 小结）→ 第 7 章总结/不足/展望 → 参考文献 25 条 → 致谢。
- 模板格式：A4；页边距上下左右 2.5 cm、页眉 1.5、页脚 1.75；章标题黑体 16 居中、节 15、小节 14；正文宋体 12、行距 1.25、首行缩进 0.74 cm；摘要约 430 字；关键词 5 个（垃圾分类；迁移学习；轻量化模型；知识蒸馏；社区与分拣线）。
- 参考文献：25 条（22 篇期刊 + 2 篇会议 + 1 项标准；IOP 按期刊计约 84%），全部正文上标引用，首次出现顺序 1→25。
- 2026-12-18 的 UI 改版和 2026-12-23 的访问控制/反馈改造都已写入论文：6.2.5 双前端、6.2.6 访问控制、长期分享与反馈、4.5 接口表新增 `/login`、`/feedback/submit`、`/feedback/list`、`/review/queue` 的 `category`。
- 6.3 当前写“2026-12-23 全量运行 1,053 项、失败 0 项、退出码 0”。

### 2.2 核心实验数字（写论文时必须保持一致）

| 项 | 数值 / 结论 | 产物 |
| --- | --- | --- |
| 训练池 | 39,147 张 / 4 类（可回收 18,198、其他 7,589、厨余 2,682、有害 1,619）；划分 30,088 / 6,229 / 2,830 | `data4/splits/samples4v3_manifest.json` |
| 学生基线（MBv3-L，四类） | 0.9081（全 test 2,830） | `artifacts/clf4/tables/T-L7_base_s0_full.json` |
| 蒸馏后（粗类） | 0.9180（2,830 张，+0.99 点） | `T-L7_kd_full.json` |
| 蒸馏细类副作用 | 0.9081 → 0.8931（-1.50 点；因为只传粗类软标签） | `T-L7_kd_full.json`（acc_fine 0.893111）/ `T-L7_base_s0_full.json`（acc_fine 0.908142）；论文 5.3 |
| 教师 EB0（全集） | 0.9304（前版曾在 800 子集 0.9725，不可与全集混用） | `T-L7_teacher_full.json` |
| 域内级联 test | **0.9318**，复核率 **5.8%**，macro-F1 0.9151 | `T-L12_scene_eval.json` |
| 换数据集严格未见 | **0.9222**，复核率 **1.7%**，macro-F1 0.7982（garbage12 + trashnet，5,023 张） | `T-L12_scene_eval.json` |
| 学生部署模型 | FP16 **8.07 MB**，P50 **4.16 ms**，P95 **9.13 ms**，吞吐约 200 张/秒 | `T-L7_kd_fp16_bench.json` |
| INT8 | 动态 0.28 / 静态 0.3388（800 张子集，精度崩，不采用） | `T-L2_eb0_dynamic.json` / `T-L2_eb0_static.json` |
| 5.4 消融（2 seeds 均值） | 单任务四类 **0.9111**；单任务细类 **0.9088**；多任务四类 **0.9060**、细类 **0.9052**（低 0.51/0.35 点）；双单任务 16.18 MB / 7.49 ms，多任务 8.07 MB / 3.84 ms | `artifacts/thesis/ablation_summary.json`、`T-L5_*_bench.json` |
| 5.8 新类增量 | 池 504 / 训练 403 / 留出 101 / 回放 1209；域内 0.9250→0.9245（-0.05 点）；严格未见 0.948107→0.945302（-0.28 点）；新类留出 0.821782→0.841584（**+1.98 点 < +5 门限**）；门禁 **reject**，无 swap | `artifacts/clf4/models/auto_nc/nc_20261127/run.json`；CPU 复跑 `auto_nc_repro/nc_repro/run.json`（新类 0.841584，域内 0.9205 vs 0.9245，0.40 点波动） |
| 72 h 长跑 | 墙钟 72.0 h，但主机休眠 2 段共 **9.51 h**（12-15 00:13–09:34 9.36 h + 约 9 min），有效活跃 **62.5 h**；请求 **209,456**，错误 **0**，重启 **0**；VMS 1,135.33–1,148.38 MB，漂移 **+0.77 MB**，斜率 **+0.0194 MB/h**；RSS 52.7–140.94 MB，漂移 +8.58 MB；线程 105–129；句柄 406–642；P95 197.58→189.56 ms | `artifacts/soak/soak72_20261214/summary.json`、`summary_enriched.json`、`metrics.csv`、`heartbeat.json` |
| 全量测试 | **1,053 项，0 失败、0 错误，503.2 s**（2026-12-23） | `artifacts/thesis/pytest_final5.xml` |

### 2.3 系统实现与功能（现状）

- **主服务** `app/serve.py`；可选模型/审核：`app/classify4.py`、`app/review_store.py`、`app/infer.py`、`app/cascade...` 等。
- **双前端**：
  - 社区页 `app/web2/community.html`：移动优先，拍照/选图 → 类别色、置信度/进度条、细类、编号投放建议；不确定显示“无法确定”并提示督导员；不出现 `temp_zone`。
  - 分拣线看板 `app/web2/index.html`：2026-12-18 改版为 **识别 / 审核台 / 统计 / 模型** 四标签；默认“识别”只显示上传卡 + 结果卡；审核队列默认前 5 条可展开；模型细节/统计/审核独立标签。原五面板/所有既有 id 仍在，改版是追加样式层 + 视图控制器。
  - 登录页 `app/web2/login.html`；反馈页 `app/web2/feedback.html`；SUS 页 `app/web2/sus.html`（搁置）。
- **双场景接口**：`POST /classify` 读 form/query 的 `scene`（community/line，非法回退 line），响应 `scene.mode/audience`；社区只渲染 guidance，分拣线渲染 dispatch（sort/temp_zone）。
- **审核台**：四类按钮 + 细类 + 审核人 + 备注 + 幂等提交；原型记忆热加载；临时区队列 `/review/temp_zone` 与 CSV 导出 `/review/temp_zone.csv`。
- **审核队列类别筛选**：
  - API `GET /review/queue?status=pending&limit=50&category=recyclable|hazardous|kitchen|residual|unknown`；有效类别 = 人工确认优先，否则模型预测；`unknown` = 两者皆空；非法值 400；返回 `category` 与 `category_counts`。
  - 当前库：待审 519 → 可回收 231、有害 69、厨余 100、其他 119、未识别 0。
  - 前端 `#queueCategory` 下拉带数量；刷新/审核后保持筛选；前端演示模式客户端过滤。
- **访问控制 / 长期登录**（`app/auth.py`）：
  - `WOOD_ACCESS_PASSWORD` 设置时启用；`/login` 口令校验，成功写 `wood_session`（HttpOnly、SameSite=Lax、默认 30 天、每次访问自动续期；`WOOD_COOKIE_SECURE=1` 时 Secure）；密钥 `WOOD_SESSION_SECRET` 或 `artifacts/auth/session_secret.txt`；同 IP 10 分钟 8 次错误 429。
  - 受保护：`/dashboard`、`/`、`/legacy`、`/review/*`、`/classifier_card`、`/model_card`、`/feedback/list`；页面 302 登录，API 401。公开：`/community`、`/classify`、`/demo/sample/*`、`/healthz`、`/feedback`、`/feedback/submit`、`/login`、`/auth/status`。`/logout` 清会话。
  - 未设置 `WOOD_ACCESS_PASSWORD` 时认证关闭，保证既有测试/离线演示不受影响。
- **分享脚本**：`tools/share_setup.py` 生成 `configs/share.local.json`（口令、`session_secret`、端口/host）与 `artifacts/share/access.txt`；`tools/start_shared.py` 读取并设置环境、启动 `app.serve`。当前本地配置已生成（口令请从上述本地文件读取，**不要公开贴出**）。
- **反馈**：`GET /feedback` 公开表单；`POST /feedback/submit` 写 `artifacts/feedback/feedback.jsonl`；`GET /feedback/list` 需登录。字段：name/role/rating 1–5/message 2–2000/contact。当前反馈为 **0 条**。

### 2.4 长期访问现状（关键！）

- 之前 `trycloudflare.com` quick tunnel 过期/换域名，且 `app.serve` 作为会话后台任务会随会话结束被杀，所以“短时链接”不可持续。
- **应用侧已就绪**：登录保护 + 30 天滑动会话 + 一键分享脚本 + 部署示例；**但永久公网 HTTPS 入口尚未配置**，因为本机没有 Cloudflare 登录凭据（无 `~/.cloudflared/cert.pem`）、没有域名/VPS/Tailscale 账号。
- 当前本地登录入口（若服务已启动）：`http://127.0.0.1:5195/login`；启动命令：
  `D:\wood\_venv\gpu313\Scripts\python.exe tools\start_shared.py`（HTTPS 反代后加 `--cookie-secure 1`）。
- 固定入口方案见 `docs/62_长期访问与分享方案.md` 与 `deploy/cloudflared/config.example.yml`、`deploy/Caddyfile.example`：
  - A. Cloudflare Named Tunnel + 用户自有域名（推荐，需 `cloudflared tunnel login`）；
  - B. VPS + Caddy 自动 HTTPS；
  - C. Tailscale Funnel（小圈子）。
- **不要把 quick tunnel 当作长期方案**；如需公网固定链接，先向用户索要 Cloudflare 托管域名或 VPS/Tailscale 条件，再配置固定域名。

### 2.5 测试与验证

- 全量：`pytest tests -q --basetemp=D:\wood\.tmp\pt_final5 -p no:cacheprovider --junitxml=D:\wood\artifacts\thesis\pytest_final5.xml` → **1,053 passed, 0 failed, 0 errors, 503.2 s**。
- 新增测试：
  - `tests/app4/test_web2_scene.py`（4 项）：`/classify` 的 scene 表单/查询/默认/非法回退。
  - `tests/app4/test_access_feedback_filter.py`（4 项）：queue 类别过滤与计数（人工优先）、auth 门禁/登录 Cookie/退出、反馈公开提交与受保护列表。
  - `tests/app4/test_web2_community.py`（4 项静态）；`tests/app4/test_web2_dashboard.py`（30 项静态，含零外链、单 style/单 script、id、token 约束）。
- 术语检查：`python tools/terminology_check.py` → passed（`KEY_NUMBERS` 已包含 `1,053`，已移除“社区居民”禁用项）。
- 本地预查重（旧记录）：1.93%，仅作改写参考；**正式学校查重仍待用户处理**。

## 3. 接手后必须重点关注的事项（硬约束）

1. **严禁编造数据**：SUS 均值、长跑、准确率、测试数都必须来自实际产物。当前 SUS 0 份；不要生成任何 SUS 数字。
2. **72 h 不是严格连续**：墙钟 72 h 含主机休眠 9.51 h，有效活跃 62.5 h；论文 6.4/7.2/图 6-1 已如实披露并标灰休眠区。不要改回“连续 72 h 无中断”。用户已明确**搁置**严格连续 72 h 复跑与 SUS 有效问卷收集（2026-12-18），除用户重新要求外不要处理。
3. **旧重模型数字只作参照**：GCNet-EB3 0.9864、旧 97.73%/72.77% 等不是最终系统指标；最终轻量口径必须并列 0.9180（学生）/0.9318（级联，复核 5.8%）/0.9222（严格未见，复核 1.7%）。旧 800 子集的 0.9725 不得与 8.07 MB 混写。
4. **骨干选型并不完整**：受控训练仅 MBv3-Large 与 EfficientNet-B0；EB3/GCNet 仅参照；ResNet50 未完成；λ 消融未做（这些已在 7.2/ docs/59 记录，不要写成“五骨干完整对比”）。
5. **新类增量未上线**：+1.98 点 < +5 门限，门禁 reject；accepted 候选带四类 auto_label，不是真新类；灯管/陶瓷/大骨头仍无训练数据。
6. **论文生成链**：不要直接手改 docx 作为唯一来源；改 `tools/build_thesis.py` → 重建 docx → Word 导出 PDF。若直接改 docx，下一次重建会覆盖。
7. **Word 导出**：先 `Get-Process WINWORD -ErrorAction SilentlyContinue | Stop-Process -Force`；再：
   `powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\wood\.tmp\export_final.ps1 -Docx "D:\wood\论文_..._草稿.docx" -Pdf "D:\wood\.tmp\checkX.pdf"`。导出脚本会更新目录并保存输入 docx，然后生成 PDF。最后把草稿复制为终稿并同样导出。
8. **改文字/数字后级联更新**：
   - 测试数变化 → `tools/build_thesis.py` 6.3 文本 + `tools/terminology_check.py` `KEY_NUMBERS` + `docs/59` + README；
   - 字数/页数变化 → `docs/59` 快照/字数行/PDF 行、README 终稿行；
   - 术语检查必须重跑，确保禁用词/关键数字全过。
9. **UI 静态测试约束（非常容易踩）**：
   - `test_web2_dashboard.py` 要求页面只有 **1 个 `<style>` 和 1 个 `<script>`**、`<body>`/`</body>` 等各 1 个；新增 CSS/JS 必须追加在原来的块内，不能新开第二个块。
   - 不得出现 `http://`、`https://`、`<link`、`@import`、`xmlns` 等（内联 SVG 也不带 xmlns）；不能 `eval(`/`new Function(`。
   - 关键 id 全部不能删（`KEY_IDS` 列表见测试文件）；`cardUpload/cardResult/cardModel/cardReview/cardStats` 与类 `span4/span5/span7` 保留。
   - `tools/build_pages.py` 要求 dashboard 里 `href="/"` 恰出现 1 次，不能加含这个字面量的 CSS/JS（曾因 `.foot a[href="/"]` 失败，已改 `:first-of-type`）。
   - 新增 JS 必须能通过 `node --check`（Node 在 `D:\Program Files\nodejs\node.exe`）；脚本大括号/圆括号/方括号要配平。
10. **认证默认关闭/按环境启用**：`WOOD_ACCESS_PASSWORD` 未设置时所有既有测试/无认证请求正常；不要将口令硬编码进 app 或测试；`configs/share.local.json`、`artifacts/auth/`、`artifacts/feedback/`、`artifacts/share/` 已在 `.gitignore`，勿提交/公开。
11. **Git**：当前工作区有大量未提交的已改/未跟踪文件（论文、图、artifacts、docs 等），不要随意 revert/覆盖；用户没有要求 commit。修改范围尽量小而明确。
12. **Hindsight memory**：此前调用返回 401（无 API token），不能依赖它；以磁盘文件为准。

## 4. 目前欠缺 / 未完成 / 可继续改进

| 事项 | 现状 | 优先级建议 |
| --- | --- | --- |
| **永久公网固定 HTTPS 入口** | 应用侧登录/脚本/文档已就绪；缺外部域名或 VPS/Named Tunnel 凭据 | 高（若需发给导师同学）；向用户要 Cloudflare 托管域名并让其 `cloudflared tunnel login`，或 VPS/Tailscale |
| **SUS 有效问卷** | 0 份，6.6 表 6-5 为“—”，7.2 如实写样本不足；问卷/评分工具已存在；用户已搁置 | 不要自行处理；如用户重启则收 ≥5 份后运行 `tools/sus_score.py` 回填 6.6/3.3/7.2 |
| **严格连续 72 h** | 墙钟 72 h 含 9.51 h 主机休眠；有效 62.5 h；用户已搁置复跑 | 不要自行处理；如用户要求重跑，需禁睡眠并持续 72 h 活跃运行 |
| **正式查重** | 仅本地预查重 1.93%；学校系统未做；用户曾说暂不管 | 提交前由用户完成正式查重 |
| **真实分拣硬件/摄像头联合测试** | 仅识别与指令层、软件演示；无真实传送带/分拣装置闭环 | 论文 7.2 已披露；有条件再做硬件联调 |
| **新类真实样本** | 灯管/陶瓷/大骨头无训练数据；增量增益未达上线门限 | 数据采集后重跑门禁，不要直接改结论 |
| **骨干/消融完整性** | EB3/GCNet 参照、ResNet50 未跑、λ 消融未做 | 如时间允许补受控实验；否则保留 7.2 说明 |
| **细类跨域** | 细类只在域内评测，跨数据集未系统评估 | 可作后续工作 |
| **反馈数据** | `artifacts/feedback/feedback.jsonl` 当前 0 条；`/feedback` 与 `/feedback/list` 已就绪 | 固定域名后发分享话术，收到反馈再分析 |
| **第 3 章需求 vs 新增功能** | 3.2 仍写“十二项功能 F1–F12”，6.2.6 的登录/分享/反馈与队列类别筛选是后续工程增强，未纳入 F 编号 | 若答辩要求严格对应，可考虑补 F13/F14 并把“十二项”改“十四项”；需全章搜索同步 |
| **界面可访问性/极端适配** | 新版 UI 已在 390/760/1000/1440 用 CDP 审计无横向溢出；未做完整 WCAG/读屏测试 | 可选优化 |
| **部署 WSGI** | 当前 `app.serve` 用 Flask 开发服务器；docs/62 建议固定入口用反向代理/常驻服务 | 长期部署建议换 waitress/gunicorn + 进程守护 |

> 已明确不变的限制：模型精度未达开题 ≥96% 目标，实际级联 0.9318；SUS 未形成结果；长跑非严格连续；正式查重未做。这些均已在论文 7.2 披露，不要掩盖或删除。

## 5. 材料清单与位置

### 5.1 论文与构建

| 材料 | 路径 |
| --- | --- |
| 终稿 PDF | `D:\wood\论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.pdf` |
| 终稿 docx | `D:\wood\论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.docx` |
| 草稿 docx（构建产物） | `D:\wood\论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx` |
| 论文生成脚本（正文/表格/图号/参考文献） | `D:\wood\tools\build_thesis.py` |
| Word 导出 PDF/更新目录脚本 | `D:\wood\.tmp\export_final.ps1` |
| 论文文本导出 | `D:\wood\tools\export_thesis_text.py`（输出 `D:\wood\.tmp\thesis_text.md`） |
| 核查报告（进度快照/格式/数据口径/清单） | `D:\wood\docs\59_论文定稿核查报告.md` |
| 术语/关键数字检查 | `D:\wood\tools\terminology_check.py`（`KEY_NUMBERS` 当前含 1,053） |
| 本地预查重 | `D:\wood\tools\plagiarism_prescan.py` → `artifacts/thesis/plagiarism_prescan.json` |

### 5.2 图与表（`D:\wood\artifacts\thesis\`）

- 用例图：`fig3_1_usecase.png`
- 数据流图：`fig3_2_dfd_top.png`、`fig3_3_dfd_l1.png`
- 架构图：`fig4_1_architecture.png`
- E-R 图：`fig4_2_er.png`
- 阈值扫描/混淆矩阵：`fig5_1_sweep.png`、`fig5_2_confusion.png`
- 消融图：`fig5_3_ablation.png`
- 72 h 图：`fig6_1_stability.png`（含灰色主机休眠区间）
- 分拣线识别：`fig6_3_result.png`；社区页：`fig6_4_community.png`；审核台：`fig6_5_review.png`；统计：`fig6_6_stats.png`
- 图的生成脚本：`tools/thesis_diagrams.py`（用例/架构/E-R/DFD）、`tools/thesis_figs.py`、`tools/thesis_figs_extra.py`（消融/稳定性）
- 关键 JSON：`ablation_summary.json`、`terminology_check.json`、`pytest_final5.xml`

### 5.3 实验数据 / 证据

| 材料 | 路径 |
| --- | --- |
| 四口径/场景评测 | `artifacts/clf4/tables/T-L12_scene_eval.json` |
| 学生基线/蒸馏/教师/FP16 基准 | `artifacts/clf4/tables/T-L7_base_s0_full.json`、`T-L7_kd_full.json`、`T-L7_teacher_full.json`、`T-L7_kd_fp16_bench.json` |
| INT8 对照 | `T-L2_eb0_dynamic.json`、`T-L2_eb0_static.json` |
| 5.4 消融 | `artifacts/clf4/tables/T-L5_st_ablation.log`、`T-L5_stcoarse_bench.json`、`T-L5_stfine_bench.json`、`T-L5_mt_bench.json`、`artifacts/thesis/ablation_summary.json` |
| 新类增量主记录 | `artifacts/clf4/models/auto_nc/nc_20261127/run.json`（同目录 metrics/holdout/audit.jsonl） |
| 新类增量 CPU 复跑 | `artifacts/clf4/models/auto_nc_repro/nc_repro/run.json` |
| 72 h 长跑 | `artifacts/soak/soak72_20261214/`：`metrics.csv`、`summary.json`、`summary_enriched.json`、`heartbeat.json`、`server.log`、`supervisor.log` |
| 训练/评测脚本 | `tools/train_st_ablation.py`、`tools/run_st_ablation.ps1`、`tools/aggregate_ablation.py`、`tools/soak72.py`、`tools/soak_report.py` |
| SUS（搁置） | `app/web2/sus.html`、`tools/sus_server.py`、`tools/sus_score.py`、`artifacts/sus/responses.jsonl`（0 条）、`tests/tools/test_sus.py` |
| 反馈（当前 0 条） | `artifacts/feedback/feedback.jsonl`；`app/feedback.py`；`app/web2/feedback.html` |
| 分享/认证配置（敏感，勿公开） | `configs/share.local.json`、`artifacts/share/access.txt`、`artifacts/share/server.log` |

### 5.4 系统代码 / 前端 / 文档

| 材料 | 路径 |
| --- | --- |
| 主服务与路由 | `app/serve.py` |
| 认证/会话 | `app/auth.py`、`app/web2/login.html` |
| 四分类/审核库/反馈 | `app/classify4.py`、`app/review_store.py`、`app/feedback.py` |
| 分拣线看板（新版四标签） | `app/web2/index.html` |
| 社区投放页（新版） | `app/web2/community.html` |
| 登录/反馈页 | `app/web2/login.html`、`app/web2/feedback.html` |
| 一键分享/启动 | `tools/share_setup.py`、`tools/start_shared.py`、`tools/sus_server.py` |
| 分享方案与部署示例 | `docs/62_长期访问与分享方案.md`、`deploy/cloudflared/config.example.yml`、`deploy/Caddyfile.example` |
| 双场景与 SUS 说明 | `docs/60_双场景与SUS评测.md` |
| 界面改版记录 | `docs/61_界面改版记录.md` |
| 项目总纲/答辩修改 | `docs/00_项目总方案_轻量化系统.md`、`docs/57_答辩后修改清单.md` |
| 总体 README | `D:\wood\README.md`（含最终状态、启动、文档导航） |
| 测试 | `tests/app4/test_web2_dashboard.py`、`test_web2_community.py`、`test_web2_scene.py`、`test_access_feedback_filter.py`、`test_export4.py` 等；全量结果 `artifacts/thesis/pytest_final5.xml` |
| 数据集清单 | `data4/splits/`（raw 不入 git）；训练池 39,147 口径见 `docs/59` / `README` |

## 6. 推荐接手顺序

1. 先读 `docs/63`（本文件）→ `README.md` 第 2 节 → `docs/59` 的“进度快照”和“清单” → `docs/60/61/62`。
2. 打开终稿 PDF 核对当前版本（45 页/22,144 字/13 图/17 表）和 6.4/6.6/7.2 的免责声明。
3. 需要改论文前：先确认改的是 `tools/build_thesis.py` 而非直接改 docx；确认所有数字来自对应 JSON/XML。
4. 需要改系统前：先看 `tests/app4/test_web2_dashboard.py` 的静态约束和 `test_access_feedback_filter.py`；改完运行相关测试，最后全量 pytest。
5. 每次改完：`terminology_check.py` → rebuild docx → Word 导出 PDF → pdftotext 核对 1,053/页数/图号 → 更新 `docs/59` 与 README。
6. 除非用户明确重启，不要做 SUS 有效问卷收集或严格连续 72 h 重跑；固定公网链接需先向用户要域名/Cloudflare 或 VPS/Tailscale 条件。

## 7. 给 GPT 的接手提示词（可直接复制）

```text
你接手一个本科毕业设计项目，工作目录 D:\wood（Windows，PowerShell；Python 为 D:\wood\_venv\gpu313\Scripts\python.exe）。论文题目《轻量化迁移学习驱动的垃圾投放引导系统研究与实现》，工程型系统论文，服务两类场景：社区投放引导（/community，居民拍照获得四类/细类+投放建议，不确定时提示咨询督导员）和垃圾处理厂分拣线（/dashboard，摄像头+系统+分拣装置；不确定进临时分类区 temp_zone，由人工审核标注，标注只做离线升级样本、不自动训练）。两类共用同一套模型与 /classify，用 scene=community|line 区分。

请先按顺序阅读：D:\wood\docs\63_给GPT的接手文档.md、D:\wood\README.md 第 2 节、D:\wood\docs\59_论文定稿核查报告.md（进度快照/数据口径/清单）、D:\wood\docs\60_双场景与SUS评测.md、D:\wood\docs\61_界面改版记录.md、D:\wood\docs\62_长期访问与分享方案.md。以磁盘文件和产物为准。

当前状态（2026-12-23 终稿；2026-12-26 交接）：
- 终稿 PDF：D:\wood\论文_轻量化迁移学习驱动的垃圾投放引导系统_终稿.pdf，45 页、22,144 字、17 表、13 图；docx 同名。
- 论文由 tools/build_thesis.py 生成 docx；Word COM 脚本 D:\wood\.tmp\export_final.ps1 更新目录并导出 PDF；改论文请改 build_thesis.py 后重建，不要直接把 docx 当唯一源。
- 关键数字：训练池 39,147；学生四类 0.9180；级联域内 0.9318（复核 5.8%）；换数据集严格未见 0.9222（复核 1.7%）；FP16 8.07 MB、P50 4.16 ms、P95 9.13 ms；5.4 消融：ST 0.9111/0.9088 vs MT 0.9060/0.9052（低 0.51/0.35 点），双单任务 16.18 MB/7.49 ms vs 多任务 8.07 MB/3.84 ms；新类增量 +1.98 点 < +5 门限，门禁 reject；全量测试 1,053 项通过（pytest_final5.xml，503.2 s，2026-12-23）。
- 72 h 长跑是墙钟 72 h，主机休眠 9.51 h，有效活跃 62.5 h；0 错误/0 重启；VMS 漂移 +0.77 MB；不能写“严格连续 72 h 无中断”。6.4/7.2/图 6-1 已如实披露。SUS 有效问卷为 0，6.6 表 6-5 为“—”，7.2 如实写样本不足。
- 用户已明确要求“暂时搁置 SUS 有效问卷和严格连续 72 h 跑满”，没有用户新指示不要处理这两项，绝不编造 SUS 均值或长跑结论。
- 系统已实现：双场景前端（识别/审核台/统计/模型四标签，审核队列默认 5 条可展开、按类别筛选带 category_counts、社区移动优先页）、访问口令登录（/login、wood_session 30 天滑动会话、/logout、受保护路由、auth.py）、公开反馈页 /feedback 与登录后 /feedback/list、分享脚本 tools/share_setup.py / start_shared.py。详细见 docs/62。
- 仍需外部条件：永久固定公网 HTTPS 入口尚未配置，需要用户提供 Cloudflare 托管域名并 cloudflared tunnel login，或 VPS/Tailscale；trycloudflare quick tunnel 不可作为长期入口。不要声称已永久上线。

必须遵守：
1) 不编造数据/引用/测试；所有数字核对对应 artifacts；旧重模型 0.9864/97.73%/72.77% 和 800 子集 0.9725 只作历史参照，不能当最终指标，也不能与 8.07 MB 混写。
2) 未完成项：真实分拣硬件联调、真实新类样本（灯管/陶瓷/大骨头）、ResNet50/λ 消融、细类跨域、正式查重、SUS 数据；不要在正文隐瞒或删除 7.2 的限制。
3) 改 UI 前看 tests/app4/test_web2_dashboard.py：页面只能有 1 个 <style> 和 1 个 <script>、零外部链接、保留所有关键 id；build_pages 要求 dashboard 中 href="/" 恰 1 次；JS 必须通过 node --check。
4) 改测试数/文字后同步 build_thesis.py 6.3 文本、tools/terminology_check.py 的 KEY_NUMBERS、docs/59、README，并重跑 terminology_check。
5) 重建导出前关闭 WINWORD；终稿从 rebuild 后的草稿复制并导出；最终核对 PDF 的页数、字数、图号与关键数字。
6) 当前工作区有大量未提交修改/未跟踪产物；不要 revert 用户或前序工作，不要提交敏感文件（configs/share.local.json、artifacts/auth/、artifacts/feedback/、artifacts/share/ 已在 .gitignore）。不要公开泄露访问口令。
7) 不要更改/重启与你任务无关的服务；保持回答简洁、先说明将做什么，再动手，最后报告已验证事实与未验证事项。

你的第一项工作：先不要修改任何文件；阅读上述文档和最终 PDF/关键产物，给出 10 行以内的现状复述、你确认的下一步优先事项（若用户已给任务则以用户任务为准）以及可能的风险。然后等待/按用户当前请求执行。如果用户未指定新任务，默认选择：核对终稿一致性与可复现性、整理导师反馈后的论文修订、或在不触碰已搁置项的前提下改进小问题；不要自行编数据。
```

---

**交接文档结束。** 需要快速确认的关键路径：`docs/63`（本文件）→ `docs/59` → `README.md` → 终稿 PDF → `tools/build_thesis.py` → `tests/app4/`。
