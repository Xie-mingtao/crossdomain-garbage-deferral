# 60 双场景与 SUS 可用性评测（2026-12-14）

## 1. 应用场景

本系统明确服务两类场景，**共用同一套轻量模型与服务**，差异只在前端交互与异常处置。

### 1.1 社区投放引导

- 使用者：普通居民。
- 入口：`/community`（移动优先单页）。
- 流程：居民对某件垃圾拿不准 → 拍照/选图 → 系统返回四类、细类、置信度与三步投放建议（含桶色）。
- 不确定：页面显示“无法确定”，提示补拍或咨询社区垃圾分类督导员，不显示分拣动作，避免把 temp_zone 误解为投放类别。
- 数据：图片只在本机服务内处理，不上传云端；不要求居民注册。

### 1.2 垃圾处理厂分拣线

- 使用者：分拣线操作员、审核员、管理员。
- 入口：`/dashboard`。
- 流程：垃圾逐份经传送带与摄像头 → 系统判类 → 输出 sort 或 temp_zone → 分拣装置执行。
- 异常：temp_zone 进入临时分类区，人工分拣并在审核台标注；标注结果结构化入库、可导出 CSV，作为后续离线模型升级依据（不自动训练）。
- 统计：审核台与统计区展示复核率、记忆命中率、混淆矩阵与模型卡。

### 1.3 共用部分

- 模型：MobileNetV3-Large 多任务学生（FP16 8.07 MB）+ EfficientNet-B0 复核（FP16 7.72 MB）。
- 接口：`POST /classify`；社区传 `scene=community`，分拣线传 `scene=line`（缺省 line）。
- 响应：`scene.mode` / `scene.audience` 回显模式；社区页只渲染 guidance，分拣线看板渲染 dispatch。
- 部署：CPU、离线、SQLite；社区终端与厂区工控机均可。

## 2. 代码与测试

| 文件 | 作用 |
| --- | --- |
| `app/web2/community.html` | 社区投放页；`?demo=paper` 可自动跑一次演示 |
| `app/serve.py` | `GET /community`；`/classify` 的 scene 参数与 scene 回显 |
| `app/pipeline.py` | 分拣线三态指令（sort/temp_zone），社区页不调用 |
| `tests/app4/test_web2_community.py` | 社区页零外链、调用 `/classify`、展示 guidance、不含 temp_zone |
| `tests/app4/test_dispatch.py` | 三态指令回归 |
| `tests/tools/test_sus.py` | SUS 问卷页、提交端点与评分 |

## 3. SUS 可用性评测

### 3.1 量表

标准 SUS 10 题、5 级李克特（1 非常不同意 – 5 非常同意），奇正偶反，按标准公式折算 0–100。
问卷匿名，记录身份、年龄段、10 题答案与可选意见。

### 3.2 任务

参与者先完成两个任务，再填写：

1. 打开社区页，上传一张垃圾照片，查看分类与投放建议；
2. 打开分拣线看板，查看一次识别结果、分拣指令与审核台/统计区。

### 3.3 运行

```powershell
& "D:\wood\_venv\gpu313\Scripts\python.exe" tools\sus_server.py --port 5196
# 参与者访问 http://<本机局域网IP>:5196/sus
& "D:\wood\_venv\gpu313\Scripts\python.exe" tools\sus_score.py --input artifacts/sus/responses.jsonl
```

当前可访问地址（2026-12-15 10:00）：

- 本机：`http://127.0.0.1:5196/sus`（最可靠，可让 5 位同学在同一台电脑上依次填写）
- 局域网：`http://192.168.1.90:5196/sus`（需管理员放行 5196）
- 公网：此前的 Cloudflare 临时隧道已过期，重新申请 quick tunnel 时返回 429；如需公网请稍后重试
  `cloudflared tunnel --url http://127.0.0.1:5196`，或改用问卷星/腾讯文档收集同一 10 题。

> 公网隧道由 `cloudflared tunnel --url http://127.0.0.1:5196 --no-autoupdate` 启动，地址随进程变化；
> 进程在 `artifacts/sus/cloudflared.log` 中记录。隧道只暴露匿名问卷页，不暴露其他服务。

> 注意：本机网络类别为 **Public**，局域网设备访问 5196 需要管理员放行入站：
> `New-NetFirewallRule -DisplayName "DSH SUS 5196" -Direction Inbound -Protocol TCP -LocalPort 5196 -Action Allow -Profile Public,Private`。
> 若无法放行，可改用问卷星/腾讯文档收集同一 10 题，导出 CSV 后按 `tools/sus_score.py` 的同一公式计算。

### 3.4 结果

截至 2026-12-17 16:15 终稿导出时，问卷已上线并完成公网提交端点自测（正题 5、负题 1 得 100 分，测试数据已清除），
但**有效问卷仍为 0 份**。按用户 2026-12-18 指示，SUS 有效问卷**暂时搁置**，不代填、不催办；
论文 6.6 表 6-5 保持“—”，7.2 如实写“有效样本不足 5 份，不把 pilot 写入结论”；
SUS 未形成可用结果。收到 ≥5 份后运行 `sus_score.py`，
把 `artifacts/sus/summary.json` 的 mean/SD/CI/分身份结果回填论文 6.6 表 6-5。

**口径**：SUS 是主观量表，样本为便利抽样；n<5 只作 pilot，不写成代表性结论。

## 4. 与论文的对应

| 论文章节 | 内容 |
| --- | --- |
| 1.1 / 1.3 | 两类场景与共同约束 |
| 3.1 | 四类角色（居民/操作员/审核员/管理员）与两条流程 |
| 3.4 / 3.5 | 双场景用例图、顶层/一层数据流图 |
| 4.1 / 4.4 / 4.5 | 两个前端、双场景决策、接口 scene 参数 |
| 6.5 | 社区页、分拣线识别、审核台、统计截图 |
| 6.6 | SUS 结果表 6-5 |
