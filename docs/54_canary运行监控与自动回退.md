# 54 canary 运行监控与自动回退（v1.0，2026-10-30）

> **口径声明（2026-11-30 起生效）**：本文件的应用场景统一为**垃圾处理厂分拣流水线**，
> 识别不确定的样本进入**临时分类区**、由人工标注后沉淀（不自动训练）。
> 文件中较早段落若出现“社区居民 / 自动学习闭环”等表述，属历史记录，以本条为准。


> 定位：docs/52 自动学习闭环的**上线护栏**补充。离线门禁回答「新模型在固定评测集上是否可用」；
> 本文回答「新模型进入真实请求后，若行为异常，系统如何在不停机的情况下撤回」。
> 论文主题固定为《轻量化迁移学习驱动的垃圾投放引导系统研究与实现》，本文只写系统工程机制，不提出新算法。

## 1. 为什么需要在线护栏

离线门禁只能覆盖固定域：域内 val、严格未见集、新类 holdout。真实流量还会出现：

- 新模型对某类光照/拍摄角度的图像持续弃权；
- 新模型在特定请求上明显变慢或推理超时；
- 版本指针有效，但权重文件损坏或运行时装载失败；
- 自动标注噪声导致「离线指标正常、线上 unknown 率上升」。

因此 canary 不是准确率证明，而是一个**可观测、可回退、可审计**的安全层。准确率仍由离线门禁负责，
在线监控只处理无需真值即可发现的风险：unknown/error 比例和延迟。

## 2. 请求路径

```text
图片字节
  │
  ├─ sha1_16 -> int(sha1[:8], 16) % 1000 -> 桶 b
  │
  ├─ b < canary_share × 1000 且 auto 状态为 ready -> auto 模型
  └─ 其余请求 --------------------------------------> baseline 模型
       │
       └─ 结果 (state, total_ms, error) -> CanaryMonitor
                                              │
                         窗口内两侧均达到 min_samples
                                              │
                      bad_rate / latency_p95 超阈值?
                         │ 否                    │ 是
                         ▼                       ▼
                    继续分流            进程内立即回退
                                      + current.json canary_share=0
                                      + audit/log 记录
```

分流完全由图片 sha1 决定，不随机、不按请求时间变化。同一张图重复上传会稳定落到同一模型，
便于对账和复现。

## 3. 监控指标

`app/canary.py` 为 baseline 与 auto 各保留一个定长滑动窗口。每个完成的请求记录：

| 字段 | 含义 |
| --- | --- |
| `unknown` | `/classify` 最终 `decision.state == "unknown"` |
| `error` | 可在模型归属后观测到的错误（当前为 `inference_timeout`） |
| `latency_ms` | `/classify` 返回的模型耗时 `timing.total_ms`，不含浏览器与网络 |

`bad = unknown or error`。窗口内：

```text
bad_rate = bad / n_window
P95      = 最近秩法：排序后第 ceil(0.95 × n) 个值
```

不使用插值，论文中的数字可由 `canary_monitor.arms.*` 直接复算。

## 4. 阈值与回退

配置位于 `configs/app_lite.yaml` 的 `classifier4.auto_model.monitor`：

| 字段 | 默认 | 含义 |
| --- | --- | --- |
| `enabled` | `true` | 是否启用在线监控 |
| `window` | `200` | 每条臂的滑动窗口请求数 |
| `min_samples` | `30` | 两侧都达到该样本数才判定，避免小样本抖动 |
| `bad_rate_delta_max` | `0.05` | auto 的 unknown/error 比例最多比 baseline 高 5 个点 |
| `latency_p95_ratio_max` | `1.5` | auto P95 不得超过 baseline P95 的 1.5 倍 |
| `latency_p95_floor_ms` | `5.0` | baseline P95 低于 5 ms 时不做比值判定，避免除小数放大噪声 |

触发后执行三步：

1. `auto_state.status = rolled_back`，后续请求立即回到 baseline，无需重启；
2. 原子修改 `current.json`：`canary_share = 0.0`，写入 `rollback.automatic=true`、
   `rollback.reason`、`rollback.at`，重启后仍保持基线；
3. 写 `auto_model_rollback` 日志，包含触发时两侧窗口指标；若指针持久化失败，
   写 `canary_rollback_persist_failed`，但进程内仍保持回退。

不删除任何权重；回退只关闭路由。管理员排查后可人工修改比例或清理指针，再重新走离线门禁。

## 5. 对外可观测字段

`GET /healthz` 与 `GET /classifier_card` 的 `auto_model` 字段包含：

- `status`: `disabled` / `missing` / `corrupt` / `missing_onnx` / `ready` / `rolled_back`；
- `version`、`onnx`、`onnx_path`、`canary_share`、`since`、`previous`；
- `canary_monitor`: `status`、两侧 `n_window/n_total/unknown/errors/bad_rate/p50_ms/p95_ms`、
  触发原因 `rollback.reasons` 与触发时快照；
- 回退后额外字段：`rolled_back_from_share`、`rolled_back_at`、`rollback_reason`。

`/classify` 响应新增 `model_source`：`baseline` 或 `auto:<version>`，并写入请求日志。

## 6. 验证方式

```powershell
$py = "D:\wood\_venv\gpu313\Scripts\python.exe"
& $py -m pytest tests/app4/test_canary_monitor.py tests/app4/test_auto_serve.py -q
```

测试覆盖：

- 最近秩 P95 与非法延迟过滤；
- `min_samples` 未满足时不判定；
- unknown 比例、error 比例、延迟比值三类触发；
- 阈值等号不触发；
- 回退只触发一次，后续请求继续记录但不重复回退；
- 真实 `/classify` 路由下，auto 臂 unknown 突增后：
  `status=rolled_back`、后续图片回落 baseline、`current.json.canary_share=0` 且带自动回退审计。

## 7. 已知限制

1. 没有在线真值，因此监控只能发现「弃权/错误/延迟」异常，不能证明 auto 模型更准；
2. canary 10% 时，auto 臂累计 30 个样本约需 300 次请求，冷启动阶段存在检测延迟；
3. 当前 `error` 只统计推理超时；HTTP 前处理错误（空图、超大图等）与模型无关，不纳入；
4. 滑动窗口会被正常流量稀释，长尾故障可能不触发，必须结合离线 holdout 与人工巡检；
5. 自动回退保证「不再分流到问题版本」，不自动修复模型，也不替管理员选择历史版本。

## 8. 论文写法

本章节适合放在第 5 章「系统实现」的自动学习闭环之后，并在第 6 章补充两类证据：

- **表**：canary 配置与阈值、触发前后两侧窗口指标、持久化字段；
- **图**：一次 simulated canary 异常的时间线（自动臂 unknown 率上升 → 触发 → 回落 baseline）；

表述应写成「实现了运行时可观测与自动回退机制」，不要写成「提出了在线学习算法」。
若尚未完成真实用户流量压测，应如实写「当前以真实模型 + 回放请求验证路由与回退，真实公网流量测试待补」，
不能把 stub/回放结果宣称为生产流量结论。

## 9. 上线证据链审计（补充，2026-10-30）

canary 监控回答「上线后是否异常」，`tools/auto_model_audit.py` 回答「这个版本是怎么上线的」：

```powershell
$py = "D:\wood\_venv\gpu313\Scripts\python.exe"
& $py -m tools.auto_model_audit --out artifacts/clf4/tables/T-A1_auto_model_audit.json
& $py -m tools.auto_model_audit --require-gate-pass   # 非门禁通过时退出 2
```

报告区分三种状态：

| 状态 | 判定 | 论文/发布口径 |
| --- | --- | --- |
| `gate_pass` | `decision.pass=true`，同版本审计含 `swap`，无先前 `reject` | 可称“门禁自动放行” |
| `manual_override` | 同版本先 `reject` 后 `swap`，或 `decision.pass=false` | 只能写“人工放行”，不计入门禁通过率 |
| `pointer_unverified` | 指针存在但找不到同版本 `swap` 审计 | 上线证据不完整，不得写成已验证 |

当前生产版本 `auto_20261029_2333` 的审计状态为 `manual_override`：首轮新类增益 0.27 个点，
低于 5 个点门槛，门禁判为拒绝，随后人工切换并设置 canary 0.1。该事实是系统可追溯性证据，
不能改写成“首轮门禁通过”。产物见 `artifacts/clf4/tables/T-A1_auto_model_audit.json`。

注意策略版本：首轮运行早于当前 `>=0.98` 天花板规则，因此记录值为 `pass=false`；
按当前代码重放同一组指标会通过。T-A1 新增 `gate_review.failed_checks` 与
`gate_review.replay`，并置 `policy_mismatch=true`。重放只解释差异，不改写历史
`reject → swap` 审计链，也不能把人工放行追溯为门禁自动通过。

另：自 10-30 起，`tools/retrain_incremental.py` 在 `current.json` 缺失时会先读取
`configs/app_lite.yaml` 的生产主模型作为门禁对照，而不是按文件名猜到非蒸馏模型；
`run.json.old_onnx_source` 记录对照模型来源，便于复算。
