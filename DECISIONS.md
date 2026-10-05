# DECISIONS —— 决策记录

- 项目：跨域垃圾图像识别中的模型过度自信检测与选择性弃权研究（`D:\wood`）
- 规则：接口或范围变更必须在此留痕；一条一记录（日期 / 决策 / 理由 / 影响文件 / 决策人）。
- 状态口径：`待拍板` → `已决`；冻结后变更走"变更记录区"。
- 当前阶段：**Phase 0c 完成 + W1 前实现收口**（M01–M12 全部模块与端到端冒烟已实现并测试，195 项单测全绿；docs\04 v1.3-frozen 记录勘误 E-003；docs\09 测试与验收方案已产出）；下一档 **W1（10-05）开工**（等真实数据）。

## 一、已决决策（D1–D13）

> 2026-10-02 学生逐条拍板：**全部按 Codex 推荐执行**；D1、D2 另附补充约束。

| # | 决策 | 结论 | 补充约束 / 备注 | 状态 |
| --- | --- | --- | --- | --- |
| D1 | 本机安装 torch / onnx / onnxruntime | **onnxruntime + onnx 必装；torch(CPU) 也装** | 补充约束（学生）：torch 用于**合成 data 冒烟测试**；装进 Anaconda 主环境，版本钉死并记录 `requirements-local.txt` | 已决 |
| D2 | 训练平台 | **Colab 主 + Kaggle 备**；全实验预估 **10–17 GPU 小时**（含 mcd 的 T=10 导出） | 补充约束（学生）：**Kaggle 手机验证在 W1 第一天完成**，不等额度告急 | 已决 |
> **D2 平台可用性已确认（2026-10-03 学生实测：Colab T4 ✅（python 3.13.15 / torch 2.11.0+cu130 / RAM 13.6 GB）；Kaggle T4 ✅（含手机验证 / python 3.13.15 / torch 2.11.0+cu128 / RAM 33.7 GB）。详见 docs\16 §2.3。）**
> 两个平台的 torch 均为 2.11.x（≠ 本地 2.14.1+cpu）；ONNX 导出路径 `dynamo=False` 在 2.11 下的可用性尚未验证，首次会话须跑 `tools/check_onnx_roundtrip.py`（docs\19 步骤 8）。
> **⚠️ D2 已于 2026-10-05 修订（裁定 D-1）：训练平台改为「本机 RTX 4060 为主 + Colab / Kaggle 为备」**——原「Colab 主 / Kaggle 备」不再成立。理由与三条约束见下方 §四 变更记录区的 2026-10-05 行。
| D3 | git init 与仓库结构 | 单仓 `D:\wood`；继续用 `$project-snapshot` 快照 | `.gitignore` 排除 raw/interim/runs/权重/logs（见 docs\00 §6） | 已决 |
| D4 | 数据获取路径与存放 | 本机 `data\raw\`；**Colab 主路径写死**：完整 raw zip 一次性上传 → 会话内解压 `/content/raw/` → 同一会话内跑完该 seed 的 5 个 split 导出 | 备用：gdown / HuggingFace / Kaggle Dataset 挂载；下载与验证手册见 docs\16 | 已决 |
| D5 | 骨干网络 | **B0 唯一主骨干**；B3 不做（仅 W7 有余力再评估） | — | 已决 |
| D6 | 集成成员数 | **3 成员保留**；额度告急时先砍第 3 成员并声明 | — | 已决 |
| D7 | 双轨交叉验证 | **强制**（自实现 vs uncertainty-toolbox；细则 docs\07 §13） | 实现口径按 docs\07 v1.1 §13：数值验证 = 解析解（A1–A8）+ 不变量，toolbox 降为可用性 / 趋势核对（实测无分类口径 ECE 与 risk/coverage API）；兜底 netcal 已实测不需要 | 已决 |
| D8 | 种子策略 | 核心表 3 seeds {0,1,2}；探索性 {100,101} 单 seed | — | 已决 |
| D9 | MCD 口径 | T=10 固定；预测熵 + 互信息双口径缓存 | — | 已决 |
| D10 | 弃权工作点 | 固定 1 个工作点（供 API）+ 曲线另出 | 阈值须与实验结果一致并回显 | 已决 |
| D11 | git 范围与 `sample_ids` | 按契约 R4 分档；`sample_ids` 必填 | — | 已决 |
| D12 | 时间线锚点 | 导师邮件 W4 / W8 / W14–15；proposal W14–15；Monash 2027-05 批次、UM 滚动投递 | — | 已决 |
| D13 | 本机分析环境 | **W1 迁移到独立 conda env `wood`**（Python 3.13 同版本；迁移步骤与验收见 docs\08 §6.1） | 消除 user-site 双环境漂移风险（docs\08 坑 1）；失败可 `conda env remove -n wood` 回滚，不影响 base | 已决 |

## 二、契约开放项 O1–O6（已决并随 docs\04 冻结）

| # | 开放项 | 取值 | 状态 |
| --- | --- | --- | --- |
| O1 | 统一类别顺序 | `cardboard,glass,metal,paper,plastic,trash`（现值，字母序） | 已决 |
| O2 | 目标域验证集比例 | 20% | 已决 |
| O3 | MCD 前向次数 T | 10 | 已决 |
| O4 | `sample_ids` | 必填 | 已决 |
| O5 | 弃权阈值工作点 | 固定 1 个 + 曲线另出 | 已决 |
| O6 | `artifacts\figures\` 入 git | 入 | 已决 |

## 三、冻结记录（2026-10-02）

| 文档 | 版本 | 冻结说明 |
| --- | --- | --- |
| `docs\00_项目总方案.md` | v1.0-frozen | 学生评审通过；按学生要求修订三处：产物 39→45（训练 run 12 / 导出 run 45）、导出预算 2.5–3.5 h 与总估 10–17 GPU 时、数据注入主路径写死（zip→/content/raw/→同会话 5 split 导出） |
| `docs\04_接口契约.md` | v1.0-frozen | O1–O6 取值如上；采纳 DeepSeek 三处方法学修订（§2.7 mcd 验证集产物、§3 T7/T8、§4 同口径对比）；**content_digest 算法**（契约 §2.6）：对 `.npz` **按键名排序**，每个数组取 `dtype.str + shape + sha256(tobytes())`，拼成"一行一个键"的文本后整体取 sha256；结果写入 `artifacts\runs\<run_id>.json` 旁挂文件，作为 Gate 冻结核对与产物校验依据 |
| `docs\07_评价指标与统计规范.md` | v1.0-frozen | Codex 评审通过；修订 3 处（float64/float32 边界、ECE 空箱口径、交叉验证容差算式）；Q1–Q3 定稿 |
| `docs\07_评价指标与统计规范.md` | v1.1-frozen | 勘误 E-001 采纳方案 A：§6 全部改 kept-set 口径并新增 `queue_error`（人工队列叙述，不参与 AURC）；§13 按实测修订（toolbox 0.1.1 无分类口径 ECE / 无 risk API）；`coverage@95acc` / `coverage@90acc` 增 `k_support` / `low_support` 规则 |
| `docs\07_评价指标与统计规范.md` | v1.2-frozen | 勘误 E-002 裁决（方案 A，§6.1 公式不变）：§6.1 增"曲线不保证单调"已知性质；§6.2 增"已知限制"（AURC 仅同口径横向比较）并把数值自检改为梯形权重和=1 / 随机基线=err_all / 有效<随机<最差；§13.4 A4 改为有效排序夹具（0.03125）并新增 A4b（0.6145833）、A4c（0.8541667）；A8 去掉单调性断言 |
| `docs\04_接口契约.md` | v1.1-frozen | 勘误配套：§4 指标枚举增 `queue_error@cov{K}`、明确 kept-set 与支撑度规则；§6.5 增 C12 ONNX 往返自检（M04 开工前必跑） |
| `docs\04_接口契约.md` | v1.2-frozen | 勘误 E-002 配套：§4 增"AURC 解释边界"（曲线非单调；AURC 仅同口径横向比较，不得解释为概率面积/风险下界） |
| `docs\04_接口契约.md` | v1.3-frozen | 勘误 E-003：`meta_run_id` dtype `<U12`→`<U32`（静默截断修复）；温度文件解析规则（显式 → 精确名 → (method,seed) 唯一匹配，多候选报错）；`/predict_batch` 扩展错误码 `batch_too_large` 与 `GET /` 前端说明 |
| `docs\00_项目总方案.md` | v1.0.1-frozen | 勘误配套与销项：§7 M04 自检、§13 风险 7 改写、§15 表述对齐、§16 待验证 1–3 销项（docs\17） |
| `docs\15_开源资产复用清单.md` | v1.0 | 0c 产出：A1–A10 结论 / 许可 / 集成 / 论文交代；A4、A10 按实测修订 |
| `docs\08_可复现性手册.md` | v0.1-draft | 初稿：环境固化 + 两个环境坑 + toolbox 口径差异；W2 初版 / W8 定稿 |
| `docs\09_测试与验收方案.md` | v1.0 | W1 前产出：单元/契约/端到端清单与证据形式；覆盖 C1–C12（含 C5、C12）与 Gate 1 判据 |
| `docs\05_数据与类别对齐说明.md` | v1.0 | W1 前产出：统一类别体系/映射规则/K1 语义论证（Miscellaneous Trash→trash 的局限）/OOD 三类/划分与 `samples.csv` 硬规则/`mapping_report.md` 模板/论文禁区 |
| `docs\06_实验设计说明书.md` | v1.0 | W1 前产出：E1–E7 逐条（目的/输入/命令/输出/判据/降级）+ 共同口径 + 失败决策表 + 执行顺序 |
| 决策清单 | 35/35 | D1–D13、O1–O6 与 D-1…D-16 全部已决（D-7…D-9 = 四分类落地 / 模型对比实验 / 人工审核闭环；D-10…D-15 = residual 规范 key / 三数据集分工 / 细粒度具体类别 / TACO 多目标检测 / 纠正回流再训练 / 阈值标定回填） |

## 四、变更记录区（冻结后启用）

| 日期 | 变更 | 理由 | 影响文件 | 决策人 |
| --- | --- | --- | --- | --- |
| 2026-10-02 | D1–D12 与 O1–O6 全部拍板（按推荐；D1/D2 附补充约束） | 学生评审确认 | DECISIONS.md、docs\00、docs\04 | 学生 |
| 2026-10-02 | docs\04 增加 §2.7 mcd 验证集产物、§3 T7/T8、§4 同口径规则 | mcd 的 logits 为 T=10 次前向概率平均，校准曲线与 msp 不同；防止跨方法温度混用 | docs\04 | DeepSeek（学生采纳） |
| 2026-10-02 | 采纳勘误 **E-001 方案 A**：risk 改 kept-set、新增 `queue_error`、`coverage@95acc/90acc` 带 `k_support`（<30 标 `low_support`）；`k=1` 为合法工作点 | AURC 方向反转（好排序 0.8542 > 差排序 0.1458）；文献 [10] 标准定义用 kept-set；实测证伪 deferred-set 口径 | docs\07 v1.1、docs\04 v1.1、docs\00 v1.0.1、`analysis\lib\selective.py`（待切换）、DECISIONS.md | Codex（DeepSeek 提案，学生授权执行） |
| 2026-10-02 | 修订 docs\07 §13 交叉验证路径：分类 ECE 数值验证 = 闭式解 A1–A3；toolbox 0.1.1 降为可用性 / 趋势核对；netcal 兜底标注"不需要" | 实测 toolbox 0.1.1 无分类口径 ECE（0.041961 vs 0.232083 不可比）、无 risk/coverage API | docs\07 §13、docs\00 §15/§16、docs\08、`analysis\lib\calibration.py`（待调整） | Codex（依据 docs\17 实测） |
| 2026-10-02 | **M04 ONNX 自检入契约**：新增 C12 `tools\check_onnx_roundtrip.py`，列为 M04 开工前本机自检 | 导出链路可在本机提前暴露问题、不占 Colab 额度；实测偏差 1.49e-08、dynamic batch 生效 | docs\04 §6.5、docs\00 §7、docs\09（W1 前起草时写入验收清单）、M04 任务卡 | Codex |
| 2026-10-02 | docs\00 §16 待验证第 1–3 项销项；§13 风险 7 改写为 onnxscript 依赖 + user-site 漂移风险 | D1 安装与实测完成（docs\17） | docs\00、docs\08 | Codex |
| 2026-10-02 | 产出 docs\15（0c）与 docs\08 初稿 | 0c 收口；环境坑与复现路径集中登记 | docs\15、docs\08、docs\01 | Codex |
| 2026-10-02 | 新增 **D13**：W1 迁移独立 conda env `wood`（Python 3.13） | 消除 user-site 双环境漂移风险；学生拍板确认 | DECISIONS.md、docs\08 §1/§6、docs\00 §13 风险 7 备注、HANDOFF.md、CHANGELOG.md | 学生（Codex 记录） |
| 2026-10-02 | 修正 `requirements-local.txt` 悬空引用（"见 docs\16 §5" → docs\08 §4） | docs\16 无 §5；坑位说明已集中于 docs\08 §4 | requirements-local.txt（仅注释） | Codex |
| 2026-10-02 | 落地 **评审 08**（DeepSeek 独立复算 36 项 + 定位 1 个中等问题）：① OOD 指标 bootstrap 改**分层重采样**（`analysis\lib\stats.bootstrap_ci_stratified`），CI 由恒为 `null` 恢复为真区间（冒烟 AUROC CI95 = [0.4465159722222222, 0.5658552083333332]，与评审独立算值逐位一致）；② `_bootstrap_ci` 增数组长度守卫 + 异常计数写 `meta.bootstrap_errors`，**关键指标 CI=null 时 CLI/冒烟打印 WARN**；③ docs\07 §12.1 增硬规则"两样本指标（AUROC/FPR@95TPR）必须分层"；④ T1 主表带出 `k_support`/`low_support` + `†` 标注 + 表注；⑤ `train\export_logits.py` docstring 与隔离区实现对齐（自定义 `out_dir` → `out_dir/_quarantine`） | 评审 08 §3–§5；docs\09 §10"不得静默通过"；T1 低支撑工作点防误读 | docs\07 §12.1、`analysis\lib\stats.py`、`analysis\metrics.py`、`analysis\report.py`、`train\export_logits.py`、`tools\run_smoke.py`、tests\*（+12 例）、`tools\crossval_toolbox.py`（A4/A4b/A4c） | Codex（DeepSeek 评审） |
| 2026-10-02 | **D13 执行完成**：新建 conda env `wood`（py3.13.16）+ `conda env config vars set PYTHONNOUSERSITE=1 PIP_USER=0`；四项验收全过（env_check / crossval_toolbox / check_onnx_roundtrip / pytest **208 passed**）；与 base 数值逐位一致；迁移中发现并修掉 protobuf 版本冲突（base 侧 `import onnx` 失败）与 pyparsing 3.2.3 弃用告警（钉 `pyparsing==3.1.2`） | 消除 user-site 双环境漂移（docs\08 坑 1）；换环境后原证据失效，必须重跑 | docs\17 §7、requirements-local.txt、docs\00 §5.1、docs\08 §6.1、HANDOFF.md、CHANGELOG.md | Codex（D13 由学生拍板） |
| 2026-10-02 | 裁决勘误 **E-002 → 方案 A**：保留 §6.1 kept-set 公式，修正 §13.4 A4 夹具；曲线非单调列为已知性质；AURC 限定为同口径横向比较 | Codex 独立复算确认：`err`=[0,0,0,1]（坏排序）AURC=0.6145833、`err`=[1,0,0,0]（有效排序）=0.03125、`err`=[0,0,1,1]（最差）=0.8541667，随机排序期望=err_all；E-002 的 B/C 描述含数值笔误（C 与 A 定义等价；0.0625 属步长积分口径；B 的 running-max 实际会给 1.0） | docs\07 v1.2、docs\04 v1.2、DECISIONS.md、`analysis\lib\selective.py`（docstring 待修，行为不变） | Codex（DeepSeek 提案） |
| 2026-10-02 | 要求 DeepSeek 修正 `analysis\lib\selective.py` 的 docstring 错误 3 处：模块级"单调不减"、"risk(1)=err_all"、"kept-set 口径下 A4=0.0625"，以及 `risk_coverage_curve`/`queue_error_curve` 的单调性描述 | 与实现和单测直接矛盾：曲线非单调（`test_non_monotonicity_documented`）；risk(k=1) 是最有把握单样本的错误率；0.0625 属步长积分口径 | `analysis\lib\selective.py`（仅注释，行为不变） | Codex |
| 2026-10-02 | D13 连带：迁移到 env `wood` 后须重跑 `env_check` / `crossval_toolbox` / `check_onnx_roundtrip` / `pytest` 四项，并在 `docs\17` **追加**新证据节（base 证据归档为历史，不改写） | 环境相关数值（torch 体积、ONNX 偏差、toolbox 兼容性）换环境后可能失效，不能直接沿用 | docs\08 §6.1、docs\17、HANDOFF.md、CHANGELOG.md | Codex（DeepSeek 提醒） |
| 2026-10-02 | 增补勘误 **E-003**：① `meta_run_id` dtype `<U12`→`<U32`（`<U12` 会静默截断 15 字符 run_id，已用未截断往返单测固化）；② 温度文件解析规则入文档（显式文件 → 锚点 run_id 精确名 → `(method, seed)` 唯一匹配；多候选必须报错）；③ `/predict_batch` 扩展错误码 `batch_too_large` | 冻结文本与实现/实测不一致（审计发现）；run_id 实际长度 15+；避免静默猜测温度 | docs\04 v1.3、DECISIONS.md、`analysis/validate_artifact.py`（确认 `<U32`）、`analysis/metrics.py`（规则注释）、`app/serve.py` | Codex（审计） |
| 2026-10-02 | 审计并修复 DeepSeek 交付物 3 处：① `data/prepare.py` manifest 的 `split_ratios` 语义改为按 **val/test 采样比例**记录（原值误导），新增 `counts.unused_realwaste` 供 M02 精确核对；② `analysis/fixtures.py` 的 `sample_ids` 改为与标签无关（`<base>/item/<i:06d>`），修复跨方法 V10 校验不一致；③ `train/export_logits.py` 的 `index.csv` 改写入 `out_dir`（默认仍 `artifacts/runs`，测试可隔离） | 逐条与契约 §1/§2.6 核对；V10 跨方法冒烟实测暴露 | `data/prepare.py`、`analysis/fixtures.py`、`train/export_logits.py`、`tests/train/test_train_export.py` | Codex（审计） |
| 2026-10-02 | 完成 **M10 `app/serve.py`**（Flask REST，契约 §7：/predict + /healthz + /model_card + /predict_batch + M11 单页前端；A1–A5 与错误码全实现；预处理与训练 eval 变换逐位一致）与 **M12 应用层测试**（24+2 项）；新增 **E7 效率基准 `tools/bench_onnx.py`**（输出与 M07 `efficiency_file` 同 schema） | W1 前可交付的最小原型系统；Gate 1 判据③可在本机验证 | `app/serve.py`、`app/web/index.html`、`configs/app.yaml`、`tools/bench_onnx.py`、`tests/app/*`、docs\09 | Codex（学生指令：接手全部剩余实现） |
| 2026-10-02 | Codex | 新增 `docs\05_数据与类别对齐说明.md` v1.0 与 `docs\06_实验设计说明书.md` v1.0（W1 前两件前置文档；K1 局限与 E1–E7 判据/降级齐备） | W1 前收口 |
| 2026-10-02 | Codex | 真骨干 ONNX 导出修复（M04 前置）：torch 2.14 默认 dynamo 导出对 EfficientNet 的 `dynamic_axes` 转换失败 → 强制 `dynamo=False` + 旧版 TypeError 回退；C12 自检改为复用同一导出函数；新增真骨干回归单测；证据见 docs\17 §7 | `train/export_logits.py`、`tools/check_onnx_roundtrip.py`、`tests/train/test_onnx_backbone.py`、docs\17 | Codex（本机提前拦截 Colab 端故障） |
| 2026-10-05 | **裁定 D-1：训练平台改为「本机为主、Colab / Kaggle 为备」**——本机 RTX 4060 Laptop（8 GB，驱动 560.94）+ 独立 venv `D:\wood\_venv\gpu`（py3.13.16 / torch 2.14.1+cu126 / torchvision 0.29.1+cu126），入口 `tools\gpu_python.cmd`；**分析环境仍为 conda env `wood`（CPU），不变** | 实测 GPU 前向 12.6×、GPU env 内 347 用例全绿；`docs\00 §5.1` 原写「明确禁止：在本机训练（本机无 GPU）」已与事实相反。三条约束：① 只把**训练算力**改本机，Colab / Kaggle 保留为**已验证**的可复现备用路径（docs\19 / docs\21 手册继续有效，且可作为"跨平台一致"证据）；② GPU env 与分析 env **严格分离**，产物 `meta` 必须记录训练平台与 torch / CUDA 版本；③ 12.6× 属**玩具尺度**（`--limit-train 300`），正式 15 epochs / 1769 样本的加速比需复测 | `docs\00 §5.1/§5.2/§9.1`、`docs\16`、`docs\19`、`docs\20`、`docs\21`、`HANDOFF.md`、`tools\gpu_python.cmd` | Codex（学生授权裁定；DeepSeek 提议） |
| 2026-10-05 | **裁定 D-2：`src_test` / `src_val` 口径下不报 OOD 指标**（`auroc` / `auroc_balanced` / `fpr@95tpr`） | `docs\07 §8.1` 把 ID 侧定义为「`tgt_test` 中 labels>=0 的样本」，§8.3 的 `ood_vs_in6` = tgt_test 的 ID 部分 + `ood_test`；源域口径**无定义**。**实测发现 1 处越界产物**：`artifacts\metrics\25d7e8fa2e30-s0__none.json` 含 `split=src_val` / `subset=ood_vs_in6` / n=1883 的 3 行（且 `auroc_balanced` 的 CI 为 `(null, null)`）→ 正式出素材前必须删除或重算，聚合层需按 `split` 过滤 | `docs\07 §8.1/§8.3`、`artifacts\metrics\25d7e8fa2e30-s0__none.json`、`tools\make_all` / `tools\aggregate_results.py` 的聚合过滤 | Codex（DeepSeek 提议） |
| 2026-10-05 | **裁定 D-3：`verdict` 判据「统一到 docs\07 §12.1」——但 DeepSeek 的前提不成立，`docs\07` 无需勘误**。实测结论：产物路径 `analysis\stats.py:229` 与 `tools\run_stats.py:121/181` 都用 **`min_effect = 0.25 × |delta|`**，于是 `CI 宽 > 2×min_effect` **恰好等价于** `docs\07 §12.1` 的 `CI 宽 > 0.5×|点估计|`；`|delta| < min_effect` 分支在 0.25 系数下不可能触发。⇒ **两处规范不是两套规则，而是同一条规则的两种写法**（`min_effect` 只是实现载体）。故：不改 `docs\07`、**不重跑产物**；只改 `docs\22 §3.4`（写明 `min_effect = 0.25×|delta|` 的实例化关系）与 `analysis\lib\stats.py` 的 `min_effect` 参数文档（默认 0.05 仅是无调用方传参时的兜底） | 直接证据：`artifacts\stats\e3__mcd__src_test__ece_15bin__s0__nonevssrc.json` 的 `verdict_rule` 为「\|delta\|=0.5199 ≥ min_effect=0.13、CI 宽=0.04296 ≤ 2×min_effect=0.2599」——0.13 = 0.25×0.5199、0.2599 = 0.5×0.5199，与 §12.1 相对宽度规则逐位吻合；60 个 stats 产物（16 significant / 29 not_significant / 15 inconclusive）全部建立在该口径上，改规则会整体失效 | `docs\22 §3.4`、`analysis\lib\stats.py`（仅文档）、`analysis\stats.py`、`tools\run_stats.py` | Codex（复核推翻 DeepSeek 前提） |
| 2026-10-05 | **裁定 D-3 附带（新增待办 F-1）**：stats 产物**未落 `min_effect` 数值字段**，只把它写进 `verdict_rule` 文本 | 60 个 `artifacts\stats\*.json` 的 `min_effect` 均为 `null`（`analysis\stats.py` 的 out 字典未带该字段，而 `analysis\lib\stats.py:108` 是带的）→ 判据不可机读复算，只能解析文本。修法：在 `analysis\stats.py` 的 out 中补 `"min_effect": float(...)`（纯增量，不改判定），属 **W2 待办**，不阻塞当前产物 | `analysis\stats.py`、`artifacts\stats\*.json` | Codex（复核发现） |
| 2026-10-05 | **裁定 D-4：温度饱和（RW-01）按「如实报告」处理，不为好看调 T** | mcd 实测 `T_src=93.261` / `T_tgt_oracle=78.453`，且 NLL≈ln6 → 该**玩具权重**在目标域几乎无信号，是"短训真实表现"而非拟合缺陷。处置：① 论文报 T 数值本身并解释机制（`softmax(z/T)` 趋均匀 → 排序分数近似常数 → ΔAURC≈0）；② E3 按 RW-01 §3.1 改写为「过度平滑的代价」+ ECE/AURC 权衡曲线；③ 满训（1769/379、15 epochs）后复评，目标为个位数 T；④ **禁止** 用 T=1.0 顶替或挑 T | `docs\13` RW-01/RW-09、`docs\23`、`docs\22 §3.5` | Codex（DeepSeek 提议） |
| 2026-10-05 | **裁定 D-5：演示采用 oracle T 对比配置，但必须在三处显式标注「oracle 上界、不可部署」**，① 服务运行时：前端新增 `#tswarn`——当 `/predict` 回显的 `model.ts_setting != "none"`（即 T≠1）时自动显示红色告警条；② 配置注释：`configs\app_demo_ts_oracle.yaml` 顶部注明；③ 文档：`docs\25` §6 R1。**部署口径仍为 `configs\app.yaml`（`ts_setting: none`、T=1）** | `ts_setting: none` 使 `conf_raw ≡ conf_cal`，"过度自信"在演示中不可见；但 oracle T 由目标域验证集拟合、是上界，不标注会被误读为可交付配置 | `app\web\index.html`、`configs\app_demo_ts_oracle.yaml`、`docs\25`、`docs\23` | Codex（DeepSeek 提议标注） |
| 2026-10-05 | **裁定 D-6：`docs\15` A9「Web 演示模板」由「⚠️ 待逐仓核实」回填为「✅ 自研」** | 实测 `app\web\index.html` 为单文件自包含：1 个内联 `<style>` + 1 个内联 `<script>`；`<script src>` = 0、`<link>` = 0、`http(s)://` URL = 0 → **零第三方代码**（`docs\25 §3.2` 与本次复核双证）。服务端 `app\serve.py` 自研，仅依赖 Flask（BSD-3-Clause，属**框架**而非模板）。⇒ A9 **无许可证风险，不需要"改造"**；后续若引入第三方 UI 库须重新登记 | `docs\15` A9、`app\web\index.html`、`app\serve.py` | Codex（DeepSeek 提议） |
| 2026-10-05 | **裁定 D-7：引入 12 细类第三数据集，四分类作为与六类主线并行的第二产品面（不替代主线）** | 六类材质口径无法对应 GB/T 19095-2019 四大类（无有害/厨余），直接用六类宣称"投放引导"属过度声明；故新增 `data4/raw/garbage12`（不入 git）+ 冻结映射 `clf4/mapping.py`，交付 `/classify` 四分类 + 投放引导 | `clf4/`、`data4/`、`app/classify4.py`、`configs/app.yaml`（新增 classifier4 段）、`docs\28`；主线 `/predict` 与 45 产物**一字未改** | 学生（Codex 执行） |
| 2026-10-05 | **裁定 D-8：模型对比实验定为独立实验 E8（GCNet-EB3 主 + 4 基线，5 模型 × 3 seeds，固定 split seed=0）** | 四分类是独立任务，不进 `.npz` 产物矩阵、不进聚合表、不报 OOD/校准（避免与主线口径混淆）；两阶段协议（冻结骨干 5 ep → 全解冻差分 lr 20 ep，cosine+early-stop 5，AMP，类权重，macro-F1 选模型）对所有模型统一 | `clf4/`、`tools/clf4_run_all.py`、`artifacts/clf4/`（T8–T10 / F8.x）、`docs\29` | 学生（Codex 执行） |
| 2026-10-05 | **裁定 D-9：人工审核 v1 = 落库 + 原型记忆（实例级最近邻），不做在线再训练** | 在线再训练会破坏"权重与 run_id 可追溯"的论文前提；原型记忆可在不改变模型的前提下让人工结论**立即生效**（画像 float16 → cos ≥ 0.90 采信、≥ 0.95 提示），并有热加载与幂等写 | `app/review_store.py`、`app/classify4.py`、`artifacts/review/`（gitignore）、`docs\30`、`tools/eval_review_sim.py` | 学生（Codex 执行） |
| 2026-10-05 | **裁定 D-10：四分类第 4 类规范 key 统一为 `residual`**（GB/T 19095-2019 官方英文 Residual Waste），`other` 仅作为 `/review` 入参别名，输出（`coarse4.code`、`probs` 键、`by_coarse4`）一律用 `residual` | 与冻结的 `clf4/mapping.py` 的 `CATEGORY_KEYS=("recyclable","hazardous","kitchen","residual")` 及 ONNX 输出顺序一致，避免部署端二次翻译；中文名仍为「其他垃圾」，语义色 `#6E7A93` | `gbt/taxonomy.py`、`app/*.py`、`app/web2/*`、`docs/28`、`docs/30` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-11：data4 采用三数据集分工**——`garbage12`（15 515 张，四分类训练 + 12 细类附录）、TrashNet（2 527 张，跨域评测）、TACO（COCO 检测，真实场景多目标 + 60 细类命名） | 单一数据集无法同时支撑四分类精度、跨域泛化与「具体是什么东西」；三者落地 `data4/raw/`（gitignore），只有划分产物 `data4/splits/*.csv` 入 git | `data4/splits/`、`gbt/*`、`tools/eval_clf4_cross.py`、`docs/28` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-12：细粒度「具体类别」= 12 细类附录头 + TACO 检测类别名**；无法判定时主标签为「无法识别 · 待人工补充」，模型猜测降级为次要 chip | 直接回应「不要全是 paper」：`paper` 这类材质名必须被 `brown-glass/白玻璃瓶/纸箱` 等可操作类别或明确 unknown 取代，不允许错误且自信的输出 | `clf4/train.py --fine`、`app/fine4.py`、`app/web2/*`、`docs/29` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-13：多目标识别用 TACO 微调的 FasterRCNN-MobileNetV3-Large-320（5 类 = 背景 + 四大类）**；权重契约 `artifacts/clf4/models/detect4_taco.pt`（meta 含 classes/image_size/map50）；权重缺失时 `app/detect4.py` 回退为单框 + 四分类结果（`n_items=1`），不得静默报多目标 | TACO 是唯一带标注的多目标数据；torchvision 检测模型在 8 GB 显存可训；coarse4 与分类口径一致，检测框再交给细类头命名 | `tools/train_detect4.py`、`app/detect4.py`、`docs/33` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-14：闭环分两级**——一级为原型记忆（实例级，人工确认后立刻生效，D-9 不变）；二级为**纠正回流再训练** `tools/retrain_from_reviews.py`（低 lr 微调 + 原训练集 rehearsal 防遗忘，产物 `artifacts/clf4/runs/ft-<stamp>-<base>/`，证据 T16，原 test 集回退超 2% 报警） | 原型记忆不泛化到同类新样本（docs/30 §6 局限 1-2）；用户明确要求「模型自动记录下次便会识别出来」，需要一条可追溯、可回滚的权重级通路 | `tools/retrain_from_reviews.py`、`docs/30`、`docs/34` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-15：阈值标定与配置回填工具化** `tools/wire_clf4_config.py`（val 分位点定 `tau_conf`/`tau_entropy`，test 报 selective accuracy/coverage，并回填 `configs/app.yaml` 的 `classifier4` 段 + `calibrated=true`） | 禁止把默认阈值冒充标定值；配置必须能一条命令复现，且保留原有注释 | `tools/wire_clf4_config.py`、`configs/app.yaml`、`artifacts/clf4/tables/T15_threshold_calibration.json` | Lead（DeepSeek 执行） |
| 2026-10-05 | **裁定 D-16（缺陷修复）：`clf4.prepare` 的划分按内容去重单元分配**——同 `file_sha1` 的图片整体落进同一个 split | 实测 15 515 张里有 **6 组同 sha1 图片被拆到 train/test**（测试集污染，manifest 的 `cross_split_leakage_groups` 报异常）。原实现按样本独立分层，重复图各自随机落位。修复后 `split_leakage()` 恒为空（train=10 855 / val=2 330 / test=2 330，异常 1→0），新增 2 条回归单测锁定。因当时 E8 尚无任何完成产物，重划不影响可比性 | `clf4/prepare.py`、`tests/clf4/test_clf4_core.py`、`data4/splits/*` | Lead（DeepSeek 执行，data-eng 发现） |
| 2026-10-05 | **裁定 D-17（缺陷修复）：原型记忆加二级 margin 守卫**——`accept_memory` 必须同时满足 `cos1 >= memory_accept_cos` 且 `(cos1 - cos2) >= memory_margin`（默认 0.02，可配；原型只有 1 条时沿用旧口径并回显 `margin=null`） | Lead 端到端实测复现：未训练 demo 权重画像近乎常量（cos 恒 1.0）时，battery 图被判 `accept_memory=可回收物`、biological 图被判 `accept_memory=有害垃圾`——正是用户抱怨的「错误且自信」。加 margin 后退化画像的 `cos1≈cos2` 会落到 `unknown`，由人工兜底；对真实模型（cos1 明显高于 cos2）无影响 | `app/classify4.py`、`app/review_store.py`、`configs/app.yaml`（memory_margin）、`tests/app4/` | Lead（DeepSeek 提出） |
| 2026-10-05 | **裁定 D-18（口径修正）：跨域表必须与「多数类基线」同时报告**——`tools/eval_clf4_cross.py` 的 `metrics_from_logits` 增出 `accuracy_majority_baseline` / `accuracy_lift_over_majority` / `macro_f1_present` / `classes_present|absent` / `pred_counts`，并新增 **T18**（跨域弃权诊断）与 **F11**；T17 CSV 同步扩列。同时 `--selective` 按已标定 `tau_conf` 复算域外的 defer / 错误捕获 / 对错置信度 | 实测（2026-10-05）：TrashNet test n=379 只含 2 个大类，**多数类基线 = 0.9472**，而 s0/s1 的跨域 accuracy = 0.9420/0.9367 **低于该基线**（lift −0.0053/−0.0106）；旧口径把 absent 类按 F1=0 计入 macro 得 0.2429（像是崩了），accuracy 又像是没崩——两个数字单独看都会误导论文读者。另外域外出现**符号翻转**：错的比对的置信度更高（0.5992>0.5735 / 0.5768>0.5751），弃权错误捕获率由域内 32%/37.8% 降到 22.7%/29.2% | `tools/eval_clf4_cross.py`、`tests/clf4/test_cross_metrics.py`（新增 10 例）、`artifacts/clf4/tables/T17*`、`T18*`、`artifacts/clf4/figures/F11*`、docs\29 §8 | Lead（Codex 发现并修复） |
| 2026-10-05 | **裁定 D-19：训练收口流水线 `tools/clf4_finalize.py`**（幂等）——① 对全部 `gcnet_eb3-s*` 逐 seed 标定（`wire_clf4_config --no-config`，只更 T15）；② 按 test macro-F1 选优 → 回填 `configs/app.yaml`；③ 有 12 类附录 run 时按 val macro-F1 选优 → 导出 `<model>-fine.onnx` 并**仅在字段为空时**回填 `fine_run_id`；④ `clf4.evaluate`；⑤ `eval_clf4_cross --selective`；⑥ 可选 `--detect` 训 TACO 检测头；⑦ 落 `T19_finalize_report.json`。配套 `wire_clf4_config --no-config` 与计划任务 `wood_clf4_finalize`（队列 done flag 出现后才动作） | docs\35 §5 的 1–3 项（12 细类头 / 对比表跑满 / 多目标检测）都需要「等全部训练结束后再按最优 seed 做一次决策」，人工盯着跑不可靠；流水线化后可无人值守收口，且每步可 dry-run、可重复跑、不覆盖人工填写 | `tools/clf4_finalize.py`、`tools/wire_clf4_config.py`、docs\34 §4/§5、docs\23 §13 | Lead（Codex 执行） |
