# CHANGELOG

一行一条；谁改了什么、对应哪个 Gate；不改写历史。

| 日期 | 谁 | 变更 | 对应 Gate |
| --- | --- | --- | --- |
| 2026-10-02 | Codex | 新增 `docs\00_项目总方案.md`（v0.9-draft）、`DECISIONS.md`（D1–D12 + O1–O6 待拍板）、`HANDOFF.md`、`CHANGELOG.md` | Phase 0a |
| 2026-10-02 | 学生 | D1–D12 与 O1–O6 全部拍板（按推荐；D1/D2 附补充约束）；确认 docs\00 修订要求 | Phase 0a → 0b |
| 2026-10-02 | DeepSeek | docs\04 v0.9.1（mcd 验证集产物 45、T7/T8、同口径对比）；起草 docs\07 v0.9、docs\16 v1.0 | Phase 0b |
| 2026-10-02 | Codex | docs\00 → v1.0-frozen（三处修订）；docs\04 → v1.0-frozen；docs\07 评审 → v1.0-frozen；新增 docs\01；更新 DECISIONS/HANDOFF | Phase 0b |
| 2026-10-02 | DeepSeek | `docs\04` 修正：§2.7 验证集矩阵补 `mcd`（产物 39→45）、新增 §3 T7/T8（T 按方法拟合、禁止用 `*_test` 拟合）、§4 新增跨方法同口径与温度溯源要求、§2.1 笔误 | Phase 0b（待冻结） |
| 2026-10-02 | DeepSeek | 新增 `docs\07_评价指标与统计规范.md`（v0.9-draft，16 节：分箱/合箱、AURC 唯一化定义、预算弃权口径、OOD 指标、保序性、bootstrap 判据、交叉验证容差、A8 解析解单测） | Phase 0b |
| 2026-10-02 | DeepSeek | 新增 `docs\16_数据获取与平台验证手册.md`（RealWaste 许可=CC BY 4.0 / DOI 10.24432/C5SS4G 已核实；TrashNet 数据源=HuggingFace 镜像；Colab/Kaggle 验证步骤与判定标准） | Phase 0c |
| 2026-10-02 | DeepSeek | 新增 M07/M08/M12 基础实现与夹具：`analysis\lib\{probs,calibration,selective,ood,stats}.py`、`tests\analysis\test_{calibration,selective,ood,stats}.py`、`pytest.ini`。**53 个用例全绿**（含 docs\07 §13.4 A1–A8 解析解） | Phase 0b → W1 前置 |
| 2026-10-02 | DeepSeek | 修复实现缺陷 3 处：`auroc` 正类方向反（完美分离得 0.0）、合箱算法三重缺陷（KeyError／样本塌陷进空箱／永不合并）、`reliability_curve` 分箱长度不匹配 | Phase 0b → W1 前置 |
| 2026-10-02 | DeepSeek | 提交**契约勘误提案 E-001**（`codex-prompts\05_契约勘误提案_E001.md`）：docs\07 §6.1 的 risk 定义在 deferred-set，致 §6.2 的 AURC 方向反转（好排序 AURC=0.8542 > 差排序=0.1458）。待 Codex 评审 | 冻结后变更流程 |
| 2026-10-02 | DeepSeek | 执行 D1：装 `torch 2.14.1+cpu` / `torchvision 0.29.1+cpu` / `onnx 1.23.1` / `onnxruntime 1.30.0` / `onnxscript 0.7.2` / `uncertainty-toolbox 0.1.1`；销掉 docs\00 §16 待验证项 1–3 | Phase 0c → W1 前置 |
| 2026-10-02 | DeepSeek | 新增 `docs\17_环境验证日志.md` + `requirements-local.txt`（环境冻结）；新增 `tools\check_onnx_roundtrip.py`（ONNX 往返自检，偏差 1.49e-08）、`tools\crossval_toolbox.py`、`tools\env_check.py`；产物 `artifacts\reports\crossval_uncertainty_toolbox.md` | Phase 0c → W1 前置 |
| 2026-10-02 | DeepSeek | 发现并记录两项环境隐患：**user-site 双环境**（numpy/matplotlib/pandas/pillow 与 Anaconda 并存）、**ONNX 导出依赖 onnxscript**；另修正 docs\07 §13.1 的 ECE 交叉验证路径不一致（已提交 Codex） | Phase 0c → W1 前置 |
| 2026-10-02 | DeepSeek | 提交第 3 轮指令 `codex-prompts\06_给Codex_第3轮指令.md` | — |
| 2026-10-02 | Codex | 裁决契约勘误 **E-001 → 方案 A**：docs\07 升 v1.1-frozen（§6 kept-set、新增 `queue_error`、`k_support` 规则）；docs\04 升 v1.1-frozen（指标枚举 + C12）；docs\00 升 v1.0.1-frozen；DECISIONS 变更记录已追加 | 冻结后变更流程 |
| 2026-10-02 | Codex | 0c 产出：`docs\15_开源资产复用清单.md` v1.0（A1–A10 结论/许可/集成/论文交代；A4、A10 按实测修订）；新建 `docs\08_可复现性手册.md` v0.1-draft（user-site 双环境、onnxscript、toolbox 口径差异） | Phase 0c |
| 2026-10-02 | Codex | M04 ONNX 自检入契约：docs\04 §6.5 增 C12（`tools\check_onnx_roundtrip.py`，M04 开工前必跑）；docs\00 §16 待验证 1–3 销项、§13 风险 7 改写；docs\01 状态更新 | Phase 0c → W1 前置 |
| 2026-10-02 | 学生 | 拍板 **D13**：W1 迁移独立 conda env `wood`（消除 user-site 漂移风险）；Colab/Kaggle 账号状态由学生验证中（docs\16 §2.3 已留回填位） | Phase 0c → W1 前置 |
| 2026-10-02 | Codex | 落 D13 至 DECISIONS/docs\08 §6.1（含迁移命令与三项验收）/docs\00 风险 7/HANDOFF；docs\16 增 §2.3 账号回填位；修正 `requirements-local.txt` 悬空引用 | Phase 0c → W1 前置 |
| 2026-10-02 | DeepSeek | **M05 交付**：`analysis\validate_artifact.py`（V1–V11 + `content_digest` + CLI，退出码 0/2）、`analysis\fixtures.py`（合成 logits 夹具 + 12 种破坏注入）、`tests\analysis\test_validate_artifact.py`；**全套 86 个用例通过** | W1 关键路径起点 |
| 2026-10-02 | DeepSeek | 落实 E-001 方案 A：`analysis\lib\selective.py` 切 kept-set 口径；新增 `queue_error_curve`/`queue_error_at_coverage`；`coverage_for_accuracy` 输出 `k_support`/`low_support` | 冻结后变更流程 |
| 2026-10-02 | DeepSeek | 提交**契约勘误提案 E-002**（`codex-prompts\07_契约勘误提案_E002_AURC口径.md`）：§6.1 公式=真正的 kept-set，导致(A) 曲线非单调（随机夹具实测下降段）(B) A4 期望值应为 0.6145833 而非 0.03125；0.03125 实际属于 effective 夹具。给出 A/B/C 三方案与建议（推荐 A） | 冻结后变更流程 |
| 2026-10-02 | DeepSeek | ⚠️ **D13 连带影响提醒**：`docs\17` 与 `requirements-local.txt` 记录的是 **Anaconda base（py3.13.5）** 的实测结果；迁到 conda env `wood` 后需重跑 `tools\env_check.py`、`tools\crossval_toolbox.py`、`tools\check_onnx_roundtrip.py`、`pytest tests -q` 四项并回填 docs\17 | D13 落地后必做 |
| 2026-10-02 | Codex | 裁决勘误 **E-002 → 方案 A**（公式不变）：docs\07 升 v1.2-frozen（§6.1 非单调已知性质、§6.2 已知限制与不变量清单、§13.4 A4/A4b/A4c 数值修正、A8 去单调性断言）；docs\04 升 v1.2-frozen（AURC 解释边界）；DECISIONS 变更记录已追加 | 冻结后变更流程 |
| 2026-10-02 | Codex | 独立验证 M05/指标实现：4 个非 tmp 测试文件 **71 用例全绿**；M05 校验器功能实跑通过（合规产物 PASS、摘要确定性与内容敏感性、抽查 3 种破坏各命中 V1/V4/V6）。15 个 `tmp_path` 用例在本沙箱因目录枚举受限无法运行（环境限制，非代码问题） | W1 关键路径起点 |
| 2026-10-02 | Codex | docs\08 §6.1 迁移验收改为四项（env_check / crossval_toolbox / check_onnx_roundtrip / pytest）；docs\17 证据按"base 历史节 + wood 新节"归档策略写死 | D13 落地 |
| 2026-10-02 | DeepSeek | 修正 `analysis\lib\selective.py` 的 3 处错误注释（删"单调不减"、"risk(1)=err_all"、"kept-set 下 A4=0.0625"），改为 E-002 的已知限制表述；**行为与测试不变** | E-002 落地 |
| 2026-10-02 | DeepSeek | **M01 交付**：`data\prepare.py`（类别对齐 + 固定划分 + `mapping_report.md`/`split_manifest.json`，含 `--dry-run`、确定性置换、异常检测）、`tests\data\test_prepare.py`（17 用例）；**全套 107 用例通过** | W1 关键路径 |
| 2026-10-02 | DeepSeek | M01 自查并修复 **3 个真实缺陷**：① OOD 三类未写入 `samples.csv`（违反契约 §1.2 的 `class_id==-1 ⟺ ood_test` 规则）；② 目标域样本曾落进 `src_train`（定向迁移前提被破坏）；③ 比例分配用"round(val)+round(test) 取余"导致 24 个源域样本只剩 3 个训练样本（改为先给主段留足） | W1 关键路径 |
| 2026-10-02 | Codex | **M02–M09 + M13 交付**：`data\validate.py`（D1–D10 复验）、`analysis\temperature.py`（T1–T8）、`analysis\metrics.py`（长表 + CI + OOD + 效率）、`analysis\stats.py`（S1–S5 + CLI）、`analysis\report.py`（图/表/报告 + provenance）、`train\finetune.py`（M03）、`train\export_logits.py`（M04，内置校验 + 隔离 + ONNX）、`tools\run_smoke.py`（C11 端到端）；`configs\*` 全套；**测试 107 → 195** | W1 前实现收口 |
| 2026-10-02 | Codex | 审计 DeepSeek 交付并修 3 处：`data\prepare.py` manifest `split_ratios` 语义 + `counts.unused_realwaste`；`analysis\fixtures.py` `sample_ids` 与标签解耦（修 V10 跨方法不一致）；`train\export_logits.py` `index.csv` 写 `out_dir`（可隔离） | 审计修复 |
| 2026-10-02 | Codex | **M10/M11/M12 交付**：`app\serve.py`（§7 REST：/predict、/healthz、/model_card、/predict_batch；A1–A5；错误码；预处理与训练逐位一致）、`app\web\index.html`（单页演示，非“垃圾分类系统”定位）、`tests\app\*`（26 用例）；`configs\app.yaml` 增 `estimated_review_rate_pct` 回填位 | W1 前应用层 |
| 2026-10-02 | Codex | 新增 **E7 效率基准** `tools\bench_onnx.py`（延迟 p50/p95、体积、参数量；输出与 M07 `efficiency_file` 同 schema + 单测） | E7 前置 |
| 2026-10-02 | Codex | 勘误 **E-003**：`meta_run_id` dtype `<U12`→`<U32`（静默截断修复，未截断往返单测）；温度文件解析规则入 docs\04 §3（显式 → 精确名 → (method,seed) 唯一匹配，多候选报错）；`/predict_batch` 扩展错误码 `batch_too_large`；docs\04 → v1.3-frozen | 冻结后变更流程 |
| 2026-10-02 | Codex | 新增 `docs\09_测试与验收方案.md` v1.0（C1–C12 含 C5/C12、Gate 1 五判据、边界清单、防注水抽查、证据留存）；docs\01 升 v1.2；docs\08 升 v0.2-draft（M13/M10/E7 命令）；DECISIONS/HANDOFF 同步 | W1 前收口 |
| 2026-10-02 | Codex | 新增 `docs\05_数据与类别对齐说明.md` v1.0 与 `docs\06_实验设计说明书.md` v1.0（K1 语义论证与局限、E1–E7 判据/降级）；docs\01 状态同步 | W1 前收口 |
| 2026-10-02 | Codex | 真骨干 ONNX 导出修复：torch 2.14 默认 `dynamo=True` 无法转换 `dynamic_axes` → `_onnx_export` 强制 `dynamo=False`（旧版回退）；C12 工具改为复用 M04 导出函数；新增 `tests/train/test_onnx_backbone.py`（EfficientNet-B0 往返 <1e-4、dynamic batch 生效）；docs\17 §7 追加证据 | M04 前置修复 |
| 2026-10-02 | Codex | 落地**评审 08**：修复 **OOD 指标 bootstrap CI 恒为 `null`**（根因=两类样本长度不同却共用一套索引 → 1000 次越界被吞）；新增分层重采样 `analysis\lib\stats.bootstrap_ci_stratified`，冒烟 AUROC CI95 = [0.4465159722222222, 0.5658552083333332] 与评审独立算值逐位一致；`_bootstrap_ci` 增长度守卫 + 异常计数 `meta.bootstrap_errors`，关键指标 CI=null 时 WARN（docs\09 §10）；docs\07 §12.1 增"两样本指标必须分层"硬规则；T1 主表带 `k_support`/`low_support` + `†` 表注；`train\export_logits.py` docstring 与隔离区实现对齐（自定义 `out_dir` → `out_dir/_quarantine`） | 评审 08 §3–§5 |
| 2026-10-02 | Codex | 测试 **196 → 208 passed**（+分层 bootstrap 4 例、+OOD CI/WARN 6 例、+T1 表 2 例）；C11 冒烟重跑并回填 `artifacts\_smoke\metrics`（OOD 三行 CI 不再为 null）；`tools\crossval_toolbox.py` 的 A4 期望值残留（E-002 之前的 0.03125 用在坏排序夹具上）修为 A4/A4b/A4c 三夹具 | Gate 1 |
| 2026-10-02 | Codex | **D13 执行**：新建 conda env `wood`（py3.13.16）+ 用户站点隔离；四项验收全过（pytest 208 passed / ONNX 概率偏差 1.490e-08 / toolbox 全 PASS / env_check 快照）；迁移中发现 protobuf↔onnx 版本冲突与 pyparsing 弃用告警并修复（钉 `pyparsing==3.1.2`）；docs\17 **追加 §7**（base 证据保留为历史） | D13 |
| 2026-10-02 | Codex | 仓库行尾一致性修复：repo-local `core.autocrlf` false→true（历史 blob 为 LF、工作区为 CRLF，此前仅靠索引 stat 缓存维持“干净”，touch 或 `git add -A` 即产生 142 文件假 EOL diff）；`git add -A` 后 staged 与 worktree diff 均为空、status 稳定；首个快照为 CRLF 树，修复后重做快照 | 仓库卫生 |
| 2026-10-03 | Codex | 二进制清理：10 个 `git rm --cached` 移出跟踪（本地保留）+ `tools/fig_route.png` 补忽略规则；docs\11 增 **R16**（公开导出前用脚本扫 PII；实测绝对路径命中 15 文件、学号 2 文件）；docs\17 **§8**（`wood` 隔离复核 + 四项验收，pytest 208 passed） | 仓库卫生 |
| 2026-10-03 | DeepSeek | **真实数据接入**：TrashNet 2527 / RealWaste 4752（OOD 1165）与官方计数一致；C1 `data.prepare` / C2 `data.validate` 退 0、D1–D10 全 PASS；`prepare.py` 修 3 缺陷（§3 补 `OOD(−1)` 列、来源改读 `data_sources.json`、新增 `detect_duplicate_content()`）；调研资料搬回 `raw/`；docs\18 §7 收口 | W1 数据层 |
| 2026-10-03 | Codex | 数据层**回归测试 +4**（OOD 列数值 / `data_sources.json` 缺失告警与重跑不丢 / 重复检测分母用涉及数据集可用样本；夹具改为按文件名派生不同字节以消除假阳性）→ **212 passed**；README 与 docs\08 **固化 conda 全路径 + `PYTHONIOENCODING=utf-8`**；docs\16 / docs\00 §9.1 / docs\18 §7.5 / HANDOFF 同步 | W1 数据层 |
| 2026-10-04 | Codex | `docs\27` 追加 **§8 独立复核**：测试实测 **347 passed**（纠正 §0 的 343）、产物 **30/45**（纠正 §0 的 27）、M10+M11 端到端复跑（`--check` 退 0；三态样例与 `docs\25` 逐位一致）；记录 `POST /predict` 字段名必须是 `image` | 复核 |
| 2026-10-05 | Codex | 前端新增**投放引导层**（TrashNet 六类 → 四分类示意映射 `BIN` / `renderGuide`）+ **oracle T 自动告警条** `#tswarn`（`ts_setting != none` 时显示）；**未改契约 §7**（`/predict` 字段一字未动）；Node 桩 DOM 四场景校验通过 | 裁定 D-5 |
| 2026-10-05 | Codex | **裁定 `docs\27 §4` 的六项待决策**（D-1 本机 GPU 转正 / D-2 源域不报 OOD / D-3 方向反转·`docs\07` 无需勘误 / D-4 温度如实报告 / D-5 oracle 三处标注 / D-6 `docs\15` A9 回填自研）→ `DECISIONS.md` §四 六行；同步 `docs\00 §5.1/§5.2`、`docs\15` A9、`docs\22 §3.4`、`configs\app_demo_ts_oracle.yaml`、`analysis\lib\stats.py`、`docs\25` §6、`docs\27` §9 | 决策回填 |
| 2026-10-05 | Codex | **落地 D-7…D-9（四分类落地 + 模型对比实验 + 人工审核闭环）**：新增 `clf4/`（mapping/prepare/data/models/train/evaluate/export_onnx/card/synth）、`data4/`（划分产物 + `data_sources4.json` 模板）、M12 后端（`app/review_store.py` SQLite+原型记忆、`app/classify4.py` 决策策略、`app/serve.py` 新增 6 个 additive 端点）、Dashboard（`app/web2/index.html`，零 CDN）、两个工具（`tools/clf4_run_all.py`、`tools/eval_review_sim.py`）、四份文档（`docs\28`–`31`）；新增单测 `tests/clf4/` + `tests/app4/`。已实测：冒烟端到端 train→evaluate→export（ONNX 双输出 Δlogits 3.7e-09）、HTTP 闭环 `/classify`→`/review`→记忆命中 cos=1.0；四个 ImageNet 预训练权重已缓存，可离线训练 | M12（D-7…D-9） |
