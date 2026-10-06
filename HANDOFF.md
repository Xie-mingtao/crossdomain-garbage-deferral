# HANDOFF —— 状态交接（接手方开工前必读）

- 更新时间：2026-10-06 16:45（**暂停点**）。**clf4 四分类产品线**是主线交付：GCNet-EB3 四分类 + 12 细类 + kNN 原型记忆 + TACO 多目标检测 + 零 CDN 玻璃拟态 Dashboard；测试 **≥719 通过 / 5 skipped**（跑测试加 `-p no:cacheprovider`，且需 `require_escalated`）。六类论文线 M01–M13 仍冻结可用，`/predict` 一字未改。HEAD = `98dd3b4`（已 push）
- 当前阶段：**W1 数据层已闭环**（TrashNet / RealWaste / garbage12 / TACO / TrashBox 全部就位）；**clf4 v3 并池重训中**。

## ⏸ 暂停点（2026-10-06 16:45）——接手先读这一节

用户要求「完成现在的任务后暂停」。停在这里，**后台仍在跑两件事**（都是可续的任务）：

| 后台任务 | 位置 / 日志 | 说明 |
| --- | --- | --- |
| **v3 并池重训链 7 步** | 计划任务 `wood_retrain_v3` → `tools\retrain_v3.cmd` → `tools\retrain_v3.ps1`；日志 `artifacts\clf4r\logs\retrain_v3.log` | 16:25 启动。粗分类 3+18 epoch（batch 24 / strong 增强 / cuda）→ 细类头 → 导出 `gcnet_eb3v3.onnx` + `-fine.onnx` → 重建 `bank_v3.npz` → `tools\calibrate_evidence.py --search-weights --write-config` 回填 `configs\app.yaml` → 重启 5080 服务。**预计 1.5–2.5 h** |
| **TrashBox 定向抓取** | `logs\fetch_trashbox_gh.log`，PID 16832 | 抓缺口子类（金属/医疗/塑料等）；已完成 metal/spray cans、plastic/cigarette butt，进行中 medical/syringe |

**接手第一件事**（按序）：

1. 看 `artifacts\clf4r\logs\retrain_v3.log` 是否走到第 7 步并出现 `完成`；然后**逐行核对 `configs\app.yaml`** 已回填 `onnx_path` / `fine_onnx_path` / `knn_bank` / `run_id` / `fine_run_id` / `memory_novelty_cos` / `fuse_w_*` / `tau_*` / `calibrated`。
2. 重启 5080 服务并验 `/healthz`；用用户实拍不锈钢盆图跑一次端到端（`tools\e2e_acceptance.py` 或直接 `/classify`）。
3. **重跑 `tools\eval_tta.py` 得 v3 的「新照片」数字**（唯一判定改进是否真实的依据）：
   `python -m tools.eval_tta --run artifacts/clf4r/runs/gcnet_eb3-s0v3 --views none,hflip --domain household30:test --domain trashbox:test --device cuda --tag T30_v3 --save-logits`
   基线（D-21 模型，**修正 resize 口径后**）：`household30:test` acc **0.6732** / macro-F1 0.4991；`trashbox:test` acc **0.3878**。
4. 若 TrashBox 抓完：`tools\build_pool_v3.py` → 再重训 → 重建库 → 重标定（同上链路，`retrain_v3.ps1` 可复用）。
5. **尚未开始**（下一步候选）：寻找**完全未进训练池**的外部数据集做「真正的新照片」证据（Kaggle `sumn2u/garbage-classification-v2` MIT 1.1 GB、`zlatan599/garbage-dataset-classification` MIT 127 MB、`farzadnekouei/trash-type-image-dataset` 43 MB、`techsash/waste-classification-data` CC BY-SA 447 MB 均已核实可下载；**注意不要**把 `artifacts\clf4r\` 改回整目录 gitignore）。

> ⚠️ 两个必须记住的操作坑：① 沙箱内 pytest / git 写操作需 `require_escalated`，且 pytest 要加 `-p no:cacheprovider`；② 写文件用「先写 `*.tmp~` 再 `os.replace`」模式（此前 `HANDOFF.md` 被截断过一次）。

## clf4 线状态（2026-10-06）

| 项 | 状态 |
| --- | --- |
| GCNet-EB3 四分类（`gcnet_eb3r.onnx`） | 已接入服务；域内 accuracy 0.9893 / macro-F1 0.9850 |
| 12 细类头（`gcnet_eb3r-fine.onnx`） | 已接入，回答「具体是什么东西」 |
| kNN 原型记忆（`knn/bank_r.npz`，15,234 张） | 已接入；D-25 实测其在现有评测域上为**负贡献**，权重待重搜 |
| TACO 多目标检测（`detect4_taco.pt`） | 已训练完成（12 epoch，T14 mAP@0.5 macro 0.1761），`detector.loaded=true`；**弱项 kitchen（AP 0.000，仅 2 个 GT）**，T14 已如实记录 |
| Dashboard（`app/web2/index.html`） | 零 CDN 玻璃拟态；公网隧道见 `docs\36` |
| 扩样数据 household30 / TrashBox | household30 续传下载中；TrashBox 按缺口子类定向抓取（`tools/fetch_trashbox_gh.py`，可续传） |
| D-26 类目名单更正 | 已冻结（`gbt/household.py` 30 键 + `docs\39`） |
| 训练队列 `wood_clf4_queue` | 已暂停（`artifacts/clf4/logs/queue_stop.flag`），T8 模型对比表待补满 |

## 当前状态

| 项 | 状态 |
| --- | --- |
| `docs\00_项目总方案.md` | ✅ v1.0.1-frozen |
| `docs\01_文档清单与优先级.md` | ✅ v1.2（04→v1.3、07→v1.2、09 完成） |
| `docs\04_接口契约.md` | ✅ v1.3-frozen（E-001/E-002/E-003；温度解析规则；batch 扩展码） |
| `docs\07_评价指标与统计规范.md` | ✅ v1.2-frozen（kept-set/`queue_error`/`k_support`；AURC 已知限制） |
| `docs\08_可复现性手册.md` | 🟡 v0.2-draft（M13 冒烟、M10 自检、E7 基准；W2 初版 / W8 定稿） |
| `docs\09_测试与验收方案.md` | ✅ v1.0（C1–C12 + Gate 1 判据 + 边界清单） |
| `docs\15/16/17`、`requirements-local.txt` | ✅ 已冻结/已核实；**17 已追加 §7（conda env `wood` 迁移证据）**，§1–§6 保留为 base 历史；`requirements-local.txt` 顶部改为当前生效环境 = `envs\wood` |
| `DECISIONS.md` | ✅ D1–D13 + O1–O6 全已决；E-001/E-002/E-003 已入变更记录区 |
| `analysis\lib\` | ✅ probs/calibration/selective/ood/stats（kept-set、float64、自然对数）；**`stats.bootstrap_ci_stratified` 为两样本指标唯一入口**（docs\07 §12.1） |
| `analysis\validate_artifact.py` + `fixtures.py` | ✅ M05（V1–V11 + `content_digest` + 12 种破坏注入） |
| `analysis\temperature.py` / `metrics.py` / `stats.py` / `report.py` | ✅ M06–M09（T1–T8；长表指标 + CI；配对 bootstrap；图/表/报告 + provenance） |
| `data\prepare.py` / `validate.py` | ✅ M01/M02（CLI config 化；manifest 语义修复；D1–D10 复验） |
| `train\finetune.py` / `export_logits.py` | ✅ M03/M04（CPU 冒烟；mcd 复用；内置校验 + 隔离；ONNX 导出） |
| `app\serve.py` + `app\web\index.html` | ✅ M10/M11（§7 REST + 单页前端；tests/app 覆盖 A1–A5 与错误码） |
| `tools\run_smoke.py` / `bench_onnx.py` | ✅ M13 端到端冒烟（1 图 + 1 报告）；E7 效率基准（M07 同 schema） |
| `tests\` | ✅ **208 用例全绿**（analysis 136 + app 26 + data 35 + train 11）；base 与 `envs\wood` 双侧复现 |

## 本轮（评审 08 落地 + D13 迁移）——已完成，无阻塞

### 1. P1（阻塞级）已修：OOD 指标 bootstrap CI 恒为 `null`

- **根因**：`analysis\metrics.py` 把 `id_scores(300)` 与 `ood_scores(120)` 传给同一个 `_bootstrap_ci`，该函数按**第一个数组长度**生成一套索引套到所有数组 → 1000 次全部 `IndexError` → 被 `except` 吞成 NaN → 返回 `(None, None)`。
- **修复**：新增 `analysis\lib\stats.bootstrap_ci_stratified`（每层独立重采样后拼接），两处 OOD 调用改用它；`_bootstrap_ci` 增**长度一致性守卫**（不再静默）+ 异常计数；`meta.bootstrap_errors = {count, first_error}`；**关键指标 CI=null 时 CLI 与冒烟打印 WARN**（docs\09 §10）。
- **实测**（C11 冒烟，300 ID/120 OOD、seed 0、1000 次）：`auroc` CI95 = **[0.4465159722222222, 0.5658552083333332]**，与 DeepSeek 独立复算的 [0.446516, 0.565855] **逐位一致**；`fpr@95tpr` CI95 = [0.97, 0.9966666666666667]；`bootstrap_errors.count = 0`。
- 回归固化：`tests\analysis\test_metrics.py::TestOODBootstrapCI::test_stratified_ci_matches_reviewed_snapshot`（按 1e-12 冻结上述数值）。

### 2. P2-P4 已落地

- **P2（规范）**：`docs\07 §12.1` 增硬规则——两样本指标（AUROC、FPR@95TPR）**必须分层重采样**，禁止对合并数组套同一套索引（长度不同必越界，长度相同也破坏类结构）。
- **P3（文字）**：`train\export_logits.py` 模块 docstring 同步实现——索引写 `{out_dir}/index.csv`；隔离区按 `_quarantine_dir_for(out_dir)` 判定（默认 `artifacts/runs` → 契约 §6.3 的 `artifacts/_quarantine/`；自定义 `out_dir`（冒烟/CI）→ `out_dir/_quarantine/`，避免污染正式产物目录）。
- **P3（核对）**：`analysis\report.py` 的 T1 主表已带 `k_support` / `low_support` / `flag` 三列，`low_support=true` 行标 `†`，并输出表注"† k_support < 30，仅作参考，不作结论性表述"。冒烟实例：`coverage@95acc = 0.0033`、`k_support = 1`，行内已标 `†`。
- **附带修复**：`tools\crossval_toolbox.py` 的 A4 期望值仍是 E-002 之前的写法（拿坏排序夹具断言 0.03125）→ 迁移验收时暴露为 FAIL；已切成 A4（0.03125，有效排序）/ A4b（0.6145833，坏排序）/ A4c（0.8541667，最差排序）。

### 3. D13 已执行：conda env `wood`

- 解释器 `C:\Users\13399\anaconda3\envs\wood\python.exe`（py3.13.16）+ `PYTHONNOUSERSITE=1`/`PIP_USER=0`（写进 env config vars）；`numpy.__file__` 指向 `envs\wood`，**坑 1 已消除**。
- 四项验收全过：`env_check` / `crossval_toolbox`（全 PASS）/ `check_onnx_roundtrip`（概率偏差 **1.490e-08**）/ `pytest`（**208 passed**，28.3 s）。
- 与 base 数值逐位一致（冒烟 acc 0.6733、aurc 0.1016/0.1048、msp-vs-mcd delta -0.7241 CI [-0.7760, -0.6700]）。
- 迁移中发现的两个真实问题（已修）：① base 侧 `PYTHONNOUSERSITE=1` 后 `import onnx` 失败（protobuf gencode 6.31.1 vs runtime 5.29.3）——即坑 1 的又一例证，`wood` 内装 `protobuf==6.33.0` 消除；② pyparsing 3.2.3 新构建 × matplotlib 3.10.6 抛 `PyparsingDeprecationWarning`，被 `pytest.ini` 判为错误 → 钉 `pyparsing==3.1.2`（不放宽测试策略）。
- **W1 起所有本机命令一律在 `wood` 中执行**（base 证据按历史归档）。

### 4. 仍未由我完成的外部项

- **git init + 首次提交**：必须在跑真实数据前完成（否则首批真实产物的 `meta_code_commit` 永久无效）。当前 `code_commit()` 仍返回 `nogit`。
- Colab T4 / Kaggle 手机验证账号状态（学生核对）→ 回填 `docs\16 §2.3`；数据集下载定 W1 第一天（10-05）。

### 5. 仓库行尾一致性修复（本轮自查发现）

- **现象**：`snapshot.py create` 报出 "142 files changed, 79481 insertions(+), 79481 deletions(-)" 的完美对称假 diff。
- **根因**：工作区文件为 CRLF、历史 blob 为 LF（首次提交时系统 `core.autocrlf=true` 生效），而 repo-local `.git/config` 为 `core.autocrlf=false`；`git status` 仅靠索引 stat 缓存维持“干净”，任何重哈希（touch、`git add -A`、快照脚本的临时索引）都会暴露 142 文件行尾假改动。
- **修复**：`git config core.autocrlf true`（repo-local，与系统默认一致）；`git add -A` 刷新索引后 `git diff --cached`、`git diff HEAD` 均为空，status 对 touch 稳定。
- **影响**：修复后快照树与 HEAD 同口径（LF），`snapshot.py diff/create` 不再出现行尾噪声；首个快照 `20261002T152712Z` 为修复前 CRLF 树（与当时磁盘逐字节一致，保留作历史），本轮收尾快照为修复后树。

## 本轮裁决：E-002 → 方案 A（已落文档，无阻塞）

**结论**：保留 §6.1 的 kept-set 公式（不改定义、不加 running-max）。§13.4 的 A4 期望值 0.03125 属"有效排序"场景，已改标注并补齐三个夹具（Codex 已独立复算）：

- 有效排序（唯一错误 = 最不确定）→ AURC = **0.03125** ≤ err_all；
- 坏排序（唯一错误 = 最有把握）→ AURC = **0.6145833** ≥ err_all（v1.1 曾误记为 0.03125）；
- 最差排序（最有把握的两个全错）→ AURC = **0.8541667**。

**曲线非单调**（新增正确样本会使保留集错误率下降）列为**已知性质**：不得作为实现自检项、不得平滑或强制取上界；AURC 仅作**同口径横向比较**（docs\07 v1.2 §6.2）。docs\07 → v1.2-frozen、docs\04 → v1.2-frozen；**公式与已交付行为不变，单测无需改**（E-002 的 B/C 描述含数值笔误：C 与 A 定义等价、0.0625 属步长积分口径、B 的 running-max 实际会给 1.0）。

## 给 DeepSeek 的下一步（角色调整：转为独立评审，不再阻塞主实现）

学生已明确：**Codex 接手全部剩余实现**。DeepSeek 的可选工作（不阻塞 W1）：

1. **独立评审** M02–M10 实现与 docs\09：重点审 `data/prepare.py` manifest 语义、`train/export_logits.py` 的 mcd 口径与隔离逻辑、`app/serve.py` 的错误码与 A1–A5；
2. **复算抽检**：任选 2 个 metrics 从 `.npz` 手算核对（accuracy/ECE/AURC），把命令与结果写 `codex-prompts\08_评审回复.md`；
3. **W1 数据核对**：数据下载后按 docs\16 与 `mapping_report.md` 模板独立复验类计数与许可条款（RealWaste CC BY 4.0）。

> 若学生希望 DeepSeek 继续写代码，需先明确"写哪一块、与 Codex 的写集如何互斥"，防止双头修改。
## 关键口径（冻结后不得擅改）

- 产物：**45 个导出 run**（5 split × 3 方法 × 3 seeds）；训练 run **12 次**；`mcd` 验证集产物必需；
- 温度：按方法各自拟合，禁止跨方法套用；禁止用 `*_test` 拟合 T；跨方法对比必须同 `ts_setting`；
- 指标：risk / AURC / acc@cov 一律 **kept-set**；`queue_error` 仅 E5；`k_support < 30` 标 `low_support`；
- `content_digest` 算法：见 `DECISIONS.md` 冻结记录（契约 §2.6）；
- 数据注入主路径：raw zip 一次上传 → `/content/raw/` → **同会话**跑完该 seed 的 5 个 split 导出。

## 已知约束与坑（勿踩；全文见 docs\08）

- ~~**user-site 双环境**~~：**已消除**（D13 执行完成，2026-10-02）——当前统一用 `envs\wood`，其 `ENABLE_USER_SITE=False`；base 仍会解析到 user-site，**不要用 base 跑验收**（证据见 docs\17 §7）；
- **pytest 的临时目录**：本机环境对 `Path.mkdir(mode=0o700)` 建的目录不可写，故 pytest 必须显式给 `--basetemp`（推荐 `--basetemp=D:\wood\.pytest_tmp`，已入 .gitignore）；默认 tmp 路径会导致收集期大量 ERROR；
- **pyparsing 必须钉 3.1.2**：3.2.3 新构建会让 matplotlib 抛 `PyparsingDeprecationWarning`，被 `pytest.ini` 的 `error::DeprecationWarning` 判为失败；
- **ONNX 导出依赖 `onnxscript`**（torch 2.14 新导出路径必需；缺则 `ModuleNotFoundError`）；已写入 `requirements-local.txt`；
- **toolbox 0.1.1 口径差异**：无分类 ECE、无 risk/coverage API，仅趋势核对；
- **Git 行尾**：repo-local 已钉 `core.autocrlf=true`（blob=LF、工作区=CRLF）；**勿改回 false**，否则 `git status` 仅靠 stat 缓存维持干净，touch 即出现 142 文件假 EOL diff（见上节 5）；
- **conda 不在 PATH + GBK 控制台**：必须用 `C:\Users\13399\anaconda3\Scripts\conda.exe` 全路径，且跑前设 `$env:PYTHONIOENCODING='utf-8'`（否则中文输出 `UnicodeEncodeError`）；详见 docs\08 §4 坑 4/5；
- 训练只能在 Colab / Kaggle；概率不落盘；`artifacts\` 与 `data\raw\` 只读；工作区历史资产（`raw\`、`txt\`、`oa\`、`.snapshots\`、`tools\` 历史脚本）勿动；图表一律脚本生成。

## 下一步（W1，10-05 起）

0. ~~环境迁移（D13）~~ → **已完成 2026-10-02**（四项验收全过，`pytest` **208 passed**，证据 docs\17 §7）；~~git init~~ → **已完成**（基线提交 `a0f72cb`，工作区干净）。**W1 第一天只剩数据与账号两件事**；
1. ~~数据下载 + 许可回填~~ → ✅ **已完成 2026-10-03**（TrashNet 2527 / RealWaste 4752 与官方一致；C1/C2 退 0、D1–D10 全 PASS；划分产物入库；证据 docs\18 §7）；
2. 训练平台：Colab 主 + Kaggle 备（D2）；Kaggle 手机验证第一天完成；账号状态回填 docs\16 §2.3；
3. 首个真实 seed 训练与导出（C3/C4 → C5/C6/C7），随后 E1–E5 主实验按 docs\00 §9 推进。
## 外部硬前置（W1）——**两个均已解除 ✅**

| 前置 | 状态 |
| --- | --- |
| 英语考试报名 | ✅ 2026-10-03 已报名考位（成绩待出） |
| 数据下载 + 许可确认 | ✅ RealWaste CC BY 4.0 / TrashNet 引用要求 → `data/splits/data_sources.json` |
| Colab / Kaggle 账号 | ✅ 2026-10-03 双平台 T4 验证通过（docs\16 §2.3） |

> W1 关键路径现只剩 **M03 训练冒烟实测**（docs\19 操作手册）→ M04 首个真实 `.npz`。

## 外部待确认（不猜）

- ~~Colab / Kaggle 账号状态~~ → ✅ 已确认（2026-10-03）：两个平台均可用 Tesla T4，Kaggle 手机验证已完成；证据见 `docs\16 §2.3`；
- ~~RealWaste 实际规模~~ → ✅ 已核对（4752 = 六类 3587 + OOD 1165，2026-10-03）；

## 待学生确认 / 待外部回填

1. ~~迁移 conda env `wood`~~ → ✅ 已完成（2026-10-02）；
2. ~~`git init`（D3）~~ → ✅ 已完成（基线提交 `a0f72cb`；此后 `code_commit()` 返回真实哈希，产物溯源字段生效）；
3. ~~Colab / Kaggle 账号状态~~ → ✅ **已完成**（2026-10-03）：Colab T4 与 Kaggle T4 均验证通过，Kaggle 手机验证完成；**遗留一项**：Kaggle 磁盘配额未验证（M04 阶段 B 需 ~775 MB），请在 Kaggle 端跑 `!df -h /kaggle/working /kaggle/input` 并回填 docs\16 §2.3；
4. ~~RealWaste 许可条款与规模~~ → ✅ 已完成（CC BY 4.0；实测 4752 与官方一致，见 docs\18 §7）；
5. DeepSeek 的角色：默认**转为独立评审**（见上节）；若继续参与实现，请指定互斥的写集。

## 2026-10-06 晚（Codex 续作）— v3 链修复与部署

**一句话**：修掉 v3 重训链的路径缺陷（D-32），v3 粗分类头已完成并评测（**同分布留出** 0.9601/0.9745，
较 D-21 的 0.6724/0.3878），12 类细类头训练中；**跨域（真正新照片）验证因网络被重置而本轮无法取得**。

**已提交并推送（origin/main）**

| commit | 内容 |
| --- | --- |
| `44c3129` | D-32：`clf4.train --tag` + `run_id_for()`；`tools/retrain_v3.ps1` 重写（单一 root + 每步存在性断言 + 细类头可降级）；新增 `tools/predict_file.py`；T30_v3 结果 |
| `c2ce25c` | D-33：均衡采样 `--balanced-sampler` + 4 例单测；新增 `docs\42` |
| `117675c` | `retrain_v3.ps1 -SkipBank` |

**当前产物**

- 粗分类头 `artifacts/clf4r/runs/gcnet_eb3-s0v3/best.pt`（val macro-F1 0.9312 @ ep18，28,696 train / 5,934 val）
- ONNX `artifacts/clf4/models/gcnet_eb3v3.onnx`（双输出，Δlogits 5.1e-06）
- kNN 库 `artifacts/clf4/knn/bank_v3.npz`（23,999 条）
- 细类头 `artifacts/clf4r/runs/gcnet_eb3-s0v3-fine/`（训练中；日志 `artifacts/clf4r/logs/fine_v3.log`）

**服务状态**：5080 仍跑 **D-21 模型**（`/healthz` -> `25d7e8fa2e30-s0`）。切 v3 需等细类头完成后执行：

    powershell -NoProfile -ExecutionPolicy Bypass -File D:\wood\tools\retrain_v3.ps1 -Tag v3 -SkipPool -SkipTrain -SkipBank

**测试基线**：730 -> **731**（`test_run_id_for_tag_matches_retrain_script_contract`）；再 +4（`tests\clf4\test_clf4_sampler.py`）。
不得低于该数。

**被阻塞（不猜）**

- **跨域外部数据集**：Kaggle `https://www.kaggle.com/api/v1/datasets/download/` 连续 6 次被对端重置
  （`WinError 10054`），`raw.githubusercontent.com` 同样被重置；`api.github.com` 与 Kaggle 数据集页可达但取不到归档。
  -> 跨域数字缺失，**不得用同分布留出数字代替**（见 `docs\42` §5）。
- 本机 `Start-Process` 因环境同时存在 `Path`/`PATH` 两个键而抛 `ArgumentException`；`schtasks` 在沙箱内被拒绝、提权后可用；
  `DataLoader` 的 `num_workers>0` 在沙箱内 `WinError 5`。长任务 → 提权 `schtasks`，或轮询式 exec 会话。

**下一步**：① 细类头完成 -> 导出 `gcnet_eb3v3-fine.onnx` -> 重标定（`--search-weights` 会重搜融合权重；
D-25 的 `knn 0.00` 是在旧库上定的，v3 库覆盖广得多）-> 回填 `configs/app.yaml` -> 重启并复核；
② 网络恢复后补外部跨域集，或用「留一数据集」协议（把某一数据集整个排除出训练池再训练）取得跨域数字；
③ 跑 `--balanced-sampler` 消融。
