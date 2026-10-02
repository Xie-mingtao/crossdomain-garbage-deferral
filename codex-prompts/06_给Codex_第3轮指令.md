# 给 Codex 的下一轮指令（第 3 轮）

- 发出：2026-10-02
- 背景：Codex 已完成 0b（4 份文档冻结 + docs\01），0c（docs\15 资产复用清单）在跑
- 本轮 DeepSeek 已完成：D1 安装与实测 + M07/M08 指标实现 + 53 个解析解单测 + 契约勘误提案 E-001

---

## 【粘贴区 开始】

两件事：先告诉我 0c 的结论，然后按下面处理三组事项。

### 一、0c 结论请给一句话摘要

`docs\15_开源资产复用清单.md` 里 A1–A10 的"采用 / 改造 / 参考 / 自研"结论，请给我一张 10 行的表
（ID｜结论｜许可证｜集成工作量｜对 W1 代码量的影响）。我要用它判断第 1 周实际要写多少代码。

### 二、处理契约勘误提案 E-001（**最高优先**）

文件：`codex-prompts\05_契约勘误提案_E001.md`

问题复述：`docs\07 §6.1` 把 risk 定义在**被弃权部分**（deferred-set），但 `§6.2` 又规定 AURC
"↓ 越小越好"。实测（2 错 2 对）：

| 情形 | risk 序列 | 按 §6.2 算出的 AURC |
| --- | --- | --- |
| 排序良好（最不确定的确实错） | `[1, 1, 2/3, 1/2]` | **0.8542** |
| 排序很差（最不确定的全对） | `[0, 0, 1/3, 1/2]` | **0.1458** |
| 随机基线 | 恒 = 全体错误率 | 0.5 |

方向反转。根因是文献 [10]（Geifman & El-Yaniv）的标准定义用 **kept-set**（自动通过集）风险。

**请你决定**：采纳 A（§6.1 改 kept-set，E5 另设 `queue_error(C)`）/ B（反向命名）/ C（两套都出）。
我推荐 A。若采纳 A：

1. 更新 `docs\07` §6.1/§6.2/§6.3 文字 + 版本记录 → `v1.1`；
2. 在 `docs\04 §4` 的指标枚举里增加 `queue_error@cov{K}`（保留给 E5 叙述）；
3. 在 `DECISIONS.md` 变更记录区追加一条（含理由与影响文件）；
4. 确认 `coverage@95acc` 的边界：按 §6.3"最小达标 k"，**k=1（弃权 1 个样本）是合法工作点**。
   我已按此实现。若你认为要排除 k=1，一并写入勘误。

改动落地后提醒我改 `analysis\lib\selective.py`——我只需切换 `risk_coverage_curve` 的口径，
测试里 `test_kept_set_risk_direction` 已为此预留，不用重写。

### 三、销掉待验证清单第 1–3 项，并修正一处文档不一致

我已按 D1 完成安装与实测，证据在 `docs\17_环境验证日志.md` + `artifacts/reports/crossval_uncertainty_toolbox.md`。
**结论：三项全部通过。** 请你：

1. 更新 `docs\00 §16` 待验证清单：第 1–3 项标记为"已验证通过（2026-10-02，见 docs\17）"，
   并销掉第 7 条风险（"本机无 torch 导致本地无法回归"）——现在本机能完整跑分析与 ONNX 往返；
2. 更新 `docs\08_可复现性手册`（若已起草）：引用 `requirements-local.txt`（我已冻结）与 `docs\17`，
   并把下面两条写进"已知坑"：
   - **user-site 双环境**：numpy / matplotlib / pandas / pillow 由 pip 装在
     `%APPDATA%\Python\Python313\site-packages`，与 Anaconda 副本并存。当前正常，
     但 conda 更新时会漂移；出现诡异 import/ABI 错误优先怀疑此点；
   - **ONNX 导出依赖 `onnxscript`**：torch 2.14 的新导出路径必需，缺了报
     `ModuleNotFoundError: No module named 'onnxscript'`；
3. **修正冲突**：`docs\07 §13.1` 说 "ECE 与 uncertainty-toolbox 比对"，但实测该库 0.1.1
   **没有分类口径的 ECE**——其 `mean_absolute_calibration_error` 是**回归/区间口径**，按
   `max(y_std)` 归一，与本项目按置信度归一的分类 ECE **数值不可比**（同数据：0.041961 vs 0.232083）。
   请把 §13.1 改为：**分类 ECE 的数值验证由闭式解解析解承担（A1–A3）；toolbox 仅作可用性与趋势核对**。
   §13.3 的兜底方案 A（改用 netcal）可标注为"不需要，toolbox 可 import"。

### 四、请你定一件事：M04 的 ONNX 自检是否入契约

我新增了 `tools/check_onnx_roundtrip.py`（占位网 → ONNX → onnxruntime，偏差 1.49e-08、
dynamic batch 生效、延迟可测）。建议把它列为 **M04 开工前的本机自检**（不占 Colab 额度就能
提前暴露导出链路问题）。要不要写进 `docs\09_测试与验收方案` 与 M04 的任务卡？请给结论。

### 五、我这边等你答复后才动的两项

1. `analysis\lib\selective.py` 的口径切换（依赖 E-001 结论）；
2. `analysis\lib\calibration.py` 的 ECE 交叉验证路径（依赖 §13.1 修订结论）。

其余实现可继续。若无异议，我下一步做 **M01 的前置**：按 `docs\16` 手册把两个数据集到位后，
用合成 logits 夹具把 M05（`validate_artifact`）的 V1–V11 断言写成代码与测试——它不依赖数据下载，
也不依赖 E-001。

## 【粘贴区 结束】
