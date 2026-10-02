# 交叉验证报告：自实现指标 vs uncertainty-toolbox 0.1.1

- 生成时间：2026-10-02T16:10:06.504933+00:00
- 规范依据：docs\07 §13（决策 D7）
- 环境：Python 3.13.5 / numpy 2.2.6 / Anaconda
- 结论：**0 项 FAIL**

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| import uncertainty_toolbox | PASS | version=0.1.1 |
| numpy 版本 | INFO | 2.2.6 |
| A1 ECE(完美) | PASS | 0.0 |
| A2 ECE(全对/0.7) | PASS | 0.2999999999999998 |
| A4 AURC(有效排序) | PASS | 0.03125 |
| A4b AURC(坏排序) | PASS | 0.6145833333333333 |
| A4c AURC(最差排序) | PASS | 0.8541666666666666 |
| toolbox.assert_is_positive | PASS | 通过（概率型 y_std 非负） |
| toolbox.get_proportion_lists | PASS | exp shape=(100,) 范围=(0.0000,1.0000)；obs shape=(100,) 范围=(0.4963,1.0000) |
| toolbox.mean_absolute_calibration_error | PASS | toolbox=0.232083 |
| 口径对照（不可直接比数值） | INFO | ours(分类 ECE, 按置信度)= 0.041961；toolbox(回归 interval ECE, 按 y_std 最大值归一)= 0.232083。两者归一化基准不同（1.0 vs max(σ)），故数值不可直接比较，只能作趋势性核对 |
| toolbox.plot_calibration(Agg) | PASS | 已写出 artifacts/_tmp_toolbox_calibration.png，matplotlib 可用 |
| NLL vs sklearn.log_loss | PASS | diff=0.000e+00 |
| Brier vs 闭式解 | PASS | diff=0.000e+00 |
| AUROC vs sklearn | PASS | diff=0.000e+00 |

## 关键结论（写入论文方法学小节）

1. `uncertainty-toolbox 0.1.1` 在 numpy 2.2.6 / Python 3.13 **可用**（import、断言、proportion lists、绘图路径均通过），docs\00 §16-1 可销项。
2. 该版本**没有** `get_calibration_error`（新版 API），其校准误差入口是`mean_absolute_calibration_error`，且建立在**回归/区间**口径上（按 `max(y_std)` 归一，而非按置信度 1.0 归一）。
3. 因此按 docs\07 §13.1 的规定执行：**分类 ECE 的数值交叉验证改由闭式解单测承担**（A1–A3 已入 pytest）；toolbox 仅作可用性与趋势核对，不参与数值判据。
4. AUROC / NLL / Brier 与 sklearn、闭式解**逐位一致**（diff = 0 或 < 1e-12），构成实现正确性的硬证据。

> 本文件为机器生成；FAIL 项需处理，INFO 项为口径说明。
