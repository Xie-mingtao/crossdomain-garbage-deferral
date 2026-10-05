# 结果表索引（自动生成 2026-10-05T00:57:38Z）

- 生成命令：`python -m tools.aggregate_results`
- 输入：`artifacts\metrics`（19 个文件，读入 866 行，使用 819 行）
- 覆盖度（全部 ts）：**18/54**（0.3333）
- 必报口径 `ts=none`：**18/18**　✅ 齐全
- 实际见到：method=['ens', 'mcd', 'msp']，seed=[0, 1, 2]

| 表 | 行数 | 内容 |
| --- | --- | --- |
| `METRICS_LONG.csv` | 819 | 全量长表，机器可读，每行 = (method, seed, split, ts, subset, metric) |
| `T1_main.csv` | 6 | 主结果：精度与校准（跨域退化） |
| `T2_calibration.csv` | 6 | 校准指标 × 三种 ts_setting |
| `T3_selective.csv` | 6 | 选择性预测：AURC 与工作点 |
| `T6_ood.csv` | 3 | OOD 拒识（仅 tgt_test 口径） |
| `T7_crossdomain_gap.csv` | 114 | E1 跨域对照（**非配对**：两域样本集不同） |

## 覆盖度体检

✅ 必报口径 `ts=none` 全部齐全。

（另有 36 个含 `src`/`tgt_oracle` 的组合缺失——跑过 M06 温度拟合后才会出现，属预期。）

## 表族覆盖

| 方法 \| split \| ts | 指标数 | 最大 n | subset |
| --- | --- | --- | --- |
| `msp|src_test|none` | 44 | 379 | in6 |
| `msp|tgt_test|none` | 47 | 1883 | in6, ood_vs_in6 |
| `mcd|src_test|none` | 44 | 379 | in6 |
| `mcd|tgt_test|none` | 47 | 1883 | in6, ood_vs_in6 |
| `ens|src_test|none` | 44 | 379 | in6 |
| `ens|tgt_test|none` | 47 | 1883 | in6, ood_vs_in6 |
