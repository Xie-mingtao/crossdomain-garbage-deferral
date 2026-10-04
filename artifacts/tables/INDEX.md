# 结果表索引（自动生成 2026-10-04T14:43:51Z）

- 生成命令：`python -m tools.aggregate_results`
- 输入：`artifacts\metrics`（4 个文件，读入 188 行，使用 188 行）
- 覆盖度（全部 ts）：**4/54**（0.0741）
- 必报口径 `ts=none`：**4/18**　⚠️ 缺 14 个
- 实际见到：method=['mcd', 'msp']，seed=[0]

| 表 | 行数 | 内容 |
| --- | --- | --- |
| `METRICS_LONG.csv` | 188 | 全量长表，机器可读，每行 = (method, seed, split, ts, subset, metric) |
| `T1_main.csv` | 4 | 主结果：精度与校准（跨域退化） |
| `T2_calibration.csv` | 4 | 校准指标 × 三种 ts_setting |
| `T3_selective.csv` | 4 | 选择性预测：AURC 与工作点 |
| `T6_ood.csv` | 4 | OOD 拒识（仅 tgt_test 口径） |
| `T7_crossdomain_gap.csv` | 76 | E1 跨域对照（**非配对**：两域样本集不同） |

## 覆盖度体检

⚠️ `ts=none` 缺 14 个组合，前 20 个：

| method | seed | split | ts |
| --- | --- | --- | --- |
| msp | 1 | src_test | none |
| msp | 1 | tgt_test | none |
| msp | 2 | src_test | none |
| msp | 2 | tgt_test | none |
| mcd | 1 | src_test | none |
| mcd | 1 | tgt_test | none |
| mcd | 2 | src_test | none |
| mcd | 2 | tgt_test | none |
| ens | 0 | src_test | none |
| ens | 0 | tgt_test | none |
| ens | 1 | src_test | none |
| ens | 1 | tgt_test | none |
| ens | 2 | src_test | none |
| ens | 2 | tgt_test | none |

（另有 50 个含 `src`/`tgt_oracle` 的组合缺失——跑过 M06 温度拟合后才会出现，属预期。）

## 表族覆盖

| 方法 \| split \| ts | 指标数 | 最大 n | subset |
| --- | --- | --- | --- |
| `msp|src_test|none` | 47 | 1883 | in6, ood_vs_in6 |
| `msp|tgt_test|none` | 47 | 1883 | in6, ood_vs_in6 |
| `mcd|src_test|none` | 47 | 1883 | in6, ood_vs_in6 |
| `mcd|tgt_test|none` | 47 | 1883 | in6, ood_vs_in6 |
