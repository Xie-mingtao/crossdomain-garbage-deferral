# data4/：GB/T 四分类分支（clf4）的数据区

与 `data/`（六类主线，冻结）**完全独立**，互不影响。

## 目录

| 路径 | 入库 | 说明 |
| --- | --- | --- |
| `data4/raw/garbage12/<12 细类>/` | 否（gitignore） | Kaggle 12 类原始图片 |
| `data4/splits/samples4.csv` | 是 | 每图一行（含 split；seed 固定 0） |
| `data4/splits/split_manifest4.json` | 是 | 计数/比例/摘要 digest |
| `data4/splits/mapping_report4.md` | 是 | 人读报告：映射、覆盖缺口、重复、异常 |
| `data4/splits/data_sources4.json` | 是 | **人工维护**的来源/许可/引用（prepare 只读） |

## 就位步骤

1. 从 Kaggle 下载 12 类数据集，再解压到 `data4/raw/garbage12/`，使每个细类一个子目录：
   （推荐直接用工具：`python tools/fetch_garbage12.py --zip <zip路径>` 或 `--api`，
   它会自动去掉内层 `garbage_classification/`、跳过 macOS 垃圾并校验 12 类；详见 `docs\16` §1.4）
   `battery/ biological/ brown-glass/ cardboard/ clothes/ green-glass/
    metal/ paper/ plastic/ shoes/ trash/ white-glass/`
2. 核对计数与官方一致后，回填 `data4/splits/data_sources4.json` 的 `url / license_zh /
   citation / download_date / counts_official`（**不要臆造**）。
3. 划分：
   ```powershell
   & C:\Users\13399\anaconda3\Scripts\conda.exe run -n wood python -m clf4.prepare `
       --raw data4/raw/garbage12 --out data4/splits
   ```
   期望：`train≈70% / val≈15% / test≈15%`，跨 split 泄漏 = 0。
4. 训练（见 `docs\29`）：`python -m clf4.train --model <name> --seed <s>`，
   5 模型 × 3 seeds；完成后 `python -m clf4.evaluate` 出 T8–T10 与 F8.x 素材，
   `python -m clf4.export_onnx` 出部署模型。

## 硬约束

- 不要把 12 类数据放进 `data/raw/`：主线 `data.prepare` 会把未知类目录判为错误。
- 12 类与四大类的映射**冻结**在 `clf4/mapping.py`，改动会使全部产物与论文表格失效。
