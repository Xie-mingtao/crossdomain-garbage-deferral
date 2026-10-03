# mapping_report —— 类别对齐与划分报告

- 生成时间：2026-10-03T02:59:11Z
- 划分种子：`split_seed=0`（与训练种子无关）
- 本文件由 `python -m data.prepare` 生成，**禁止手工编辑**（§4 的来源信息请改 `data_sources.json`）

## 1. 统一类别映射

| 统一标签 | class_id | TrashNet 目录 | RealWaste 目录 | 处理 |
| --- | --- | --- | --- | --- |
| cardboard | 0 | cardboard | Cardboard | 保留 |
| glass | 1 | glass | Glass | 保留 |
| metal | 2 | metal | Metal | 保留 |
| paper | 3 | paper | Paper | 保留 |
| plastic | 4 | plastic | Plastic | 保留 |
| trash | 5 | trash | Miscellaneous Trash | 保留（K1：残余杂项语义对齐，需论文论证） |
| — | — | 无 | Food Organics | 移入 OOD 测试集 |
| — | — | 无 | Vegetation | 移入 OOD 测试集 |
| — | — | 无 | Textile Trash | 移入 OOD 测试集 |

> **K1 声明**：`trash` ↔ `Miscellaneous Trash` 属**类别体系对齐**而非外观对齐，作为局限性写入论文（开题报告 K1）。

## 2. 样本计数

| 数据集 | 可用样本数 | docs\16 基准 | 一致? |
| --- | --- | --- | --- |
| trashnet | 2527 | 2527 | 是 |
| realwaste | 4752 | 4752 | 是 |

| 划分 | 样本数 |
| --- | --- |
| src_train | 1769 |
| src_val | 379 |
| src_test | 379 |
| tgt_val | 717 |
| tgt_test | 718 |
| ood_test | 1165 |
| （目标域未使用） | 2152 |

> **目标域划分说明**：RealWaste 按 0.20/0.20 划出 `tgt_val` / `tgt_test`，剩余 2152 个样本**不参与任何实验**（目标域不训练）；OOD 三类全部进入 `ood_test`。

### 被排除的类（OOD 来源）

| 数据集 | 原始类 | 样本数 |
| --- | --- | --- |
| realwaste | Food Organics | 411 |
| realwaste | Textile Trash | 318 |
| realwaste | Vegetation | 436 |

## 3. 各划分 × 统一类别的样本数

| 划分 | cardboard(0) | glass(1) | metal(2) | paper(3) | plastic(4) | trash(5) | OOD(−1) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| src_train | 282 | 344 | 282 | 430 | 343 | 88 | 0 |
| src_val | 64 | 79 | 61 | 80 | 70 | 25 | 0 |
| src_test | 57 | 78 | 67 | 84 | 69 | 24 | 0 |
| tgt_val | 106 | 89 | 144 | 97 | 180 | 101 | 0 |
| tgt_test | 94 | 79 | 181 | 80 | 197 | 87 | 0 |
| ood_test | 0 | 0 | 0 | 0 | 0 | 0 | 1165 |

> `OOD(−1)` 列即被排除三类的样本（`class_id = -1`），只用于 E6 拒识评测，不参与任何精度/校准指标（docs\07 §11.2）。

## 4. 数据来源与许可

| 数据集 | 来源 URL | DOI | 许可 | 下载日期 | 实测规模 |
| --- | --- | --- | --- | --- | --- |
| RealWaste | https://archive.ics.uci.edu/dataset/908/realwaste | 10.24432/C5SS4G | CC BY 4.0（允许分享与改编，**须署名**） | 2026-10-03 | 4752 张 / 9 类（已实测核对，与官方一致） |
| TrashNet | https://huggingface.co/datasets/garythung/trashnet | — | 上游代码仓库 MIT；数据集本身 README 仅要求「引用本仓库」，无独立数据集许可证 | 2026-10-03 | 2527 张 / 6 类（403/501/410/594/482/137，已实测核对；已删除 macOS 垃圾文件 ._cardboard9.jpg） |

### 引用（正文与参考文献用）

- **RealWaste**：Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G
  - 论文引用：Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning. Information, 14(12), 633. https://doi.org/10.3390/info14120633
- **TrashNet**：Thung, G., & Yang, M. (2016). Classification of Trash for Recyclability Status. CS229 Project Report, Stanford University.

> 本表数据来自 `data_sources.json`（**不随本报告重新生成而丢失**）：`data\splits\data_sources.json`

## 5. 异常与待处理

- ⚠️ 检测到 3 组内容重复（同一 sha1 出现在多个样本，额外重复 3 张，占涉及数据集（trashnet）可用样本的 0.12%）。上游数据集固有噪声，可能造成轻微 train/test 泄漏；决策：保留并如实声明（见 data_sources.json 的 DQ-1）。明细见本报告 §6。

## 6. 内容重复明细（同一 sha1 出现在多个样本）

共 **3** 组。处置决策见 `data_sources.json` 的 `DQ-1`：保留并如实声明，不删除（删任一张都会使类计数偏离官方基准）。

| 组 | sha1 | 涉及样本 | 是否跨类 |
| --- | --- | --- | --- |
| 1 | `5cca1d76e11fc894` | `trashnet/glass/glass115`<br>`trashnet/metal/metal91` | **是** |
| 2 | `04e8693cc43cb61b` | `trashnet/glass/glass176`<br>`trashnet/plastic/plastic152` | **是** |
| 3 | `75a20f9bc0ea527b` | `trashnet/glass/glass389`<br>`trashnet/plastic/plastic332` | **是** |

> **对实验的影响**：跨类重复的样本可能一张进 `src_train`、另一张进 `src_test`，构成轻微数据泄漏。量级极小（见 §5 的比例），不影响任何结论方向，但**必须写入论文的数据小节**。
