# 四分类数据集映射与划分报告（`clf4` 分支）

> 本文件由 `python -m clf4.prepare` 生成，**禁止手工编辑**；来源与许可见 `data4/splits/data_sources4.json`（人工维护，prepare 只读）。

## 1. 数据集来源

- 数据集：Kaggle Garbage Classification（12 细类垃圾图片集）
- 原始根目录：`data4\raw\garbage12`
- 许可：Kaggle 页面 licenseName 原文：Database: Open Database, Contents: © Original Authors（数据库按 ODbL 开放，图片内容版权归原作者；页面要求不得用于商业获利，原作者可要求删除）
- 引用：Kaggle 数据集页未提供正式引用格式。按页面字段（creatorName=Mostafa Mohamed, ownerRef=mostafaabla, v1 2021-01-24）推导的建议引用：Mohamed, M. (2021). Garbage Classification (12 classes) [Dataset]. Kaggle. https://www.kaggle.com/datasets/mostafaabla/garbage-classification 。若需更权威的引用，以数据集页/原作者说明为准。
- 下载日期：2026-10-05（本机落地日：data4/raw/garbage12 创建 2026-10-05；本地 zip 副本 data4/raw/_zips/archive (2).zip LastWriteTime=2026-10-05 13:29:09；精确下载时刻无法从数据本身恢复）

## 2. 大类依据：GB/T 19095-2019《生活垃圾分类标志》

| 大类（key） | 中文 | 本数据集覆盖的子类 |
| --- | --- | --- |
| recyclable | 可回收物 | brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, white-glass |
| hazardous | 有害垃圾 | battery |
| kitchen | 厨余垃圾 | biological |
| residual | 其他垃圾 | shoes, trash |

### 2.1 覆盖缺口（论文与界面必须如实声明）

- **可回收物**：覆盖纸/塑/金属/玻璃/织物等主要可回收材质；复合材料与小型电子废弃物无覆盖。
- **有害垃圾**：仅有『废电池』一个子类；废灯管、过期药品、油漆桶、杀虫剂**无覆盖**，不得声称可识别全部有害垃圾。
- **厨余垃圾**：仅有『生物质』一个子类；大骨头、贝壳、榴莲壳按 GB/T 属其他垃圾，本数据集未单列。
- **其他垃圾**：『旧鞋』按多数城市口径归其他垃圾（存在地区争议，已注明）；卫生纸/尿不湿/烟蒂/陶瓷等无单列子类。

## 3. 计数（12 细类）

| 细类（key） | 中文 | 样本数 |
| --- | --- | --- |
| battery | 废电池 | 945 |
| biological | 生物质（剩饭菜叶果皮等） | 985 |
| brown-glass | 棕色玻璃瓶 | 607 |
| cardboard | 纸板/纸箱 | 891 |
| clothes | 旧衣物 | 5325 |
| green-glass | 绿色玻璃瓶 | 629 |
| metal | 金属 | 769 |
| paper | 纸张 | 1050 |
| plastic | 塑料 | 865 |
| shoes | 旧鞋 | 1977 |
| trash | 其他杂物 | 697 |
| white-glass | 无色玻璃瓶 | 775 |

## 4. 计数（4 大类）

| 大类 | 中文 | 样本数 |
| --- | --- | --- |
| recyclable | 可回收物 | 10911 |
| hazardous | 有害垃圾 | 945 |
| kitchen | 厨余垃圾 | 985 |
| residual | 其他垃圾 | 2674 |

## 5. 划分

- seed=0（固定；五个模型共用同一 test 集）
- 比例目标：train 0.70 / val 0.15 / test 0.15

| split | 样本数 | 占比 |
| --- | --- | --- |
| train | 10855 | 69.96% |
| val | 2330 | 15.02% |
| test | 2330 | 15.02% |
| **合计** | **15515** | 100.00% |

## 6. 数据质量

- 内容重复组（sha1 相同）：**18** 组，其中跨类 **3** 组。
- 跨 split 泄漏组：**0**（必须为 0；不为 0 应停下排查）。

| file_sha1 | 涉及样本 | 细类 | 跨类 |
| --- | --- | --- | --- |
| 0458c404c79911b8 | garbage12:green-glass:2c18add7f8, garbage12:green-glass:46fc2aa369, garbage12:green-glass:7584ab0caa | green-glass | N |
| 04e8693cc43cb61b | garbage12:plastic:38b44ee026, garbage12:white-glass:f38e5e44d8 | plastic, white-glass | Y |
| 0a3f5551af7bafec | garbage12:green-glass:001301cad4, garbage12:green-glass:4fcb27de63 | green-glass | N |
| 2ef4f88bc1778ee0 | garbage12:green-glass:3ad2a47f3e, garbage12:green-glass:655e252cc9 | green-glass | N |
| 39f3e2c673a5e582 | garbage12:clothes:1506b9e6b1, garbage12:clothes:a1e13f22ef | clothes | N |
| 4523ea05ab5063d0 | garbage12:green-glass:7cc1b0c70c, garbage12:green-glass:cabf3bf8d5 | green-glass | N |
| 542a744523d109b2 | garbage12:green-glass:764fbccf70, garbage12:green-glass:dc4c67d2c8 | green-glass | N |
| 57be543c739299b4 | garbage12:green-glass:167b7aff70, garbage12:green-glass:17022f3ea9 | green-glass | N |
| 5cca1d76e11fc894 | garbage12:metal:c2737e554b, garbage12:white-glass:a225dfb50f | metal, white-glass | Y |
| 642caab8cdd5d085 | garbage12:green-glass:540a277163, garbage12:green-glass:ba9823d33e | green-glass | N |
| 657e12eed1b02b48 | garbage12:green-glass:8b429ca4c5, garbage12:green-glass:ca499d0e5e | green-glass | N |
| 75a20f9bc0ea527b | garbage12:plastic:4c40d6da2c, garbage12:white-glass:8aa4375c2b | plastic, white-glass | Y |
| 7e1ccc20a9a924a5 | garbage12:green-glass:570a3eb793, garbage12:green-glass:c8d4094a0f | green-glass | N |
| 8c8f14ed0355278a | garbage12:green-glass:2ec071a9a5, garbage12:green-glass:a71d5b1d86 | green-glass | N |
| c57b6b88a8fe74c8 | garbage12:green-glass:5c6a722d2b, garbage12:green-glass:7893cca648 | green-glass | N |
| c97797f3f41d181c | garbage12:green-glass:05bc139f6c, garbage12:green-glass:aaeea71146 | green-glass | N |
| da1a08caf7fdd2b9 | garbage12:green-glass:b5a361b722, garbage12:green-glass:db755367c3 | green-glass | N |
| ebe0ac2de5697081 | garbage12:green-glass:6352542eb5, garbage12:green-glass:cf821d0b20 | green-glass | N |

> 处置决策见 `data_sources4.json` 的 `data_quality`；本报告只报告不修改。

## 7. 异常

- 检出跨类内容重复 3 组（极可能是数据集固有噪声，见报告 §6）

## 8. 摘要

```json
{
  "n_total": 15515,
  "n_per_split": {
    "val": 2330,
    "train": 10855,
    "test": 2330
  },
  "content_digest": "944efaca8728a173968f69d2f6e1d8ce065ac2924976bb12c2bd1f3a4f83e7d3"
}
```
