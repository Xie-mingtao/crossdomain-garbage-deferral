# 40 新照片域评测与 TTA 消融（T30）

> 状态：v1.0（2026-10-06）。对应工具 `tools\eval_tta.py`；产物
> `artifacts\clf4r\tables\T30_tta_domains.csv` / `.json`、`artifacts\clf4r\logits\*.npz`。

## 1. 为什么单独做这一层

库内 test（`garbage12:test` 0.989、`realwaste:test` 0.969）**不能回答用户真正的问题**：
随手拍的新照片准不准。用户的实拍反馈（不锈钢盆、蛇皮等）全部落在「训练库里没有的
拍摄域/物体」上，而这正是本课题（跨域 + 不确定性）要研究的现象。

因此需要一个**独立、可复算**的评测层：

- 数据源统一走 `data4/splits/samples4v3.csv`（含 `dataset` / `split` 列），
  域选择严格按 `(dataset, split)`，**不会把 train 混进 test**（有单测锁定）；
- 视图口径与**训练 eval / 服务端预处理逐字一致**（有单测逐值对齐 `clf4.data.build_transforms`）。

## 2. 视图口径

| 视图 | 做法 | 与训练口径关系 |
| --- | --- | --- |
| `none` | 短边 resize 至 `int(S*1.14)` → 中心裁剪 S | **完全相同**（单测锁死） |
| `hflip` | 在 `none` 基础上水平镜像 | 训练期随机翻转的确定性版本 |
| `whole` | 整图直接缩到 S×S，不裁剪 | 不同分布，仅供对照 |

多视图时对 **logits 求均值**再 softmax（标准 TTA 口径）。

## 3. 必须先说清的一个坑：PIL 默认重采样是 BICUBIC

本工具第一版 `_resize_shorter` 写成了 `img.resize((w, h))`，漏掉显式滤波器。
`PIL.Image.resize` 的**默认重采样是 BICUBIC**，而 torchvision `Resize(int)` 走
`PIL.BILINEAR`。后果：同一张图最大像素差 **43/255**，与训练口径不一致，
新照片数字**全部作废**。

- 发现方式：`test_view_tensor_matches_training_eval_preprocess` 逐值对齐断言直接失败。
- 修复：显式 `img.resize(size, Image.BILINEAR)`；测试现为 7/7 绿。
- 结论：**凡是复刻训练预处理的代码，必须显式写滤波器**，并且必须有逐值对齐的单测。

（顺带核验：服务端 `app\serve.py::preprocess_image` 与训练 eval 张量
**逐值一致（maxdiff = 0.0）**，这条链路没有问题。）

## 4. 基线实测（D-21 模型 `gcnet_eb3-s0`，未加 v3 数据）

修正预处理后重测（`--views` 对照，batch 32，RTX 4060）：

| 域 | 视图 | n | Accuracy | macro-F1 |
| --- | --- | --- | --- | --- |
| household30:test | none | 2332 | **0.6732** | 0.4991 |
| household30:test | hflip | 2332 | 0.6715 | 0.5052 |
| household30:test | none+hflip | 2332 | 0.6724 | **0.5076** |
| trashbox:test | none | 196 | **0.3878** | 0.2428 |
| trashbox:test | hflip | 196 | 0.3776 | 0.2341 |
| trashbox:test | none+hflip | 196 | 0.3878 | 0.2412 |

逐类召回（household30:test, `none`）：可回收物 0.95 / 有害垃圾 0.29 / 厨余垃圾 0.39 /
其他垃圾 0.24。

**读法（重要）**：

1. 「新照片」上旧模型只有 0.67，且**失败模式是严重的类先验偏置**——可回收物召回 0.95，
   其余三类 0.24–0.39。根因是训练池里可回收物占 60.9%（17,463 / 28,696），
   模型学会了「拿不准就答可回收物」。
2. `trashbox:test` 只有 0.39：TrashBox 是真实场景的多类别照片，域差更大，且 v3 池里
   只进了 1,294 张（仍在扩充）。
3. **先验校正（logit adjustment）试过了，不是解药**：`tau=0.25` 时 household30:test
   macro-F1 0.4923→0.5065（+1.4pp）但准确率几乎不动；`tau>=0.5` 会整体倒向有害垃圾
   （准确率掉到 0.14–0.23）。说明**不是决策面偏，而是特征本身没学过这些类**——只能在
   数据与训练上解决。

## 5. TTA 结论：准确率中性、宏 F1 微增，**默认关闭**

- household30:test：`hflip` 相对 `none` 准确率 **−0.17pp**（0.6732→0.6715）、
  macro-F1 **+0.61pp**；`none+hflip` 准确率 −0.08pp、macro-F1 +0.85pp。
- trashbox:test：`hflip` 准确率 −1.0pp，`none+hflip` 与 `none` 持平。
- 成本：推理前向次数 ×2。

在 n=2332 上，±0.9pp 的宏 F1 变化**落在噪声量级内**，而准确率没有收益。
因此 **TTA 默认关闭**（`classifier4.tta` 预留为可选档位），不为了「看起来更复杂」
而引入 2 倍延迟——这与 D-25 / D-29「先测再接线」的纪律一致。

## 6. 下一步（v3 落地后重跑，本文件的数字随之失效）

1. v3（`samples4v3.csv`，37,158 行）训完后，用**同一条命令**重跑本表
   （`--tag T30_v3`），与第 4 节同口径对比；这是「新照片识别有没有真的变好」的唯一依据。
2. 因为 household30 的一半（train 10,484 张）进了训练池，`household30:test` 会从
   「近似域外」变成「同分布留出集」，**必须在论文里如实区分**这两种口径。
3. **真正「从未训过」的证据**要另找完全未进池的数据集（见 docs\41）。