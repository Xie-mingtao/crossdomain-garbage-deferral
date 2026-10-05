# docs\29 模型对比实验（GCNet-EB3 与四条基线）

> 状态：v1.0（2026-10-05）。实验编号 **E8**，产物编号 **T8–T10 / F8.x**。
> 与主线 E1–E7、45 个 `.npz`、`docs\04` 契约**完全隔离**：本实验不写 `.npz` 产物矩阵、
> 不改温度产物、不进聚合表；独立目录 `artifacts/clf4/`。

## 1. 研究问题（RQ）

| 编号 | 问题 | 判据 |
| --- | --- | --- |
| RQ4-1 | 在 GB/T 四分类任务上，GCNet 全局上下文块能否在**参数增量很小**的前提下超过纯 EfficientNet-B3？ | macro-F1 均值差 + 3 seed 标准差 |
| RQ4-2 | 轻量骨干（B0 / MobileNetV3）与重型骨干（B3 / ResNet50）在本任务上的**精度-代价**折中如何？ | macro-F1 与可训练参数量并列报告 |
| RQ4-3 | 四类不均衡下，不同骨干的**稀有类**（有害/厨余）F1 差异有多大？ | per-class F1（T9）与混淆矩阵（T10） |

> 本实验**不**回答跨域问题（那是主线 E1–E5）；四分类数据集只有单一域，
> 不报 OOD、不报校准/AURC，避免与主线口径混淆。

## 2. 模型规格（decision-complete）

### 2.1 GCNet-EB3（主模型）

- 骨干：`torchvision.models.efficientnet_b3(weights=IMAGENET1K_V1)`，输入 **224×224**。
- **GCNet 全局上下文块**插在 `features` 的 **2/3/4/5/6/7 号子模块之后**
  （224 输入实测输出通道 32 / 48 / 96 / 136 / 232 / 384）；
  0/1 号（通道 40/24）与末端 1536 维块不插，控制开销。
- 块定义：
  ```
  GlobalContextBlock(c, r=16):
      attn = Sigmoid(Conv1x1(c -> max(1, c//16)) -> ChannelLayerNorm -> ReLU -> Conv1x1(-> c))
      out  = x + Conv1x1(c -> c)(x) * attn
  ```
  `ChannelLayerNorm` 对 (C,H,W) 做 LayerNorm，用 (1,C,1,1) 仿射参数显式实现，
  因此对任意 H×W（含 ONNX dynamic 尺寸）都成立。
- 分类头：`AdaptiveAvgPool2d(1) → Flatten → Dropout(0.3) → Linear(1536, 4)`。
- 实测：总参数 **10.97 M**；阶段一可训练 **0.269 M**。

### 2.2 基线

| 模型 | 骨干改动 | 特征维 | 头 |
| --- | --- | --- | --- |
| `efficientnet_b3` | `classifier[1] → Identity` | 1536 | Dropout(0.3) + Linear(1536,4) |
| `efficientnet_b0` | 同上 | 1280 | Dropout(0.3) + Linear(1280,4) |
| `resnet50` | `fc → Identity` | 2048 | Dropout(0.3) + Linear(2048,4) |
| `mobilenet_v3_large` | `classifier[3] → Identity` | 1280 | Dropout(0.3) + Linear(1280,4) |

全部使用 **ImageNet 预训练权重迁移学习**（`IMAGENET1K_V1`；本机已缓存
`efficientnet_b3_rwightman-b3899882.pth` / `resnet50-0676ba61.pth` /
`mobilenet_v3_large-8738ca79.pth` / `efficientnet_b0_rwightman-7f5810bc.pth`，可离线跑）。

### 2.3 两阶段训练协议（统一，所有模型一致）

| 阶段 | 可训练部分 | 轮数 | 优化器 / lr | 说明 |
| --- | --- | --- | --- | --- |
| 一 | GC 块 + 分类头（骨干冻结） | 5 | AdamW(lr=1e-3) | 只训新模块，避免随机头破坏预训练特征 |
| 二 | 全部解冻，**差分 lr** | 20（cosine） | AdamW(骨干 1e-4 / 头 1e-3) | early-stop patience 5 |

- 损失：`CrossEntropyLoss(weight=类权重, label_smoothing=0.1)`；类权重 = 逆频率（`--no-class-weights` 可关）。
- 增强：`RandomResizedCrop(224, scale=(0.7,1.0))` + 水平翻转 + `RandomRotation(15)` + `ColorJitter(0.2,0.2,0.2,0.05)`。
- 评估变换与部署端**逐字一致**：短边 resize 至 `int(S*1.14)` → 中心裁剪 → ImageNet 归一化。
- AMP：训练开启；**评估不开 autocast**（logits 为 fp32，指标可复现）。
- 模型选择：**val macro-F1**（不早停于 accuracy）。test 集**只评一次**。

### 2.4 规模与预算

5 个模型 × 3 seeds（0/1/2）× **固定 split（seed=0）** = 15 runs；
主模型另加 12 类附录实验 3 runs。RTX 4060 Laptop（8 GB）约 **6–10 h**，后台跑。
batch 32；`--num-workers 4`。

## 3. 命令

```powershell
# 全量（含 12 类附录）；--skip-existing 可断点续跑
& $CONDA run -n wood python -m tools.clf4_run_all --seeds 0,1,2 --fine-main --skip-existing

# 单模型单 seed
& $CONDA run -n wood python -m clf4.train --model gcnet_eb3 --seed 0

# 汇总评估（T8–T10 + F8_1..F8_5）
& $CONDA run -n wood python -m clf4.evaluate

# 导出最优模型（opset 17 + dynamic batch，双输出 logits/embedding）
& $CONDA run -n wood python -m clf4.export_onnx --model gcnet_eb3 ^
    --weights artifacts/clf4/runs/gcnet_eb3-s0/best.pt
```

## 4. 产物

| 编号 | 文件 | 内容 |
| --- | --- | --- |
| T8 | `artifacts/clf4/tables/T8_model_comparison.csv` | 每模型：accuracy / macro-F1 / weighted-F1 / macro-P / macro-R 的 mean±std（按 macro-F1 降序） |
| T9 | `artifacts/clf4/tables/T9_per_class_metrics.csv` | 主模型四类的 P / R / F1 / support（seeds 平均） |
| T10 | `artifacts/clf4/tables/T10_confusion_<model>.csv` | 行归一化 + 计数 4×4 混淆矩阵（seeds 求和） |
| T10b | `artifacts/clf4/tables/T10_confusion12_gcnet_eb3.csv` | 12×12（附录） |
| T11 | `artifacts/clf4/tables/T11_review_simulation.json` | 人工审核闭环系统级模拟（`docs\30 §4`） |
| F8_1 | `artifacts/clf4/figures/F8_1_model_comparison.png` | macro-F1 柱状 + 误差棒（主模型橙色高亮） |
| F8_2 | `.../F8_2_confusion_main.png` | 主模型 4×4 归一化混淆矩阵 |
| F8_3 | `.../F8_3_training_curves.png` | 3 seeds 的 val macro-F1 曲线（虚线标 phase1→2） |
| F8_4 | `.../F8_4_per_class_f1.png` | 模型 × 四类 F1 热力图 |
| F8_5 | `.../F8_5_confusion12_appendix.png` | 12 类附录混淆矩阵 |
| 每次 run | `artifacts/clf4/runs/<model>-s<seed>/{best.pt,last.pt,log.json,curves.json,val_logits.npz,test_logits.npz,test_embed.npz}` | 权重 + 逐 epoch 记录 + 预测与画像（不入 git） |

指标公式与 sklearn 的口径对齐由 `tests/clf4/test_clf4_core.py::test_metrics_match_sklearn_when_available`
逐位断言；混淆矩阵行和 = 各类样本数由单测锁定。

## 5. 统计注意事项

- 五个模型共用**同一 test 集**（split seed 固定 0），因此模型间比较可做**配对**检验；
  论文中报 mean±std（3 seeds）并给出逐 seed 值（`T8` 的 `seeds` 列）。
- 3 个 seed 的 std 只反映**训练随机性**，不反映数据不确定性；不得据此宣称显著性。
- **不得**把本实验的 macro-F1 与主线六类的 accuracy 直接比较（类别空间不同）。

## 6. 失败与降级

| 情形 | 动作 |
| --- | --- |
| 6–10 h 预算超期 | 保 `gcnet_eb3` 的 3 seeds；其余基线降为 **1 seed**，论文中显式声明 |
| 某 run 崩溃 | `--skip-existing` 重跑该 run；`run_all_summary.json` 的 `failures` 逐条记录 |
| 四分类数据缺失 | 用 `clf4.synth` 合成数据跑通工程链路，**不得**用它产出任何精度结论 |
| 显存不足（8 GB） | 降 batch 到 16（保持 lr 与 epoch 不变，论文中声明实际 batch） |

## 7. 文献

- Tan & Le, *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*, ICML 2019
- Cao et al., *GCNet: Non-local Networks Meet Squeeze-Excitation Networks and Beyond*, ICCV 2019
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016
- Howard et al., *Searching for MobileNetV3*, ICCV 2019
- 任务侧参考实现：Chhabra, Mao; Lin, Yuan（垃圾图像迁移学习 + GCNet-EB3 组合）

> **"GCNet-EB3" 这一具体组合未检索到单一原始文献**；论文按"**自实现的 GCNet+EB3**"表述，
> 分别引用 GCNet 与 EfficientNet 的原始文献，并说明组合方式由本工作实现。
