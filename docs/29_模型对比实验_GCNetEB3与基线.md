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

## 8. 实测结果（2026-10-05；主模型 2/3 seed 完成，基线仍在队列中）

> 数字随队列推进更新；**基线（B3/B0/ResNet50/MobileNetV3）与 12 类附录尚未出结果**，
> 表里没有它们不是因为跑输了。生成命令见 §3 与 docs\34 §4。

### 8.1 域内（garbage12 test，n = 2330，主指标 macro-F1）

| 口径 | accuracy | macro-F1 | macro-P | macro-R | 每 seed 用时 |
| --- | --- | --- | --- | --- | --- |
| gcnet_eb3（2 seeds 均值±std） | 0.9867 ± 0.0036 | **0.9797 ± 0.0075** | 0.9698 | 0.9901 | 1652.8 s |
| gcnet_eb3-s0（单 seed） | 0.9893 | 0.9850 | 0.9780 | 0.9923 | 1806 s |
| gcnet_eb3-s1（单 seed） | 0.9841 | 0.9744 | — | — | — |

每类 F1（s0）：可回收物 0.9929 / 有害垃圾 0.9861 / 厨余垃圾 0.9833 / 其他垃圾 0.9778。

四类极不均衡（可回收物 8 细类 vs 有害/厨余各 1 细类），因此**主指标是 macro-F1**，
accuracy 只作参考——这条在 T8 与论文里都要保持。

### 8.2 阈值标定（T15，val 分位点，目标复核率 10%）

| run | tau_conf | tau_entropy | val coverage | val selective acc | test acc |
| --- | --- | --- | --- | --- | --- |
| gcnet_eb3-s0 | 0.559178 | 1.152632 | 0.900429 | 0.983317 | 0.98927 |
| gcnet_eb3-s1 | 0.555200 | 1.153000 | 0.900429 | 0.986177 | 0.98412 |

部署用的是 **s0** 的阈值（`configs/app.yaml`，`calibrated: true`）。多 seed 标定用
`wire_clf4_config --no-config`（只更 T15，不动 configs）。

### 8.3 跨域（T17）：必须与多数类基线一起读

| run | 域内 acc | TrashNet acc | 多数类基线 | lift | macro-F1 (all4) | macro-F1 (present) |
| --- | --- | --- | --- | --- | --- | --- |
| gcnet_eb3-s0 | 0.9893 | 0.9420 | **0.9472** | **−0.0053** | 0.2429 | 0.4857 |
| gcnet_eb3-s1 | 0.9841 | 0.9367 | **0.9472** | **−0.0106** | 0.2422 | 0.4843 |

必须写进论文的两点：

1. TrashNet 测试集（n = 379）只覆盖 **2 个**大类（可回收物 359 / 其他垃圾 20），
   「全 predict 可回收物」这条**零成本基线就是 0.9472**；两个 seed 的跨域 accuracy
   **都低于它**。因此不能写「跨域只降 4.7 个点」——那个数是被多数类撑起来的假象。
2. macro-F1 有**两个口径**，报数必须写明：`all4`（absent 类计 0，与 T8 同口径，
   可跨表比较）与 `present`（只对有支持样本的类求平均，**跨域主指标**）。

### 8.4 跨域弃权诊断（T18 / F11）：域外是「更自信地错」

| 指标 | 域内（garbage12 test） | 域外（TrashNet test） |
| --- | --- | --- |
| 弃权率 defer_rate | 0.104（s0）/ 0.091（s1） | 0.148 / 0.124 |
| 错误捕获率 errors_caught_rate | 0.320 / 0.378 | **0.227 / 0.292** |
| mean_conf（对 vs 错） | 0.6690 vs 0.6559（s0） | **0.5735 vs 0.5992**（s0）、**0.5751 vs 0.5768**（s1） |

两个 seed 一致的方向性结论，正是本文「分布偏移下的过度自信」最直接的证据：

- 域内——**错的比对的置信度低**（0.6559 < 0.6690），弃权规则能捞回 32% / 37.8% 的错误；
- 域外——**符号翻转**，错的比对的置信度**更高**，弃权规则反而捞得更少（22.7% / 29.2%）；
- 20 张 `residual`（其他垃圾）图里只有 25% 被弃权，其余 15 张**自信地判成可回收物**。

> 覆盖缺口提醒：TrashNet 不含 有害/厨余 两类，T18 里这两类的 per-class 值是 `null`
> 而不是 0——**不要写成「模型在有害垃圾上 0 分」**。

### 8.5 复现（三条命令）

```powershell
& $py -m clf4.evaluate
& $py -m tools.eval_clf4_cross --device cpu --workers 0 --selective
& $py -m tools.clf4_finalize --dry-run     # 一键收口（含上面两步）
```
