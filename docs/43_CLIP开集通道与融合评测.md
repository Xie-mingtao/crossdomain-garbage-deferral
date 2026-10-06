# 43 CLIP 开集通道、多视图与融合评测（D-39 / D-40 / D-41）

> 状态：v1.0（2026-10-06）。工具：`clf4/prompts4.py`、`clf4/clip_zoo.py`、
> `tools/eval_clip4.py`、`tools/eval_fusion.py`；服务侧 `app/clip4.py` + `app/classify4.py`；
> 单测 `tests/app4/test_clip4.py`（20 例）。产物：`artifacts/clip/*.json`。

## 1. 为什么需要这一层

用户实拍反馈的根因不是「骨干不够强」，而是**闭集分类器的定义域问题**：

- 四分类头只能输出 4 个类，**其中没有「我不知道」这个选项**；
- 训练池里没有的物体（不锈钢盆、陶瓷碗、旧台灯罩…）也必须被塞进某一类，
  表现为「自信地答错」；
- 换更强的 backbone（ViT-B/16 vs B/32）**没有增益**，说明瓶颈是**域差**不是容量。

对策是把「认得出这是什么」与「这属于哪一类」解耦：用 **CLIP 开放词表**给出
**具体物体候选**（可覆盖训练池外的物体），再由词表到 GB/T 四大类的映射给出类别。
即使四分类头不确定，界面也能显示「疑似：不锈钢锅/盆」。

## 2. 词表（`clf4/prompts4.py`）

- 98 个物体 × 4 个英文模板 = **392 条提示**；英文 `en` 入 CLIP，中文 `zh` 仅供展示。
- 覆盖：可回收物 30 / 有害垃圾 19 / 厨余垃圾 21 / 其他垃圾 28。
- 显式包含用户点名但**训练集无覆盖**的物体（废灯管、过期药品、油漆桶、杀虫剂、
  陶瓷碎片、大骨头、贝壳、榴莲壳、卫生纸、尿不湿、不锈钢锅/盆），
  使词表层面的**可命名性**不再受训练池限制。
- **必须同时声明覆盖缺口**：可命名 ≠ 可分类。四分类精度受训练池限制的部分
  由 `/classifier_card` 的 `coverage_gaps` 如实列出，不得声称「可识别全部有害垃圾」。

## 3. 装载（`clf4/clip_zoo.py`）

三条硬约束（都是实测踩出来的）：

1. `clip-by-openai` 1.1 的 `clip.load()` 只接受模型名并**强制下载到 `~/.cache/clip`（C 盘）**
   —— 与本项目「不上 C 盘」的约束冲突，因此必须绕过。
2. OpenAI 官方 `ViT-B-32.pt` 是**在 CUDA 上 trace 的 jit 归档**，直接 `torch.jit.load`
   后前向在纯 CPU 机器上抛 `aten::empty_strided ... CUDA backend`。
   官方 `clip.load(jit=False)` 的解法是**取 state_dict 重建普通模型**，此处照做。
3. 绕开 `clip.load()` 后**预处理也要手工重建**（Resize bicubic → CenterCrop →
   RGB → ToTensor → Normalize），常量与顺序必须与官方逐位一致，否则零样本概率系统性偏移。

## 4. 多视图（D-40）

官方预处理 `Resize(n) + CenterCrop(n)` 对**主体占满画面**的手机近拍照会裁掉物体边缘。
新增 `predict_views()`：在**归一化图像向量空间**取平均（再归一化），视图集合见
`VIEW_SET_*`（`center / full / wide` 及各自 `_flip`）。

**实测（诚实结论）**：多视图在 `household30:test` 上**几乎没有增益**
（6 视图 0.6617 vs 翻转 TTA 0.6608，Δ=+0.0009）。也就是说——
**裁剪不是瓶颈，域差才是**。多视图保留为可选能力（配置 `clip_views`，
默认 `center,full,full_flip`），但论文里**不得**把它写成主要贡献。

## 5. 每类先验偏置（校准）

CLIP 零样本的概率受**文本几何与类别先验**影响，系统性偏向某一类：
实测在 `household30:test` 上有害垃圾 precision 仅 **0.1295（严重过度预测）**。

`tools/eval_clip4.py` 在**验证域**上按坐标上升拟合 4 维加性 logit 偏置，
目标可选 `acc / macro_f1 / balanced`，**默认 `macro_f1`**（类别极不均衡时
accuracy 目标会牺牲小类：实测 acc 目标下 residual 召回塌到 0.053）。

| 拟合域 | 目标 | 评测域 | acc | macro-F1 |
| --- | --- | --- | --- | --- |
| `garbage12:val,trashbox:val` | acc | `household30:test` | 0.6329 | 0.5083 |
| `garbage12:val,trashbox:val` | macro_f1 | `household30:test` | 0.6396 | 0.5488 |
| `household30:val` | macro_f1 | `household30:test` | 0.6608 | 0.6193 |
| `household30:val`（6 视图） | macro_f1 | `household30:test` | 0.6617 | 0.6199 |
| 无偏置（零样本） | — | `household30:test` | 0.4841 | 0.4658 |

> 口径说明：`household30:val` 未参与 `v3` 的训练，但**参与了早停选择**；
> 用它拟合偏置属"常规验证集标定"，但对 `v3` 略偏乐观。CLIP 自身与 `v3` 无关，
> 因此该数字对 **CLIP 通道**是干净的上界估计。

## 6. 融合评测（D-41，`tools/eval_fusion.py`）

输入全部是**已落盘产物**（不重新推理）：run 的 `test_logits.npz` / `test_embed.npz`、
kNN 库、CLIP 缓存 npz、偏置 json；按 `sample_id` 对齐后调用**与服务端同一个**
`clf4.fuse.fuse_weighted`。默认权重取自 `configs/app.yaml` 的线上值，
此时报出的数字可直接引用；`--sweep` 在**评测域本身**上搜权重，其结果是
**oracle 上界**，只能用于说明可提升空间，**不得当作系统精度**。

### 6.1 `household30:test`（n=2332，v3 已见过该域训练集 → 属域内）

| 通道 / 设置 | acc | macro-F1 |
| --- | --- | --- |
| coarse（GCNet-EB3 v3） | 0.9612 | 0.9529 |
| kNN（bank_v3，balanced） | 0.9670 | 0.9520 |
| CLIP（hh:val 偏置） | 0.6617 | 0.6199 |
| **融合（线上权重 0.5/0.25/0.25）** | **0.9631** | **0.9506** |
| oracle 上界（域内搜权重） | — | 0.9609 |

**读法**：域内 CLIP 是**弱通道**，拉低整体（0.9631 < 0.9670）；它的价值在域外。

### 6.2 留一域（LODO）：`household30` **完全不参与训练**

`artifacts/clf4r_lodo/runs/gcnet_eb3-s0lodo_hh`（训练 18212 / 验证 3750，均不含 household30）。
这是本项目对「全新的、训练池外的拍摄域」唯一干净的测量。

| 通道 / 设置 | acc | macro-F1 |
| --- | --- | --- |
| coarse（LODO 监督模型） | 0.5116 | 0.3972 |
| CLIP（hh:val 偏置） | 0.6617 | 0.6199 |
| 融合（0.5/0.25） | 0.6171 | 0.5080 |
| oracle 上界（w_coarse 0.25 / w_clip 0.75） | — | 0.6649 |

**关键结论（必须如实写进论文）**：

1. 监督模型在**未见域**上从 0.9612 崩到 **0.5116**，且几乎全部塌向「可回收物」
   （预测分布 1404/47/302/581 对真值 1329/79/310/614 → 类先验 + 域差双重失配）。
   这正是本课题「跨域 + 过度自信」要研究的现象，**是可报告的负面结果，不是失败**。
2. CLIP 在**同一未见域**上得 **0.6617**，比监督模型高 **15 个百分点**，
   且**能给出物体名**。这解释了为什么它对现场演示是必要的。
3. **70% 在严格未见域上尚未达成**（当前最好 0.6617）。要跨过这条线，
   要么补更多**实拍域**训练数据，要么更强的开放词表模型；两者都在既有约束
   （带宽 / 许可 / 不上 C 盘）之外，故如实标注为**未达成**。

## 7. 服务侧接入（additive）

- `/classify` **一字未改字段语义**；新增 `object_hint`（具体物体名 + cos + 备选）
  与 `evidence.clip` 子块（`probs/label/conf/obj_top/obj_cos/views/bias_applied/model/weight`）。
- 三态决策新增 **词表贴近度门**：`clip_novelty_cos > 0` 且 `obj_cos <` 阈值
  → `unknown` + `reason=clip_novelty_below_threshold`，理由写进 `decision_reason_zh`。
  它补的是 kNN 新颖度门（D-28）的盲区：kNN 只会说"训练池里没有近亲"，
  CLIP 会说"连词表里都对不上"。**默认 0 = 关闭**，需标定后再开。
- 配置键：`clip_enabled / clip_weights / clip_bias / clip_device / clip_topk /
  clip_views / clip_novelty_cos / fuse_w_clip`，全部在 `app.serve.load_app_config` 校验
  （未知视图名、负权重、非法 device 一律 `ConfigError`）。

### 7.1 本轮修掉的两个静默缺陷

1. **`object_hint` 被绑在融合 payload 上**：`_evidence()` 只在「可用通道 ≥ 2」时构造
   payload，于是把 `fuse_w_clip` 设为 0（只想要物体名不参与打分）时，
   **物体名会整体消失**，且不报错。已改为 `_evidence()` 返回 `(payload, probs, clip)`，
   物体名与贴近度门改用独立的 `clip_meta`，与是否融合无关。
2. **偏置从未被应用**：`tools/eval_clip4` 把偏置写在 `fit.bias` 下，
   而 `app/clip4.py::load_bias` 只读顶层 `bias` → 形状检查拿不到值 → **静默不校正**。
   现象是「配置里写着偏置路径，行为却是零样本」。已改为兼容两种落盘格式
   （`_extract_bias`），并补两条单测钉住两种格式与非法形状。
   这属 D-22/D-25/D-32/D-34 同一类「关键路径缺断言、失败被吞」的缺陷。

## 8. 已知限制

- CLIP 权重 338 MB / 335 MB **不入库**（`.gitignore` 排除 `artifacts/clip/*`，
  仅保留 `*.json`），需按本文件的下载说明重建；无权重时通道整体降级为 None，
  主链路行为与 D-37 一致。
- `*_demo.onnx`、`*_smoke` 为未训练权重，**任何精度数字都不得引用**。
- 词表为英文提示；中文仅在界面显示。当前**未做**中文提示的对照实验。
- LODO 的 kNN 通道缺失（`bank_v3` 含 household30 训练集，用它评测会泄漏），
  故 6.2 的融合只含 coarse + CLIP。**补一个不含 household30 的库是未完成项**。
