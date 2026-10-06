# 33 多目标检测与 TACO（四分类检测支线）

> 目标：让产品在一次拍照里**同时看见多个垃圾物体**，并逐个给出 GB/T 19095-2019 四大类
> （可回收物 / 有害垃圾 / 厨余垃圾 / 其他垃圾）判定与像素框。
> 交付物：`tools/train_detect4.py`、`tools/eval_detect4.py`、`tests/detect4/`、
> 权重契约 `artifacts/clf4/models/detect4_taco.pt`（供 `app/detect4.py` 加载）。
> 训练调度：GPU 由 Lead 统一排队（本支线只做 CPU 冒烟），因此本文所有"实测"数字只来自 CPU 冒烟与单测。

---

## 1. 产品语义与支线边界

| 维度 | 分类支线（clf4） | 检测支线（本文，det4） |
| --- | --- | --- |
| 输入 | 单物体、已裁好的图 | 一张原图，内含 0..N 个物体 |
| 输出 | 4 大类概率（+ 选择性弃权） | 每个物体的像素框 + 4 大类之一（+ 置信度） |
| 数据 | garbage12 / TrashNet | TACO（Trash Annotations in Context） |
| 粒度声明 | 覆盖 12 细类 | 只做 4 大类；细类仍由 clf4 承担 |

分工：det4 负责"在哪、有几个、各自属哪一大类"，clf4 负责"这个瓶子是什么材质/细类"。
两者使用同一套四分类 key（`recyclable / hazardous / kitchen / residual`），前端可共用一个色板。

**不做的事**：不声称"识别全部有害垃圾"（TACO 只覆盖电池与气雾罐，见 §3.3）；不做实例分割（TACO 有
segmentation 标注，本支线只用框）；不训练超出 4 类的多标签分类。

---

## 2. 数据：TACO

- 原始标注：`data4/raw/taco/annotations.json`（COCO 格式：`images` / `annotations` / `categories`），
  图片位于 `data4/raw/taco/batch_1..batch_15/*.jpg`（**1500 张，全部在仓库内，0 缺失**）。
- 规模：**1500 张图 / 4784 个目标框 / 60 个细类**。
- 尺寸：宽高中位数 2448 x 3264，最大 6000 x 5312（原图很大，模型输入统一缩到短边 320，见 §5）。
- 每图框数不均衡：大量"一图一框"，也有多物同框场景（这正是本支线的价值）。
- TACO 另有 `scene_annotations` / `scene_categories`（场景级），本支线不使用。

---

## 3. 类别映射：TACO 60 细类 → GB/T 四大类

### 3.1 映射来源与优先级

1. **`gbt.taxonomy.TACO_TO_COARSE4`**（data-eng 产出的冻结表，含每条映射的依据）；
2. 内嵌回退表 `tools/eval_detect4.TACO_COARSE_FALLBACK`（与 gbt 表逐条一致，由
   `tests/detect4/test_detect4_mapping.py::test_gbt_taxonomy_agrees_with_embedded_fallback` 断言）；
   gbt 不可导入时（独立分发/沙箱）自动生效，保证训练可复现；
3. 可选覆盖：`data4/splits/taco_objects.csv`（data-eng 的逐框清单），若存在且含
   `ann_id` + coarse 列，则**按 ann_id 逐框覆盖**前两级。

代码里映射解析顺序固定为 `3 → 1 → 2`，并把最终来源（`mapping_source`）写进训练日志与评测输出，便于溯源。

> **2026-10-05 对账**：data-eng 已产出 `data4/splits/taco_objects.csv`，列为
> `file_name, cat_id, cat_name, supercategory, coarse4, bbox_x, bbox_y, bbox_w, bbox_h`（4784 行，**无 ann_id**）。
> 因为缺少 ann_id，第 3 级逐框覆盖当前**不生效**，实际生效的是第 1 级 `gbt.taxonomy`；
> 逐条核对显示该文件的 `coarse4` 与冻结表**零分歧**（其中 790 行 `unknown` 与 gbt 的 unknown 完全对应），
> 由 `test_taco_objects_csv_coarse4_agrees_with_taxonomy` 断言。该文件同时被
> `app/detect4.py::evaluate_taco` 当作"COCO 导出式逐框标注"读取（独立用途，见 §8.1）。

### 3.2 unknown 策略：Unlabeled litter / Other plastic → residual（默认）

TACO 里有 2 个类**无法判断材质**：

| 类别 | 框数 | gbt 定性 | 本支线默认处置 |
| --- | --- | --- | --- |
| Unlabeled litter | 517 | unknown（未标注垃圾） | **residual** |
| Other plastic | 273 | unknown（未指明形态/洁净度） | **residual** |

选择 residual（而不是丢弃）的理由：
- 任务规格明确要求 *Unlabeled litter maps to residual*；
- GB/T 19095-2019 的其他垃圾定义就是"除可回收物、有害垃圾、厨余垃圾以外的生活垃圾"，是天然的兜底桶；
- 丢弃会让 790 个框失去训练信号，并可能把"整图只剩未标注垃圾"的图片整体删掉，减少本已稀缺的多物样本。

同时保留 `--unknown-policy drop`：该策略下 unknown 框被丢弃，整图若无剩余框则整图丢弃
（原因：丢框后的"空图"会让 FRCNN 学到"前景缺失"，污染回归目标）。
两种策略都由单测覆盖（`test_resolve_mapping_unknown_policies`、`test_drop_policy_removes_images_without_mapped_boxes`）。

### 3.3 映射结果与类别分布（residual 策略）

| 大类 | 框数 | 出现该类的图片数 | TACO 细类 |
| --- | --- | --- | --- |
| recyclable | 1779 | 835 | Aluminium foil, Other plastic bottle, Clear plastic bottle, Glass bottle, Plastic bottle cap, Metal bottle cap, Broken glass, Food Can, Drink can, Toilet tube, Other carton, Egg carton, Drink carton, Corrugated carton, Glass cup, Glass jar, Plastic lid, Metal lid, Magazine paper, Wrapping paper, Normal paper, Paper bag, Spread tub, Tupperware, Other plastic container, Pop tab, Scrap metal |
| hazardous | **12** | 11 | Battery, Aerosol |
| kitchen | **8** | 7 | Food waste |
| residual | 2985 | 1108 | Aluminium blister pack, Carded blister pack, Meal carton, Pizza box, Paper cup, Disposable plastic cup, Foam cup, Other plastic cup, Other plastic, Tissues, Plastified paper bag, Plastic film, Six pack rings, Garbage bag, Other plastic wrapper, Single-use carrier bag, Polypropylene bag, Crisp packet, Disposable food container, Foam food container, Plastic glooves, Plastic utensils, Rope & strings, Shoe, Squeezable tube, Plastic straw, Paper straw, Styrofoam piece, Unlabeled litter, Cigarette |

映射后的总框数为 1779 + 12 + 8 + 2985 = **4784**（全部标注都有归属，无丢弃）。

> **必须写进论文与界面的限制**：`hazardous` 只有 12 个框（11 张图），`kitchen` 只有 8 个框（7 张图）。
> 15 epoch 的训练**不可能**得到可信的这两类 AP；它们在此数据上只能作为"接口占位"，
> 产品侧的有害/厨余判定必须依赖 clf4 的细类与人工审核闭环，不得宣传为检测能力。

---

## 4. 图片划分（T13）

- **按图划分**（同一张图的所有框只进一个 split），80/20，seed 0：
  1500 张 → **train 1200 / val 300**（`round(1500*0.2)=300`）。
- 先按 `image_id` 升序固定顺序，再用 `random.Random(seed).shuffle` 洗牌，因此**跨进程/跨机器可复现**。
- 丢弃规则：**没有任何已映射框的图片整体丢弃**（在 residual 策略下 TACO 1500 张全部保留，
  丢弃数为 0；drop 策略下会有图片被丢弃，实现已覆盖该分支）。
- 落盘：`artifacts/clf4/tables/T13_detect4_split.csv`

| 列 | 含义 |
| --- | --- |
| image_id | COCO 图片 id |
| file_name | `batch_x/xxxxxx.jpg`（相对 `data4/raw/taco/`） |
| split | `train` / `val` |
| n_boxes | 该图参与训练的框数（已映射） |
| n_recyclable / n_hazardous / n_kitchen / n_residual | 该图各类框数 |

单测保证：无重叠、并集=全集、同 seed 幂等、按图（不按框）划分（`tests/detect4/test_detect4_split.py`）。

---

## 5. 模型与显存

- 结构：`torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(
  weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1)`
- 头部替换：`FastRCNNPredictor(in_features, 5)`，类别顺序固定
  `["background", "recyclable", "hazardous", "kitchen", "residual"]`（id 0 为背景，1..4 为四大类）。
- 输入：模型自带 `GeneralizedRCNNTransform`，`min_size=(320,)`、`max_size=640`；
  TACO 竖图（如 2448x3264）等比缩到约 320x427，横图短边 320、长边不超过 640。
  只缩放、不裁剪、不改宽高比；框坐标经反变换回到**原图像素**，这正是 app 需要的坐标系。
- 选择该骨干的原因：MobileNetV3-FPN 的 320 变体在 8GB 显存上可开到 batch 8，
  且 torchvision 已在本环境内（无需新增依赖/权重转换）；COCO 预训练给出可用的 RPN 先验，小数据微调更稳。
- 显存与批量：默认 `--batch 4`（保守），8GB 卡可试 `--batch 8`；AMP(fp16) 在 CUDA 上自动开启。
  （未在 8GB 卡上实测显存峰值：GPU 由 Lead 排队，本支线不占用。batch 8 OOM 时降回 4 即可。）
- 增强：训练期 50% 水平翻转（图与框同步翻转，单测
  `test_dataset_hflip_keeps_image_and_boxes_consistent` 验证一致性）；
  不做裁剪/颜色抖动——检测任务里颜色是材质线索（如"洁净纸 vs 油污纸"），随机色彩会伤害小类。
- 离线兜底：若 COCO 权重下载失败，明确告警并退化为随机初始化（`--weights none` 亦可显式指定），
  保证无网环境仍可跑通流程与单测。

---

## 6. 训练协议

| 项 | 默认值 | 说明 |
| --- | --- | --- |
| epochs | 15 | 小数据微调；`--epochs` 可覆盖 |
| batch | 4 | 8GB 显存；4-8 均可 |
| optimizer | **SGD** | `momentum=0.9`, `lr=0.005`, `weight_decay=5e-4` |
| scheduler | CosineAnnealingLR | `T_max=epochs` |
| AMP | CUDA 上自动开启 | `torch.amp.autocast("cuda", fp16)` + GradScaler；CPU 上自动关闭 |
| early stop | patience 5 | 监控 **val mAP@0.5**，0 表示关闭 |
| 梯度裁剪 | 关闭 | `--clip-grad 10` 可开 |
| 模型选择 | best val mAP@0.5 | 每次提升即覆盖写 checkpoint（进程被杀也有可用权重） |

### 6.1 为什么默认 SGD(0.005) 而不是 AdamW

- torchvision 官方检测参考实现使用 SGD + momentum 0.9（batch 16 时 lr≈0.02）；
  按线性缩放，batch 4 对应 **0.005**，这是最不容易"莫名发散"的起点。
- 检测头的框回归对梯度尺度敏感，SGD + cosine 在 15 epoch 的小数据微调里更平稳；
  自适应优化器在检测头上前几轮常见 loss 尖峰，需要更细的 warmup 与裁剪。
- AMP(fp16) 下 SGD 无二阶矩的 fp16 交互问题，实现更简单、更可复现。
- **AdamW 1e-4 作为备选保留**（`--optimizer adamw`，默认 lr 自动切到 `1e-4`，weight_decay 仍 5e-4）：
  当 SGD 明显欠拟合或需要更快的头部收敛时使用。
- **诚实声明**：GPU 由 Lead 统一排队，本支线未做 SGD/AdamW 对照实验。若论文需要"哪个更好"的结论，
  必须补 2 组×3 seed 的对照（见 §11），当前不给任何对比数字。

### 6.2 训练循环细节

- 逐 epoch 打印：总 loss 与分解（`loss_classifier / loss_box_reg / loss_objectness / loss_rpn_box_reg`）、
  val mAP@0.5、val 每类 AP、当前 lr、用时；`--print-freq N` 可打印 batch 级 loss。
- 非有限 loss 的 batch 直接跳过并告警（fp16 偶发 NaN 不会毁掉整轮）。
- 逐 epoch 指标另写 `artifacts/clf4/runs/detect4_taco/metrics.json`（含超参、类别计数、每轮曲线），供论文出图。
- CPU 冒烟的 loss 无意义（只跑 1 个 epoch），**不要**把冒烟 loss 写进论文。

---

## 7. 评测协议（自实现，不依赖 torchmetrics）

代码位置：`tools/eval_detect4.py`（`box_iou_xyxy` / `match_predictions` / `voc_ap` /
`evaluate_detections`）。

1. **IoU**：`box_iou_xyxy` 以 xyxy 计算交并比，空输入返回形状正确的零矩阵；
   相切（0）、包含（0.25）、移位（1/3）等边界都有手算断言的单测。
2. **匹配**：每类**独立**匹配。预测按分数降序，逐个与"尚未被占用的、同类、IoU ≥ 0.5 的 GT"中 IoU 最大者配对；
   命中记 TP，否则 FP；每个 GT 只能被匹配一次（重复检测第二个起算 FP）。
3. **AP@0.5**：VOC 全点插值
   `AP = Σ_i (R[i+1] − R[i]) · max_{r' ≥ R[i+1]} P(r')`，
   在全部图片的该类预测上按分数降序累积 TP/FP 得到 PR 曲线；召回分母是该类在整个评测集上的 GT 总数。
4. **报告口径**：表中 P/R 取 **PR 曲线上 F1 最大的工作点**（同时给出该点的 f1）；AP 与阈值无关，
   `--score-thresh`（默认 0.005）只决定进入曲线的最低分，不影响 AP 的极限值。
5. **无 GT 的类**：AP 记为 `nan`，且**不计入 mAP**（否则会被 0 拉低）。TACO 的 hazardous/kitchen
   在 300 张 val 里可能只有 0-2 个框，出现 nan 或 0.0 都是数据事实，不是 bug。
6. **mAP@0.5** = 有 GT 的类的 AP 算术平均（macro）。

产物：

| 文件 | 内容 |
| --- | --- |
| `artifacts/clf4/tables/T14_detect4_map.csv` | 每类一行（ap50/precision/recall/f1/n_gt/n_pred/tp/fp/fn/images_with_gt）+ 末行 `macro`；严格矩形 CSV，可直接 pandas 读 |
| `artifacts/clf4/figures/F9_detect4_pr.png` | 2x2 PR 曲线（每类一格，标注 AP 与 n_gt/n_pred） |

图中**只用英文标签**（recyclable/hazardous/kitchen/residual）：matplotlib 默认字体缺中文会造成豆腐块，
本仓库不假设运行环境装有中文字体；中文说明放在本文与前端，不放图里。

---

## 8. checkpoint 契约与 app 集成

`artifacts/clf4/models/detect4_taco.pt`：

```python
{
  "state_dict": <fasterrcnn_mobilenet_v3_large_320_fpn 的 state_dict，5 类头>,
  "meta": {
    "classes": ["background", "recyclable", "hazardous", "kitchen", "residual"],
    "image_size": 320,
    "model": "fasterrcnn_mobilenet_v3_large_320_fpn",
    "map50": 0.0,             # float，best val mAP@0.5；NaN 落成 0.0 以保证可 JSON 化
    "epochs": 15,             # int，选出最优权重的那一轮
    "trained_at": "2026-10-05T06:27:30Z",
    "code_commit": "64c9059"  # git short hash，未知为 "unknown"
  }
}
```

- `meta` 的键**必须**恰好是上面 7 个（`REQUIRED_META_KEYS`），类型固定；额外信息（映射来源、
  类别计数、逐轮曲线）写在 `metrics.json` / T13 / T14，不塞进 meta，避免下游严格校验被破坏。
- 推理输出（app 加载后）：
  - `boxes`：**原图像素绝对坐标 [x, y, w, h]**（左上角 + 宽高），由 `xyxy_to_xywh` 转换；
  - `labels`：1..4，对应 `meta["classes"][label]`；`scores`：0..1。
- 加载示例（与 `tools/eval_detect4.load_model_from_checkpoint` 等价）：

```python
from tools.eval_detect4 import load_model_from_checkpoint, predict_images

model, meta = load_model_from_checkpoint("artifacts/clf4/models/detect4_taco.pt",
                                         device="cpu", score_thresh=0.3)
for res in predict_images(model, ["demo.jpg"], device="cpu", score_thresh=0.3):
    for det in res["detections"]:           # 已按分数降序
        print(det["class"], round(det["score"], 3), [round(v) for v in det["box_xywh"]])
```

- 建议 app 侧阈值 0.3-0.5（demo 用）；工具默认 `--score-thresh 0.005` 只为算 AP 时保留完整 PR 曲线，
  **不要**把 0.005 直接拿去展示。
- `load_checkpoint` 使用 `torch.load(weights_only=True)`，只含张量/基础类型，不会执行任意代码。

### 8.1 与 app/detect4.py 当前实现的对账（2026-10-05，重要）

`app/detect4.py` 是 app-eng 的实现，目前走的是**另一条路线**，与本支线契约并不相同：

| 项 | 本支线（tools/*detect4.py） | app/detect4.py 当前实现 |
| --- | --- | --- |
| 权重 | `artifacts/clf4/models/detect4_taco.pt`（PyTorch，state_dict + meta） | `artifacts/detect4/detector.onnx`（ONNX，路径可配） |
| 解码 | 直接调用 torchvision FRCNN，并把框反变换回原图 | 只支持 YOLO 风格输出 `(N,6)` 或 `(N,5+C)` + 自实现 NMS |
| 类别顺序 | `["background","recyclable","hazardous","kitchen","residual"]` | `detector_classes` 当前为空，只能给出 `class_<i>` |
| 预处理 | 模型内部 `GeneralizedRCNNTransform`（短边 320 / 长边 ≤ 640，含 ImageNet 归一化） | 占位实现：RGB → /255 → (1,3,H,W)，无 letterbox、无归一化 |
| 无权重时 | — | 单框覆盖全图 + `backend='full_image_fallback'`，并在返回体里如实声明 |

结论：**当前 app 不会加载本支线的 `.pt`**（仓库内没有交叉引用）。要打通，二选一——两者都需要在
`app/**` 内改动，本支线无写权限，需 app-eng 或 Lead 决策：

1. **推荐（改动小）**：app 侧直接加载 `.pt`（`tools.eval_detect4.load_model_from_checkpoint` 已封装好
   5 类头与阈值），预处理保持"原始 RGB → 短边 320 交模型内部处理"，**不要**在 app 侧再做归一化或
   letterbox（模型内部已含），类别名直接用 `meta["classes"][label]`，框已是原图像素 [x,y,w,h]；
2. 或由本支线补一个 ONNX 导出工具（**超出 task-4 写作用域**，需 Lead 新开任务）：导出时必须把
   transform 一并导出，并把输出整理成 `(N,6)=[x1,y1,x2,y2,score,cls]` 才能被 app 的 YOLO 解码器消费。

在打通之前，联调只能证明"契约与工具正确"（本支线单测 + 冒烟 + 评测 CLI），不能声称端到端可用。

---

## 9. 命令手册

```powershell
$py = "D:\wood\_venv\gpu\Scripts\python.exe"

# 1) CPU 冒烟（1 epoch / 12 图 / batch 2，产物带 _smoke 后缀，不覆盖正式产物）
& $py -m tools.train_detect4 --smoke --device cpu

# 2) 正式训练（GPU 由 Lead 统一排队；batch 4-8）
& $py -m tools.train_detect4 --device cuda --epochs 15 --batch 4 --seed 0

# 3) 只用一部分数据快速验证链路
& $py -m tools.train_detect4 --device cuda --limit 200 --epochs 3

# 4) 在 val 划分上评测 checkpoint（写 T14 + F9，打印每类 P/R/AP@0.5 与 mAP）
& $py -m tools.eval_detect4 --ckpt artifacts/clf4/models/detect4_taco.pt --device cuda

# 5) 对任意图片目录做无 GT 推理（打印每张图检测数与最可信 det）
& $py -m tools.eval_detect4 --ckpt artifacts/clf4/models/detect4_taco.pt --images D:\demo_shots --no-figure

# 6) 单测
& $py -m pytest tests/detect4 -q
```

全部 CLI 标志（训练）：`--device --epochs --batch --seed --limit --smoke --out --raw --ann`
（另有 `--out-dir --objects-csv --split-csv --table --figure --log-json --unknown-policy --val-frac
--optimizer --lr --momentum --weight-decay --patience --weights --min-size --max-size --score-thresh
--iou --eval-batch --workers --threads --clip-grad --no-amp --no-hflip --print-freq --report/--no-report`）。
评测：`--ckpt --device --ann --raw --objects-csv --split-csv --split --limit --score-thresh --batch
--images --out-dir --table --figure --no-figure --seed --unknown-policy`。

退出码：0 成功；2 输入/配置非法（如 annotations.json 缺失、checkpoint 缺 meta 字段）；1 未预期异常。
**冒烟命名规则**：`--smoke` 时所有产物自动加 `_smoke`（`detect4_taco_smoke.pt /
T13_detect4_split_smoke.csv / T14_detect4_map_smoke.csv / F9_detect4_pr_smoke.png`），
防止 1 epoch 的假权重覆盖 GPU 训练产物、误导 `app/detect4.py`。

---

## 10. 冒烟与验收记录（2026-10-05，CPU）

### 10.1 验收项 1：CPU 冒烟训练

```powershell
& D:\wood\_venv\gpu\Scripts\python.exe -m tools.train_detect4 --smoke --device cpu
```

实测（退出码 **0**，总耗时 **19.0 s**，5 个 train step / 2 张 val 图；COCO 权重已在本地缓存）：

```text
TACO det4: device=cpu optimizer=sgd epochs=1 batch=2 limit=12 amp=False
mapping_source=gbt.taxonomy unknown_policy=residual objects_csv=none
boxes: ann=4784 kept=4784 dropped=0
images: total=12 train=10 val=2 missing_on_disk=0
train box counts {'recyclable': 20, 'hazardous': 1, 'kitchen': 0, 'residual': 5}; val box counts {'recyclable': 4, 'hazardous': 0, 'kitchen': 0, 'residual': 1}
split -> artifacts\clf4\tables\T13_detect4_split_smoke.csv
model=fasterrcnn_mobilenet_v3_large_320_fpn lr=0.005 momentum=0.9 wd=0.0005 amp=False clip_grad=0
[epoch 1/1] loss_box_reg=0.4720 loss_classifier=0.9829 loss_objectness=0.0731 loss_rpn_box_reg=0.0224 total=1.5503 val_mAP@0.5=0.2896 lr=0 steps=5 12.1s
  val per-class AP@0.5: recyclable=0.329 hazardous=nan kitchen=nan residual=0.250
best_epoch=1 best_val_mAP@0.5=0.2896 epochs_run=1 total_time=19.0s
checkpoint -> artifacts\clf4\models\detect4_taco_smoke.pt
checkpoint meta: {"classes": ["background", "recyclable", "hazardous", "kitchen", "residual"], "image_size": 320, "model": "fasterrcnn_mobilenet_v3_large_320_fpn", "map50": 0.2895833333333333, "epochs": 1, "trained_at": "2026-10-05T06:27:30Z", "code_commit": "64c9059"}
```

结论：**链路正确**——标注→映射（gbt.taxonomy）→按图划分→FRCNN(5 类) 前向/反向→val AP→checkpoint 落盘。
文件：`detect4_taco_smoke.pt` 76,066,685 B（76 MB，5 类头已含在 state_dict 中）。
**冒烟 loss 与 mAP=0.2896 只来自 2 张 val 图，无任何科研含义，禁止引用。**

### 10.2 验收项 2：单测

```powershell
& D:\wood\_venv\gpu\Scripts\python.exe -m pytest tests/detect4 -q --basetemp=D:\wood\.tmp\py-det
```

实测（2026-10-05 复跑）：**40 passed，0 failed，0 error，退出码 0**（映射 11 / 划分 6 / 指标 9 / 核心 14），覆盖：
- 映射：60 类完整性、与 `gbt.taxonomy` 逐条一致、内嵌回退表与 annotations.json 60 类名对齐、
  unknown 策略、逐框 xywh→xyxy 手算、整图丢弃、`taco_objects.csv` 覆盖优先级、
  与 data-eng 的 `taco_objects.csv`（4784 行 `coarse4`）零分歧对账；
- 划分：按图 80/20、seed 幂等、无重叠、T13 往返一致、真实 TACO 上 1200/300；
- 指标：IoU（相切/包含/1/3）、贪心一 GT 一匹配、VOC AP 手算四例、端到端 mAP=0.75 精确比对、
  阈值敏感性、`nan` 类不计入 mAP；
- 核心：5 类头、320 输入、数据集与框契约（含越界夹取、hflip 图框一致）、checkpoint 契约与装载、
  缺 meta 字段报错、单 batch 训练与推理、T13/T14/F9 产物名与 _smoke 后缀、T14 表格形状、F9 PNG 落盘。

注 1（并发 basetemp）**：本仓库 `pytest.ini` 固定 `--basetemp=.pytest_tmp`，而多个协作者会并发跑 pytest，
pytest 在会话开始时会清空该 basetemp，导致正在运行的会话临时文件被删（实测踩到 PIL FileNotFoundError 与 fixture ERROR）。
两道防线：(a) 按 Lead 要求运行时带 `--basetemp=D:\wood\.tmp\py-det`；(b) `tests/detect4/conftest.py` 提供
`tmp_dir` 夹具，把测试临时目录放到 `.tmp/det4_tests/<uuid>`，与任何共享 basetemp 彻底解耦——即使别人清空了
`.pytest_tmp`，本套单测也不会假失败。

注 2（环境 quirk）**：本机 pytest 8.3.4 输出的末尾**不打印** `N passed` 汇总行（只到 warnings summary 与
`-- Docs:`），且始终有 `.pytest_cache` 的 WinError 5 告警（PytestCacheWarning，环境已有问题）。
因此"绿"的判定依据是：进度条 100%、无 F/E 标记、退出码 0；测试条数由 AST 统计给出 40。

### 10.3 验收项 3：评测 CLI（用冒烟权重跑通，产物带 _smoke 后缀避免污染正式表）

```powershell
& $py -m tools.eval_detect4 --ckpt artifacts\clf4\models\detect4_taco_smoke.pt ^
    --split-csv artifacts\clf4\tables\T13_detect4_split_smoke.csv ^
    --table artifacts\clf4\tables\T14_detect4_map_smoke.csv ^
    --figure artifacts\clf4\figures\F9_detect4_pr_smoke.png --device cpu
```

实测（退出码 0）：

```text
split=val  n_images=2  IoU=0.50
class               P        R     AP@0.5    n_gt   n_pred     TP     FP     FN
recyclable     1.0000   0.2500     0.3292       4       25      3     22      1
hazardous      0.0000   0.0000        nan       0       20      0     20      0
kitchen        0.0000   0.0000        nan       0       20      0     20      0
residual       0.2500   1.0000     0.2500       1       21      1     20      0
mAP@0.5 (macro over classes with GT) = 0.2896
table -> artifacts\clf4\tables\T14_detect4_map_smoke.csv
figure -> artifacts\clf4\figures\F9_detect4_pr_smoke.png
```

T14 内容（严格矩形，`macro` 行给出 mAP；无 GT 的类记 `nan`）：

```text
class,class_id,ap50,precision,recall,f1,n_gt,n_pred,tp,fp,fn,images_with_gt
recyclable,1,0.329167,1.0000,0.2500,0.4000,4,25,3,22,1,2
hazardous,2,nan,0.0000,0.0000,0.0000,0,20,0,20,0,0
kitchen,3,nan,0.0000,0.0000,0.0000,0,20,0,20,0,0
residual,4,0.250000,0.2500,1.0000,0.4000,1,21,1,20,0,1
macro,-1,0.289583,,,,,,,,,
```

### 10.4 尚未执行（依赖 GPU 队列）

| 项 | 状态 | 说明 |
| --- | --- | --- |
| 15 epoch 正式训练 | 待 Lead 调度 | 命令见 §9；产出正式 `detect4_taco.pt` 与无后缀 T13/T14/F9 |
| SGD vs AdamW 对照 | 未做 | 论文若需要结论必须补 2 组×3 seed |
| 8GB 显存峰值实测 | 未做 | 由 GPU 训练时记录 |

---

## 11. 局限、风险与后续

1. **类别极端不均衡**（residual 2985 : hazardous 12 : kitchen 8）：这两类的 AP 不可信。
   后续可选：(a) 用项目已有的 synth 工具把少数类小目标合成贴到 TACO 图上；
   (b) demo 中把检测结果作为"定位 + recyclable/residual 判据"，hazardous/kitchen 交给 clf4 + 审核闭环；
   (c) 对含少数类的图片过采样——会改变 val 分布，必须同步记录。
2. **检测 ≠ 细类**：模型只会说"可回收物"，不会说"PET 瓶"。产品文案不要越界。
3. **TACO 域偏移**：TACO 多为国外户外场景、原图极大；国内桶站近景小目标仍需自采数据微调。
4. **未完成**：完整 15 epoch GPU 训练与正式 T14/F9 由 Lead 在 GPU 队列中执行；
   本文只保证链路正确（冒烟）与指标实现与手算一致（单测）。
5. **小目标**：320 输入下 <32 px 的目标会明显退化；若实测召回偏低，优先试
   `--min-size 480 --max-size 800`（显存占用上升，需降 batch）。
6. **论文可写/不可写清单**：可写"四分类多目标检测工具链、自实现 VOC AP 与单测对齐、类别映射依据"；
   不可写"能识别全部有害垃圾/厨余垃圾"或未做的 SGD vs AdamW 对比结论。

---

## 12. 文件清单

| 路径 | 作用 |
| --- | --- |
| `tools/train_detect4.py` | 训练 CLI（数据→划分→训练→early-stop→checkpoint→可选报告） |
| `tools/eval_detect4.py` | 公共核心（映射/数据集/模型/IoU/AP/表格/图）+ 评测 CLI |
| `tests/detect4/conftest.py` | 独立临时目录夹具（避开多协作者共用 `.pytest_tmp` 被并发清空的坑） |
| `tests/detect4/test_detect4_mapping.py` | 映射 60 类完整性、unknown 策略、逐框几何、整图丢弃、CSV 覆盖 |
| `tests/detect4/test_detect4_split.py` | 按图 80/20、seed 幂等、无重叠、T13 往返 |
| `tests/detect4/test_detect4_metrics.py` | IoU / 贪心匹配 / VOC AP / 端到端 mAP，全部手算对齐 |
| `tests/detect4/test_detect4_core.py` | 5 类头、320 输入、数据集与框契约、checkpoint 契约与装载、单 batch 训练、推理 |
| `artifacts/clf4/tables/T13_detect4_split.csv` | 划分表（训练时写出） |
| `artifacts/clf4/tables/T14_detect4_map.csv` | 每类 P/R/AP@0.5 + macro mAP |
| `artifacts/clf4/figures/F9_detect4_pr.png` | PR 曲线图 |
| `artifacts/clf4/models/detect4_taco.pt` | 权重契约（训练产出，app/detect4.py 消费） |

## 13 T29 检测引导分类消融（2026-10-06，**负结果**）

### 13.1 动机

线上服务把**整张图**送进四分类头；检测器另跑一路，只用于前端展示多目标框。若照片里
目标只占一小块（桌面、地面、多物体场景），背景可能主导分类输出。因此有必要回答：
**把检测框裁出来再分类，是否比整图分类更准？**

### 13.2 方法（`tools/eval_cascade.py`）

对每个评测样本：跑检测器 → 取**最高分且面积占比 ≥ 2%** 的框 → 外扩 8% 裁剪 →
分别对「整图」与「裁剪图」跑四分类头与 12 细类头 → 按 D-25 权重（0.25 / 0.50）融合 → 比准确率。
检测不可用、框过小或框面积不达标时**退回整图**，因此该消融不会因为漏检而变差；
`n_fallback_full` 即退回次数。产物：`T29_cascade.json` / `T29b_cascade_taco.json`（+ `_rows.csv` 逐图明细）。

### 13.3 实测

| 数据集 | n | 用框 / 退回全图 | 融合·整图 | 融合·裁剪 | 修好 | 弄坏 | 预测一致率 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| RealWaste test（单物体、居中） | 713 | 606 / 107 | **0.9719** | 0.9341 | 6 | 33 | 0.9453 |
| TACO val@1（杂乱场景裁片） | 539 | 331 / 208 | **0.8033** | 0.7978 | 18 | 21 | 0.9239 |

分通道同样一致：RealWaste 上 coarse 0.9551 → 0.9032、fine 0.9677 → 0.9369；
TACO 上 coarse 0.7681 → 0.7625、fine 0.7699 → 0.7644。

### 13.4 结论（D-29）

**不采用检测引导裁剪。** 两个数据集上裁剪都不优于整图，且在最相关、最干净的
单物体基准（RealWaste test）上**下降 3.8 个百分点**（弄坏 33 例 vs 修好 6 例）；
在杂乱场景（TACO）上也只是持平（修 18 / 破 21）。

原因不是「裁剪」这个概念错，而是**当前检测器不够准**：`detect4_taco.pt` 的
mAP@0.5 macro 仅 0.1761（`kitchen` 类 AP=0.000，测试集只有 2 个 GT），
框的位置误差 > 裁剪带来的背景抑制收益，同时裁掉了 RealWaste 这类单物体照片中
有助于判别的部分上下文。

因此检测器在本系统中的定位是**定位与引导**（框出目标、给出投放建议、支撑界面多目标展示），
**不参与分类决策**。若将来检测器 mAP 提升到明显高于分类头的水平，可用本脚本原样复测。

### 13.5 复现

```bash
python -m tools.eval_cascade --dataset realwaste_split --split test --out artifacts/clf4/tables/T29_cascade.json
python -m tools.eval_cascade --dataset taco --split val --out artifacts/clf4/tables/T29b_cascade_taco.json
```

**声明**：以上是单次运行的一次性观测，不做显著性检验，不构成统计结论；
逐图明细已在 `T29*_rows.csv` 中公开，可复核。