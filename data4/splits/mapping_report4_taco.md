# TACO 第三数据集映射报告 (60 类 -> GB/T 四大类, 对象级)

> 本文件由 python -m gbt.taco 生成, 禁止手工编辑; 类别->大类映射的权威定义在 gbt/taxonomy.py (冻结)。

## 1. 数据概览

- 图像: **1500** 张 (batch_1 ~ batch_15), 磁盘文件核对: 100% 存在
- 标注框: **4784** 个 (COCO annotations)
- 类别: **60** 个 (其中零标注类别 1 个)
- 含 >=2 个目标的图像: **890** 张 (59.3%), 单图最多 **90** 个目标
- 许可: CC BY 4.0 (来源 https://zenodo.org/records/3242434 (DOI 10.5281/zenodo.3242434); code repo https://github.com/pedropro/TACO (MIT)); annotations.json 内 licenses 字段为空数组, 许可以发布页为准
- 引用: Proença, P. F., & Simões, P. (2020). TACO: Trash Annotations in Context for Litter Detection. arXiv preprint arXiv:2003.06975.

## 2. 类别计数与四分类映射

| id | 类别 (cat_name) | 超类 (supercategory) | 目标数 | coarse4 | 中文 | 判定理由 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | Aluminium foil | Aluminium foil | 62 | recyclable | 可回收物 | 金属箔; 洁净铝箔属可回收金属, 油污严重时应改投其他垃圾。 |
| 1 | Battery | Battery | 2 | hazardous | 有害垃圾 | GB/T 有害垃圾小类明确包含电池。 |
| 2 | Aluminium blister pack | Blister pack | 6 | residual | 其他垃圾 | 铝塑复合泡罩包装, 材质难以分离。 |
| 3 | Carded blister pack | Blister pack | 1 | residual | 其他垃圾 | 纸塑复合卡纸泡罩, 复合材料。 |
| 4 | Other plastic bottle | Bottle | 50 | recyclable | 可回收物 | 瓶状硬质塑料容器, 回收价值高。 |
| 5 | Clear plastic bottle | Bottle | 285 | recyclable | 可回收物 | 透明塑料瓶 (PET 等), 典型可回收物。 |
| 6 | Glass bottle | Bottle | 104 | recyclable | 可回收物 | GB/T 可回收物小类明确包含玻璃。 |
| 7 | Plastic bottle cap | Bottle cap | 209 | recyclable | 可回收物 | 硬质塑料瓶盖。 |
| 8 | Metal bottle cap | Bottle cap | 80 | recyclable | 可回收物 | 金属瓶盖, 属可回收金属。 |
| 9 | Broken glass | Broken glass | 138 | recyclable | 可回收物 | 玻璃材质属可回收物; 应包裹后投放以免划伤 (镜面/陶瓷等非容器玻璃各地口径不一)。 |
| 10 | Food Can | Can | 34 | recyclable | 可回收物 | 金属食品罐。 |
| 11 | Aerosol | Can | 10 | hazardous | 有害垃圾 | 压力罐体多残留化学品/推进剂, 按有害垃圾处理。 |
| 12 | Drink can | Can | 229 | recyclable | 可回收物 | 金属饮料罐。 |
| 13 | Toilet tube | Carton | 5 | recyclable | 可回收物 | 纸芯筒, 纸类。 |
| 14 | Other carton | Carton | 93 | recyclable | 可回收物 | 纸板/纸盒。 |
| 15 | Egg carton | Carton | 11 | recyclable | 可回收物 | 纸浆蛋盒, 纸类 (发泡蛋盒应改投其他垃圾)。 |
| 16 | Drink carton | Carton | 45 | recyclable | 可回收物 | 纸基复合饮料盒, 洗净压扁后可回收。 |
| 17 | Corrugated carton | Carton | 64 | recyclable | 可回收物 | 瓦楞纸箱。 |
| 18 | Meal carton | Carton | 30 | residual | 其他垃圾 | 一次性餐盒, 多被油污污染。 |
| 19 | Pizza box | Carton | 3 | residual | 其他垃圾 | 沾油纸盒不可回收。 |
| 20 | Paper cup | Cup | 67 | residual | 其他垃圾 | 淋膜纸杯, 纸塑复合且多被污染。 |
| 21 | Disposable plastic cup | Cup | 104 | residual | 其他垃圾 | 一次性塑料杯, 低值且常被污染。 |
| 22 | Foam cup | Cup | 13 | residual | 其他垃圾 | 发泡塑料杯, 不可回收。 |
| 23 | Glass cup | Cup | 6 | recyclable | 可回收物 | 玻璃材质属可回收物; 破损后包裹投放。 |
| 24 | Other plastic cup | Cup | 2 | residual | 其他垃圾 | 杯状一次性塑料, 低值。 |
| 25 | Food waste | Food waste | 8 | kitchen | 厨余垃圾 | 食物残渣, 属厨余垃圾。 |
| 26 | Glass jar | Glass jar | 6 | recyclable | 可回收物 | 玻璃罐, 容器玻璃。 |
| 27 | Plastic lid | Lid | 77 | recyclable | 可回收物 | 硬质塑料盖。 |
| 28 | Metal lid | Lid | 10 | recyclable | 可回收物 | 金属盖。 |
| 29 | Other plastic | Other plastic | 273 | unknown | 待人工确认 | 仅写 Other plastic, 未指明形态 (瓶/膜/发泡) 与洁净度, 无法判定可否回收。 |
| 30 | Magazine paper | Paper | 12 | recyclable | 可回收物 | 杂志纸, 纸类。 |
| 31 | Tissues | Paper | 42 | residual | 其他垃圾 | 卫生纸/纸巾水溶性强、纤维短, 不可回收。 |
| 32 | Wrapping paper | Paper | 12 | recyclable | 可回收物 | 洁净包装纸, 纸类。 |
| 33 | Normal paper | Paper | 82 | recyclable | 可回收物 | 普通纸张。 |
| 34 | Paper bag | Paper bag | 27 | recyclable | 可回收物 | 纸袋, 纸类。 |
| 35 | Plastified paper bag | Paper bag | 0 | residual | 其他垃圾 | 淋膜纸袋为纸塑复合, 难以回收。 |
| 36 | Plastic film | Plastic bag & wrapper | 451 | residual | 其他垃圾 | 塑料薄膜, 低值且易污染。 |
| 37 | Six pack rings | Plastic bag & wrapper | 5 | residual | 其他垃圾 | 塑料提环, 低值塑料。 |
| 38 | Garbage bag | Plastic bag & wrapper | 31 | residual | 其他垃圾 | 垃圾袋, 薄膜塑料。 |
| 39 | Other plastic wrapper | Plastic bag & wrapper | 260 | residual | 其他垃圾 | 塑料包装膜。 |
| 40 | Single-use carrier bag | Plastic bag & wrapper | 61 | residual | 其他垃圾 | 一次性塑料袋。 |
| 41 | Polypropylene bag | Plastic bag & wrapper | 3 | residual | 其他垃圾 | 聚丙烯编织袋/包装袋, 多按其他垃圾。 |
| 42 | Crisp packet | Plastic bag & wrapper | 39 | residual | 其他垃圾 | 零食多层复合包装膜。 |
| 43 | Spread tub | Plastic container | 9 | recyclable | 可回收物 | 硬质塑料盒/罐 (PP 等), 洗净后可回收。 |
| 44 | Tupperware | Plastic container | 4 | recyclable | 可回收物 | 耐用塑料保鲜盒。 |
| 45 | Disposable food container | Plastic container | 38 | residual | 其他垃圾 | 一次性餐盒, 多被油污污染。 |
| 46 | Foam food container | Plastic container | 15 | residual | 其他垃圾 | 发泡塑料餐盒, 不可回收。 |
| 47 | Other plastic container | Plastic container | 6 | recyclable | 可回收物 | 箱/盒类硬质塑料容器, 回收价值较高 (未标明为一次性)。 |
| 48 | Plastic glooves | Plastic glooves | 4 | residual | 其他垃圾 | 一次性塑料手套, 低值且易污染。 |
| 49 | Plastic utensils | Plastic utensils | 37 | residual | 其他垃圾 | 一次性塑料餐具。 |
| 50 | Pop tab | Pop tab | 99 | recyclable | 可回收物 | 金属易拉罐拉环。 |
| 51 | Rope & strings | Rope & strings | 29 | residual | 其他垃圾 | 绳索/线材, 纤维混杂, 无回收价值。 |
| 52 | Scrap metal | Scrap metal | 20 | recyclable | 可回收物 | 金属废料, 属可回收物小类 (金属)。 |
| 53 | Shoe | Shoe | 7 | residual | 其他垃圾 | 旧鞋按多数城市口径归其他垃圾 (存在地区争议), 与 garbage12 的 shoes 子类口径一致。 |
| 54 | Squeezable tube | Squeezable tube | 7 | residual | 其他垃圾 | 复合软管 (如牙膏管), 材质复合难以回收。 |
| 55 | Plastic straw | Straw | 157 | residual | 其他垃圾 | 一次性塑料吸管。 |
| 56 | Paper straw | Straw | 4 | residual | 其他垃圾 | 纸吸管多被沾湿污染且常为复合材质。 |
| 57 | Styrofoam piece | Styrofoam piece | 112 | residual | 其他垃圾 | 发泡聚苯乙烯, 不可回收。 |
| 58 | Unlabeled litter | Unlabeled litter | 517 | unknown | 待人工确认 | 类别本身即未标注垃圾, 无法判定材质与处置方式。 |
| 59 | Cigarette | Cigarette | 667 | residual | 其他垃圾 | 烟蒂属其他垃圾。 |

### 2.1 四大类汇总 (对象级)

| coarse4 | 中文 | 目标数 | 占比 | 覆盖 TACO 类别数 | 含该类目标的图像数 |
| --- | --- | --- | --- | --- | --- |
| recyclable | 可回收物 | 1779 | 37.19% | 27 | 835 |
| hazardous | 有害垃圾 | 12 | 0.25% | 2 | 11 |
| kitchen | 厨余垃圾 | 8 | 0.17% | 1 | 7 |
| residual | 其他垃圾 | 2195 | 45.88% | 28 | 966 |
| unknown | 待人工确认 | 790 | 16.51% | 2 | 395 |

### 2.2 无 coarse4 归属的类别 (显式 unresolved)

| 类别 | 目标数 | 理由 |
| --- | --- | --- |
| Other plastic | 273 | 仅写 Other plastic, 未指明形态 (瓶/膜/发泡) 与洁净度, 无法判定可否回收。 |
| Unlabeled litter | 517 | 类别本身即未标注垃圾, 无法判定材质与处置方式。 |

unresolved 目标合计 **790** 个 (16.51%); 下游必须按 unknown 决策态处理 (选择性弃权), 禁止硬塞进四大类。

### 2.3 零标注类别 (有类别定义但本版本无标注)

- Plastified paper bag (映射: residual) —— 检测模型无法学到该类, 评测时不得计入 recall 分母。

## 3. 多目标分布 (本数据集的核心价值: 一张图多个垃圾)

| 每图目标数 | 图像数 | 占比 |
| --- | --- | --- |
| 1 | 610 | 40.67% |
| 2 | 359 | 23.93% |
| 3 | 179 | 11.93% |
| 4 | 98 | 6.53% |
| 5 | 62 | 4.13% |
| 6 | 39 | 2.60% |
| 7 | 31 | 2.07% |
| 8 | 23 | 1.53% |
| 9 | 21 | 1.40% |
| 10 | 12 | 0.80% |
| 11 | 9 | 0.60% |
| 12 | 7 | 0.47% |
| 13 | 8 | 0.53% |
| 14 | 7 | 0.47% |
| 15 | 4 | 0.27% |
| 16 | 1 | 0.07% |
| 17 | 6 | 0.40% |
| 18 | 2 | 0.13% |
| 20 | 5 | 0.33% |
| 21 | 1 | 0.07% |
| 22 | 1 | 0.07% |
| 24 | 2 | 0.13% |
| 25 | 2 | 0.13% |
| 26 | 1 | 0.07% |
| 27 | 1 | 0.07% |
| 28 | 1 | 0.07% |
| 29 | 1 | 0.07% |
| 30 | 1 | 0.07% |
| 37 | 3 | 0.20% |
| 38 | 1 | 0.07% |
| 54 | 1 | 0.07% |
| 90 | 1 | 0.07% |

- 多目标图像 (>=2 个目标): **890** / 1500 (59.3%)
- 单图最多目标: **90** (batch_6/000072.JPG)
- 完整逐图清单见 data4/splits/taco_images.csv 的 n_objects 列 (可直接筛选 >1)。

### 3.1 目标数最多的 20 张图像

| file_name | n_objects | coarse4_set |
| --- | --- | --- |
| batch_6/000072.JPG | 90 | recyclable|residual|unknown |
| batch_8/000021.jpg | 54 | recyclable|residual |
| batch_12/000061.jpg | 38 | recyclable|residual|unknown |
| batch_12/000062.jpg | 37 | recyclable|residual|unknown |
| batch_13/000025.jpg | 37 | recyclable|residual|unknown |
| batch_2/000048.JPG | 37 | recyclable|residual|unknown |
| batch_6/000066.JPG | 30 | recyclable|residual |
| batch_15/000029.jpg | 29 | recyclable|residual|unknown |
| batch_8/000065.jpg | 28 | recyclable|residual|unknown |
| batch_12/000025.jpg | 27 | recyclable|residual|unknown |
| batch_14/000097.jpg | 26 | recyclable |
| batch_12/000024.jpg | 25 | recyclable|residual|unknown |
| batch_8/000014.jpg | 25 | recyclable|unknown |
| batch_12/000026.jpg | 24 | recyclable|residual|unknown |
| batch_7/000049.JPG | 24 | recyclable|residual|unknown |
| batch_8/000053.jpg | 22 | recyclable|residual|unknown |
| batch_10/000034.jpg | 21 | recyclable|residual|unknown |
| batch_13/000054.jpg | 20 | recyclable |
| batch_3/IMG_4941.JPG | 20 | recyclable|residual|unknown |
| batch_6/000057.JPG | 20 | recyclable|residual |

### 3.2 多标签图像 (一张图跨多个 coarse4)

- 跨大类图像: **576** 张 (38.4%); 说明单标签分类器在此数据上必然损失信息, 必须用多目标检测/多标签口径。

| file_name | n_objects | coarse4_set |
| --- | --- | --- |
| batch_1/000008.jpg | 2 | recyclable|residual |
| batch_1/000012.jpg | 2 | recyclable|residual |
| batch_1/000014.jpg | 6 | recyclable|residual|unknown |
| batch_1/000021.jpg | 2 | recyclable|residual |
| batch_1/000022.jpg | 2 | recyclable|residual |
| batch_1/000050.jpg | 2 | recyclable|residual |
| batch_1/000053.jpg | 4 | recyclable|residual |
| batch_1/000054.jpg | 4 | recyclable|hazardous |
| batch_1/000059.jpg | 4 | recyclable|hazardous|residual |
| batch_1/000060.jpg | 2 | recyclable|hazardous |
| batch_1/000062.JPG | 13 | recyclable|residual |
| batch_1/000072.JPG | 3 | recyclable|residual |
| batch_1/000081.JPG | 3 | recyclable|residual |
| batch_1/000083.JPG | 2 | recyclable|residual |
| batch_1/000084.JPG | 4 | recyclable|residual |
| batch_1/000085.JPG | 9 | recyclable|residual |
| batch_1/000087.JPG | 2 | recyclable|residual |
| batch_1/000088.JPG | 4 | recyclable|residual |
| batch_1/000090.JPG | 2 | recyclable|kitchen |
| batch_1/000091.JPG | 2 | recyclable|residual |
| ... | 共 576 张, 其余见 taco_images.csv | |

## 4. 与 meta_df.csv 的交叉核对

- meta_df.csv 行数 4784 / annotations.json 标注记录 4784 (唯一 ann_id 4782 个) / 生成对象行 4784
- 逐条比对口径: 按 (ann_id, file_name, cat_id, bbox) 的**多重集**比较 —— 完全一致: **True** (仅 json 有 0 条, 仅 meta 有 0 条)
- 唯一 id 上的 bbox 不一致 (容差 1e-6): 0 条
- 类别名不一致: 0; 图像尺寸不一致: 0

### 4.1 数据质量: annotations.json 的注释 id 不唯一

- annotations.json 有 4784 条标注记录, 但只有 4782 个唯一 id; 重复 id: 309, 4040
- meta_df.csv 的重复 id 与 json 完全一致: 309, 4040 (忠实镜像)

| 重复 ann_id | 文件 | 类别 | bbox |
| --- | --- | --- | --- |
| 309 | batch_1/000120.JPG | Cigarette | [1822.0, 1026.0, 34.0, 44.0] |
| 309 | batch_10/000000.jpg | Clear plastic bottle | [1370.0, 1291.0, 380.0, 150.0] |
| 4040 | batch_7/000123.JPG | Cigarette | [142.0, 1362.0, 42.0, 100.0] |
| 4040 | batch_8/000000.jpg | Unlabeled litter | [143.0, 1979.0, 44.0, 49.0] |

> 结论与后果: 重复是 COCO 侧 (annotations.json) 固有的, 不是 meta_df 的错误, 也不是浮点取整; 两张表逐条完全一致, 本模块以 annotations.json 为准生成 taco_objects.csv (4784 行, 全量保留)。下游**不得**以 ann_id 作唯一键 (会互相覆盖 2 条记录); 请用 (file_name, bbox) 或行序作键。

### 4.2 数据质量: 少量 bbox 轻微越界

- 越界标注: **7** / 4784 (0.15%), 全部为多边形转 bbox 的取整误差 (x 或 y 为 -1 ~ -1.32 px), 无右下越界、无 w/h<=0。

| file_name | 类别 | bbox (x,y,w,h) | 越界项 |
| --- | --- | --- | --- |
| batch_10/000008.jpg | Plastic film | [1003.0, -1.0, 787.0, 411.0] | y<0 |
| batch_10/000011.jpg | Plastic film | [1408.0, -1.0, 369.0, 471.0] | y<0 |
| batch_11/000008.jpg | Styrofoam piece | [0.0, -1.0, 1352.0, 2364.0] | y<0 |
| batch_11/000077.jpg | Unlabeled litter | [-1.0, 366.0, 198.0, 307.0] | x<0 |
| batch_13/000056.jpg | Normal paper | [799.0, -1.0, 492.0, 484.0] | y<0 |
| batch_14/000048.jpg | Clear plastic bottle | [171.0312, -1.3167, 518.3563, 413.4333] | y<0 |
| batch_15/000078.jpg | Paper bag | [1311.0, -0.5, 286.0, 589.0] | y<0 |

> 处置: taco_objects.csv 保留原始值 (保真, 便于复现论文数字); 训练/可视化前请调用 gbt.taco.clamp_bbox(x, y, w, h, img_w, img_h) 夹回图像范围。

## 5. 与 garbage12 / TrashNet 的口径差异 (必须披露)

- 同样是塑料: 瓶/硬质容器 (Other plastic bottle, Clear plastic bottle, Tupperware) 归 recyclable; 薄膜/袋/杯/一次性餐具 (Plastic film, Garbage bag, Paper cup, Plastic utensils) 归 residual。garbage12 的 plastic 与 TrashNet 的 plastic 均为 recyclable, 指瓶罐类硬质塑料。
- TACO 的 Other plastic / Unlabeled litter 不强行归类, 输出 unknown, 与产品选择性弃权机制一致。
- TACO 无厨余类目 (仅 Food waste 1 类 8 个目标), 厨余垃圾的大类在 TACO 上几乎无监督信号, 跨数据集评测时必须分大类报告。
- 每个 coarse4 的目标数分布: {'recyclable': 1779, 'hazardous': 12, 'kitchen': 8, 'residual': 2195, 'unknown': 790}

## 6. 产物与复现

- data4/splits/taco_objects.csv: 每框一行 (file_name,cat_id,cat_name,supercategory,coarse4,bbox_x,bbox_y,bbox_w,bbox_h)
- data4/splits/taco_images.csv: 每图一行 (file_name,width,height,n_objects,coarse4_set)
- 复现: python -m gbt.taco --out data4/splits

