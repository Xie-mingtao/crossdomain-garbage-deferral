# 44 CLIP 嵌入 kNN 银行与概率级融合

- 版本：`v1.0`（2026-10-07 建立）
- 维护：Codex 产出、学生复核；决策留痕见 `DECISIONS.md` D-44 / D-45 / D-47 / D-48
- 前置：`docs\43_CLIP开集通道与融合评测.md`（零样本通道）、`docs\39_扩样数据集与v3训练池.md`（数据来源）
- 相关实现：`clf4/clip_bank.py`、`tools/clip_bank.py`、`app/clip4.py`、`app/classify4.py`、`tests/app4/test_clipknn.py`

## 1 要解决的问题

零样本 CLIP 把**图像**与**文本**比对，因此能命名训练池外的物体（`不锈钢锅/盆`、`陶瓷碗`），
缺点是它的 4 类判定在未见域只有 **0.6458**（`docs\43`）。原因是"像不像某个词"与
"像不像我训练过的那类东西"是两个不同问题：前者是可命名性，后者是熟悉度。

检索通道补的正是熟悉度：把**训练池里真实照片**的 CLIP 图像向量存成银行，回答
"这张最像库里哪一张"。两条证据互补，且都**零训练成本**。

| 通道 | 回答的问题 | 失效场景 |
| --- | --- | --- |
| `clip`（零样本） | 像不像我认识的那个词 | 物体不在词表、或词的粒度不匹配 |
| `clipknn`（嵌入检索） | 库里有没有近亲（像到什么程度） | 库里没有任何同类照片 |

## 2 方法定义（decision-complete）

- **向量**：CLIP 图像编码器输出，**L2 归一化**；多视图先平均再归一（本库用 `center,center_flip`）。
- **检索**：k 近邻（`k=20`），相似度经温度 softmax 转概率
  `p_i ∝ exp(beta * (sim_i - max_j sim_j))`，`beta=20.0`（相似度空间的逆温度）。
- **投票**：近邻按其 4 类标签加权累加，得 4 类概率，可直接交给与其它通道**同一个**
  `clf4.fuse.fuse_weighted`。
- **每类偏置**：只在**验证域**（`garbage12:val`，n=2,278）上按 macro-F1 拟合，落盘
  `artifacts/clip/bias_clipknn.json`；**禁止在 test 上拟合偏置或选 alpha**。
- **视图一致性**：银行里存的是建库那套视图编码的向量，查询必须用同一套；
  服务侧用独立配置键 `clip_knn_views`（与 `clip_views` 解耦，D-45）。视图集不匹配是
  **最隐蔽的静默失效**——通道在、数值看着正常、精度却塌。

## 3 建库协议

```powershell
$CONDA = "C:\Users\13399\anaconda3\Scripts\conda.exe"
$env:PYTHONIOENCODING = 'utf-8'
# 域内银行（部署用）：训练池的 train 划分
& $CONDA run -n wood python -m tools.clip_bank `
  --bank-from garbage12:train,household30:train,realwaste:train,trashbox:train,trashnet:train `
  --eval-on household30:test --fit-bias-from garbage12:val --views flip `
  --alpha 0.5 --save-bank --bank-out artifacts\clip\bank_clip_live.npz `
  --dump artifacts\clip\bank_live_eval_a05.json --dump-preds artifacts\clip\preds_live_a05.csv
```

约束：

1. **只用 `train` 划分建库**；建库与评测的划分按 `file_sha1` 分组互斥（35,402 组，跨 split 组数 0，见 D-47）。
2. `--limit-per-split` 为**按 split 的固定种子随机子集**（`np.random.default_rng(0)`），
   跨 `default`/`real_world` 子目录**无偏**；`0` = 全量。
3. 编码结果按 split 缓存在 `artifacts/clip/cache/`（键含行数与视图集），可断点续跑。
4. `--alpha` 固定融合权重会额外输出 `fusion_alpha_fixed`（**可部署口径**）；
   不带 `--alpha` 时的 `alpha` 扫描是**在评测域上选的 oracle**，`bank_live_eval*.json`
   里的 `_warning` 字段对此有显式声明，**不得作为系统精度引用**。

## 4 实测数字（两口径并列，禁止只引其一）

评测域固定为 `household30:test`（n=2,332）。该测试集**并非纯合成**：
Kaggle *Recyclable and Household Waste Classification* 的数据结构是
`images/images/<class>/{default,real_world}/`（30 类 × 各 250 张），
因此测试集 = **1,157 张影棚图 `default` + 1,175 张真实场景照片 `real_world`**，
训练集 10,484 = 5,232 + 5,252（D-48）。

| 银行口径 | 建库来源 | n | 零样本 acc | kNN acc | 融合 alpha=0.5 acc / macro-F1 |
| --- | --- | --- | --- | --- | --- |
| **域内（部署）** | 训练池 train 划分（含 household30:train） | 12,350 | 0.6458 | **0.9601** | **0.9322 / 0.9105** |
| **严格未见域** | 仅其它数据集真实照片（garbage12/realwaste/trashbox/trashnet） | 8,350 | 0.6458 | 0.6835 | **0.7007 / 0.6250** |

域内口径的**变体分解**（`bank_live_eval_a05.json`）：

| 变体 | n | 零样本 acc | kNN acc | 融合 alpha=0.5 acc |
| --- | --- | --- | --- | --- |
| `default`（影棚图） | 1,157 | 0.6474 | 0.9637 | **0.9421** |
| `real_world`（真实照片） | 1,175 | 0.6443 | 0.9566 | **0.9226** |

口径解读（论文与模型卡必须照此表述）：

- 域内口径回答"**部署训练池覆盖到的物体**，系统有多准"——建库(train)与评测(test)划分互斥，
  属合法检索，不是泄漏。
- 严格未见域口径回答"**换一个数据集**还有多少"——这是对外泛化的诚实下界。
- 两者**不是同一件事**，任何单引其一的表述都是过度声明。
- alpha 曲线在域内口径下是**宽平台**（alpha∈[0.7,1.0] 时 0.9533–0.9601），
  故部署取 1:3（零样本 : kNN，对齐 alpha≈0.75）而非端点。

## 5 服务接线（D-45）

新增配置键（**必须同时登记进 `app/serve.py` 的 classifier4 白名单**，否则会重演 D-22 的
"配置写了、服务端静默落回默认值"）：

| 键 | 现值 | 说明 |
| --- | --- | --- |
| `clip_knn_enabled` | `true` | 关掉则通道消失，绝不 500 |
| `clip_knn_bank` | `artifacts/clip/bank_clip_live.npz` | 部署银行（域内口径，D-48） |
| `clip_knn_k` / `clip_knn_beta` | `20` / `20.0` | 近邻数与相似度温度 |
| `clip_knn_bias` | `artifacts/clip/bias_clipknn.json` | 验证域拟合的每类偏置 |
| `clip_knn_views` | `center,center_flip` | **必须与建库一致** |
| `fuse_w_clip` / `fuse_w_clipknn` | `0.1250` / `0.3750` | CLIP 家族内 1:3 |

**与重训链的关系（2026-10-07 核对）**：`tools\retrain_v3.ps1` 的 step 7 调
`tools.calibrate_evidence --search-weights --write-config`，该工具**只写**
`fuse_w_coarse / fuse_w_fine / fuse_w_knn`（`calibrate_evidence.py:470-475`），
**不触碰任何 `clip_*` 键**。因此重训链不会把本节的 CLIP 权重或银行路径改回默认值——
这一点必须保持，否则就是 D-22 那类“静默落回默认值”的复发。

不变式（与 D-42 同源）：`clipknn` 只要算出就写进 payload（便于演示与排障），
但**只有权重 > 0 才进 `evidence.channels` 参与投票**；`object_hint` 与词表贴近度门
保持独立于任何融合权重。退化契约：银行缺失/维度不符 → `clip_bank_error` 可观测、
通道消失、绝不 500。

### 5.1 人工确认样本并入 CLIP 证据库（D-49）

`/review` 的人工确认现在**同时**写两个原型库：

- `prototypes.npz`（CNN 1536 维，D-9 / D-37，原路径不变）；
- **`prototypes_clip.npz`（CLIP 512 维，新增）**——来源是 `review_clip_embeddings` 表
  （schema 1.1.0 → **1.2.0**），向量由 `/classify` 在当次请求内顺手落库
  （`record_classification(..., clip_embedding=..., clip_views=...)`）。

`/classify` 的 `clipknn` 通道把**训练库与人工库拼接后同权投票**，并在 payload 里回报
`review_bank_size`（人工向量条数）、`bank_size`（拼接后的总条数）。mtime 热加载：
`/review` 返回后**下一次 `/classify` 立即生效**，无需重启服务。

三条硬化：

1. **宽度不符整库忽略**——人工库宽度 ≠ 训练库宽度时整库不参与，并置
   `review_clip_bank_error`，绝不 500；
2. **空库删文件**——一条 CLIP 向量都没有时**删除** `prototypes_clip.npz`：
   宁可退回训练库，也不许用过期向量投票（`_write_clip_prototypes`）；
3. **按 `sha1` 幂等**——同一张图重复确认是**更新**而非插入。

**边界（必须随能力一起披露）**：这是**检索记忆**，只对"与已确认图片足够接近"的查询
生效，**它不改网络权重**；要让修正泛化到新图片，走 D-14 二级闭环
`tools\retrain_from_reviews.py` 纠正回流再训练。

## 6 端到端实测（真实 HTTP，真实权重）

`tools/probe_classify`（本轮新增，可复用）对**运行中的服务**发真实 multipart 请求：

```powershell
& $CONDA run -n wood python -m tools.probe_classify `
  --url http://127.0.0.1:5080 --pick household30:test --variant real_world --per-category 10
```

2026-10-07 实测（40 张 `real_world` 真实照片，每类 10 张）：

| 结果 | 数 | 说明 |
| --- | --- | --- |
| 正确接受 | **39** | 4 类全对，耗时 1.6–2.1 s/张（CPU CLIP） |
| 弃权转人工 | 1 | 药瓶图 → `无法识别 · 待人工补充`，`hint=药瓶(0.23)`、`clipknn=有害垃圾@0.51` |
| 错误接受 | **0** | —— |
| 总体 top-1 | **97.5%** | 接受口径 39/39 = 100% |

用户现场失败的用例（`artifacts/review/images/38b380f1650f72b3.jpg`，不锈钢盆）：
`decision=accept / 可回收物`、`conf=0.676`、`fine=金属(0.75)`、`hint=不锈钢锅/盆(0.34)`、
`clipknn=可回收物@1.00(n=12350)`、5 条通道全活。**已修复。**

## 7 已知局限（必须随数字一起披露）

1. 域内 0.9601/0.9226 依赖"库里存在同类照片"；库外物体只能靠零样本通道
   （严格未见域 0.7007）。
2. 覆盖缺口（`docs\39`）：废灯管、陶瓷、大骨头/贝壳/榴莲壳、卫生纸/尿不湿**无训练覆盖**；
   废电池、过期药品、油漆桶/杀虫剂仅有代理物。
3. `household30` 的 `real_world` 与用户随手拍同分布，但仍是**该数据集**的拍摄风格，
   不等于任意手机照片。
4. 银行体积随训练池增长（当前 12,350 × 512 float32 ≈ 24 MB），服务启动时全量加载。
5. CLIP 在 CPU 上约为每张 1.6–2.1 s（含 3 视图零样本 + 2 视图检索）。
6. 人工确认经 D-49 进入 CLIP 库后是**检索记忆**（近邻生效），对远离已确认样本的新物体无效；
   泛化只能靠纠正回流再训练（D-14 二级闭环）。

## 8 复现清单

1. 数据集就位（`docs\16`）→ 2. `clf4.prepare` 出 `data4/splits/samples4v3.csv` →
3. §3 命令建库并评测 → 4. 重启服务（`tools\serve_demo.ps1`）→
5. §6 探针验证 → 6. `python -m pytest tests -q`（当前基线 **803 passed / 69 文件**）。

## 9 变更记录

| 日期 | 变更 | 依据 |
| --- | --- | --- |
| 2026-10-07 | 初版：方法定义、建库协议、两口径与变体分解、服务接线、端到端实测、局限 | D-44 / D-45 / D-48 |
| 2026-10-07 | 补 §5.1：D-49 人工确认 CLIP 向量并入 `prototypes_clip.npz`，`clipknn` 拼接投票 + `review_bank_size`；空库删文件 / 宽度不符整库忽略 / 按 sha1 幂等；§7 补检索记忆边界 | D-49 |