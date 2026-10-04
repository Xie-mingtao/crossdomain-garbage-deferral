# Kaggle 操作手册（M04 全量导出首选路径）

- 制定：2026-10-04
- 目的：在 Kaggle 上跑完 M04 的 5 个 split 导出（`docs\20` 的 Kaggle 版，细化到可照做）
- 为什么优先 Kaggle：`/kaggle/working` **20 GB 可用且输出可留存**（实测 2026-10-03），
  而 Colab 的 `/content` 会话回收即丢，必须"一个会话内跑完 5 个 split 并立即下载"
- 前置：M03 已跑通（`84f1e7380bfd-s0`，107 秒 / 8 epochs / best val acc 0.9314）
- 相关：`docs\19`（Colab 首训）、`docs\20`（M04 通用手册）、`docs\16 §2.2`（Kaggle 平台信息）

---

## 0. Colab vs Kaggle：本手册为什么存在

| 环节 | Colab | Kaggle | 影响 |
| --- | --- | --- | --- |
| 数据/输出留存 | `/content` 会话回收即丢 | `/kaggle/working` **留存** | Kaggle 可分批，Colab 必须一次做完 |
| 磁盘 | 未记录 | **20 GB**（1% 已用） | 都够（阶段 B 解压约 774 MB） |
| 数据上传 | 直接拖拽 zip（会话级） | **建议做成 Kaggle Dataset**（跨会话复用） | Kaggle 多一步"创建 Dataset"，但只需一次 |
| Secrets | 🔑 侧栏 Secrets | **Add-ons → Secrets** | 名称都叫 `GH_TOKEN` |
| 额度 | 免费档按会话 | **30 h/周** | Kaggle 更可预期 |
| 预装环境 | 含大量 Google AI 包（protobuf 冲突警告） | 较干净 | Kaggle 少一类噪音 |
| GPU | T4 / 15.0 GiB 显存 | T4 / 15.0 GiB 显存 | 无差异 |

---

## 1. 一次性准备（只做一次，之后每次复用）

### 1.1 把 773.8 MB 的数据包做成 Kaggle Dataset

> **不要**走 Notebook 的上传按钮（上限约 20 GB 但上传体验差、且不跨会话）。
> 正确做法是从 Kaggle 网页端创建 Dataset。

1. 打开 https://www.kaggle.com/datasets → **New Dataset**
2. 把本机的 `dist\colab_stageB.zip` 拖进去（上传约 774 MB，视网速可能较久）
3. 标题填 `wood-stage-b-data`，**Visibility 选 Private**
4. 创建后记下它的挂载路径，形如：
   ```
   /kaggle/input/wood-stage-b-data/colab_stageB.zip
   ```
   （`/kaggle/input/<dataset-slug>/<文件名>`）

> **为什么要做 Dataset 而不是每次上传**：做成 Dataset 后，之后每个 Notebook 直接挂载即可，
> 省下每次几百 MB 的上传。**这正是不必重跑 `data.prepare` 的原因**——包内已含
> `data/splits/`（samples.csv 等 4 个文件），与本地 `splits_csv_sha256` 一致。

### 1.2 放 GitHub token 到 Kaggle Secrets

1. Notebook 右侧 **Add-ons → Secrets**（或 https://www.kaggle.com/settings → API → Secrets）
2. **Add secret**：Label = `GH_TOKEN`，Value = 你的 GitHub fine-grained token
   （**只勾该私有仓库的 Contents: Read**）
3. **Attach** 到当前 Notebook

> ⚠️ **不要**把 token 明文写进 Notebook 单元格，也不要贴到任何对话里。
> 上一个 token 就是因为贴到聊天记录而被撤销重发的。

### 1.3 确认账号设置

| 项 | 位置 | 应设为 |
| --- | --- | --- |
| Accelerator | 右侧 Settings → Accelerator | **GPU T4 x2**（或用 `None` 跑纯导出，见 §3 说明） |
| Internet | 右侧 Settings → Internet | **On**（clone 仓库、pip 装包都要） |
| Persistence | 右侧 Settings → Persistence | **Files only**（保留 `/kaggle/working` 输出） |

---

## 2. Notebook 步骤（每次新会话从这里开始）

### 步骤 1｜GPU 与环境自检

```python
import torch
assert torch.cuda.is_available(), "没拿到 GPU：Settings → Accelerator 选 GPU T4 x2"
print(torch.__version__, torch.cuda.get_device_name(0))
!df -h /kaggle/working
```

### 步骤 2｜装 M04 依赖（Kaggle 预装 torch，但**不含** onnx 系列）

```python
!pip -q install onnxruntime onnx onnxscript
!python -c "import onnx, onnxruntime, onnxscript; print('deps OK', onnx.__version__, onnxruntime.__version__, onnxscript.__version__)"
# 期望：onnx 1.23.1 / onnxruntime 1.30.0 / onnxscript 0.7.2
```

### 步骤 3｜挂载数据包并解压

```python
!ls /kaggle/input/                       # 确认能看到你的 dataset slug
!unzip -q -o /kaggle/input/wood-stage-b-data/colab_stageB.zip -d /kaggle/working/wood
!ls /kaggle/working/wood/data/splits/    # 应见 4 个文件
```

> 若 `ls /kaggle/input/` 看不到 dataset：右侧 **Add Data → Your Datasets** 里挂载它。

### 步骤 4｜clone 仓库（拿到 `code_commit` 溯源）

```python
from kaggle_secrets import UserSecretsClient
import os

os.environ["GH_TOKEN"] = UserSecretsClient().get_secret("GH_TOKEN")
!git clone -q https://{os.environ["GH_TOKEN"]}@github.com/Xie-mingtao/crossdomain-garbage-deferral.git /kaggle/working/wood_repo
```

> **注意**：仓库 clone 到 `wood_repo`，数据在 `wood`。二者要合并，见步骤 5。
> Kaggle 的 `!git clone` 需要 Internet=On，否则会失败。

### 步骤 5｜把两者合并成一个完整工作目录

```python
import shutil, os
%cd /kaggle/working

# 把数据放进仓库目录，形成 /kaggle/working/wood_repo/{data,configs,...}
for item in ["data"]:
    src = f"/kaggle/working/wood/{item}"
    dst = f"/kaggle/working/wood_repo/{item}"
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.move(src, dst)

%cd /kaggle/working/wood_repo
!ls
!find data/raw/trashnet -name '*.jpg' | wc -l      # 期望 2527
!find data/raw/realwaste -name '*.jpg' | wc -l     # 期望 4752
!ls data/splits/
```

> 合并原因是 `analysis\lib\config.py` 的 `PROJECT_ROOT` 由**包位置**推导，
> 所以只要在仓库根下执行 `-m`，相对路径就会正确解析。数据必须落在仓库目录内。

### 步骤 6｜预检三条（不过就别继续）

```python
!python -c "import train.finetune, train.export_logits, analysis.lib.runlog; print('imports OK')"
!sha256sum /kaggle/input/wood-stage-b-data/colab_stageB.zip     # 与本机打印的一致
!python -c "
import csv
rows=list(csv.DictReader(open('data/splits/samples.csv',encoding='utf-8')))
for s in ['src_train','src_val','src_test','tgt_val','tgt_test','ood_test']:
    print(f'{s:10s}', sum(1 for r in rows if r['split_name']==s))
"
# 期望 1769 / 379 / 379 / 717 / 718 / 1165
```

### 步骤 7｜C12 ONNX 自检（**必跑**，torch 版本与本地不同）

```python
!python tools/check_onnx_roundtrip.py
# 判据：退出码 0；概率最大偏差 < 1e-4；dynamic batch 生效
```

### 步骤 8｜放权重

M03 的权重是训练产物，不在 git 里。两种方式：

**方式 A（推荐）**：从 Colab 下载过的权重，通过 **Add Data → Upload** 上传为一个私有 Dataset
（如 `wood-weights`），挂载后复制：

```python
!cp /kaggle/input/wood-weights/84f1e7380bfd-s0.pt artifacts/weights/
!ls -la artifacts/weights/
```

**方式 B**：权重丢了就**在 Kaggle 重跑 M03**——只要 **107 秒**：

```python
!python -m train.finetune --config configs/train_msp.yaml --seed 0 \
        --raw-root data/raw --splits-csv data/splits/samples.csv \
        --out artifacts/weights
```
（注意 M03 用 **`--splits-csv`**，M04 用 **`--samples-csv`**，别写错。）

### 步骤 9｜5 个 split 导出（**Kaggle 可分批**，不必一次做完）

```python
import time, os
os.makedirs("artifacts/runs", exist_ok=True)

for split in ["src_val", "tgt_val", "src_test", "tgt_test", "ood_test"]:
    t0 = time.time()
    print(f"\n===== {split} =====", flush=True)
    !python -m train.export_logits --config configs/train_msp.yaml --seed 0 \
            --split {split} --raw-root data/raw --samples-csv data/splits/samples.csv \
            --weights-dir artifacts/weights --out artifacts/runs
    print(f"{split} 用时 {time.time()-t0:.1f} 秒")
```

**关键提醒**
- 命令行换行用 `\` 在 Colab 里是**有效**的（与 PowerShell 不同）；
- `--out artifacts/runs` 会追加 `index.csv` 行；
- ONNX 固定写到 `artifacts/models/`（**不受 `--out` 影响**）；临时试跑加 `--skip-onnx`；
- Kaggle `/kaggle/working` 会留存，**中断了只要重跑未完成的 split 即可**。

### 步骤 10｜验收与打包

```python
!ls -la artifacts/runs/
!python -c "
import csv
rows=list(csv.DictReader(open('artifacts/runs/index.csv',encoding='utf-8')))
print('index.csv 行数:', len(rows))
for r in rows: print(' ', r['run_id'], r['method'], r['split_id'], r['content_digest'][:16])
"

# 逐个复验契约（V1–V11）
!for f in artifacts/runs/*.npz; do python -m analysis.validate_artifact --npz "$f" --strict; done
```

注意：`--strict` 需要 `--samples-csv` 才能做 V10；完整命令：

```python
!python -m analysis.validate_artifact --npz artifacts/runs/<run_id>.npz \
        --samples-csv data/splits/samples.csv
```

### 步骤 11｜把证据打包下载

```python
import glob, shutil, os
os.makedirs('/kaggle/working/to_download', exist_ok=True)
for pat in ['artifacts/runs/*', 'artifacts/models/*', 'artifacts/temperatures/*', 'train/logs/*']:
    for f in glob.glob(pat):
        if os.path.isfile(f):
            shutil.copy(f, '/kaggle/working/to_download/')
print(len(os.listdir('/kaggle/working/to_download')), '个文件')
shutil.make_archive('/kaggle/working/to_download', 'zip', '/kaggle/working/to_download')
```

下载：右侧 **Output** 面板 → 找到 `to_download.zip` → 下载。
（Kaggle 也可用 `Save Version` 持久化整个 `/kaggle/working`。）

---

## 3. 关于 GPU 的说明：**导出阶段其实不需要 GPU**

`export_logits` 只做前向推理，可以在 CPU 上跑（本机已实测退 0）。
所以导出阶段有两条路：

| 路线 | 优点 | 代价 |
| --- | --- | --- |
| Kaggle GPU | 快（`mcd` 的 T=10 次前向并行） | 消耗 GPU 额度（30 h/周） |
| **Kaggle CPU**（Accelerator=None） | **不耗 GPU 额度** | 慢一些，但只跑一次推理 |

**建议**：先按 GPU 跑通 1 个 split，记录耗时；若总耗时在额度内则继续，
否则把剩余 split 改用 CPU 跑（`Settings → Accelerator → None`，然后重启会话）。
45 次导出的 GPU 小时数在 `docs\00 §8.3` 里仍是估算，**这次就能校准**。

---

## 4. 常见问题

| # | 现象 | 原因 | 处置 |
| --- | --- | --- | --- |
| 1 | `ls /kaggle/input/` 看不到 dataset | 没在当前 Notebook 挂载 | 右侧 **Add Data → Your Datasets** 勾选 |
| 2 | `!git clone` 卡住或要密码 | **Internet 未开** | Settings → Internet → On（改后需重启会话） |
| 3 | `UserSecretsClient` 报 secret 不存在 | Secret 没 **Attach** 到本 Notebook | Add-ons → Secrets → 对该 Notebook 打勾 |
| 4 | `unrecognized arguments: --splits-csv` | M04 用 `--samples-csv` | 改参数名（M03 才是 `--splits-csv`） |
| 5 | `ModuleNotFoundError: onnxruntime` | Kaggle 预装 torch 但不含 onnx 系列 | `!pip -q install onnxruntime onnx onnxscript` |
| 6 | `ModuleNotFoundError: train` | 不在仓库根执行 | `%cd /kaggle/working/wood_repo` |
| 7 | `samples.csv 中没有 ["src_train"] 的样本` | 数据没合并进仓库目录 | 见步骤 5，`data/` 必须在仓库根下 |
| 8 | 会话重启后数据丢失 | `/kaggle/working` 默认不持久 | Settings → Persistence → **Files only**；或 `Save Version` |
| 9 | 找不到 ONNX 模型 | 固定写 `artifacts/models/` | 去那里取；`--out` 不含它 |
| 10 | `pip` 报 protobuf 冲突 | 仅 Colab 有（Google AI 包） | Kaggle 一般无此问题；若出现，与本项目无关，**不要降级** |

---

## 5. 完成判据（对应 docs\09 的 C4/C5）

| 判据 | 期望 |
| --- | --- |
| 退出码 | 5 个 split 均 **0** |
| `.npz` 数量 | 5（1 method × 1 seed × 5 splits） |
| V1–V11 | 全部 PASS（内置校验；不合格进 `_quarantine/` 并退 2） |
| `index.csv` | 新增 5 行，`content_digest` 与产物一致 |
| `n` 一致性 | 与 `samples.csv` 的 split 计数逐项相符（防注水，docs\09 §8） |
| ONNX | `artifacts/models/<run_id>.onnx`，偏差 < 1e-4 |

---

## 6. 跑完后回传什么

把 `to_download.zip` 解压到 `D:\wood\_colab_return\`（已 gitignore），我会：
1. 用 `analysis.validate_artifact` 复核全部 `.npz`（含 V10 全比对）；
2. **实测导出耗时**，二次校准 `docs\00 §8.3`（导出部分仍是估算）；
3. 核对 `index.csv` 的 `content_digest`；
4. 确认 5 个 split 的 `n` 与 `samples.csv` 一致；
5. 用 `analysis.temperature` 拟合温度（C6），把 E3 的源域/目标域对比跑起来。
