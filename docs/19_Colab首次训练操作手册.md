# Colab 首次训练操作手册（M03 训练冒烟）

- 制定：2026-10-03
- 目的：在 Colab T4 上跑通第一次真实微调，**实测单次耗时**，销掉 `docs\00 §16` 待验证第 5 项
- 前置：Colab T4 已验证可用（2026-10-03：python 3.13.15 / torch 2.11.0+cu130 / Tesla T4 / RAM 13.6 GB）
- 依据：`docs\00 §5.2`（数据注入主路径）、`docs\04 §6.5`（C3）、`docs\16 §2.1`

---

## 0. 为什么只需要传 86 MB（不是 688 MB）

2026-10-03 实测两个脚本的数据依赖：

| 脚本 | 读哪些 split | 需要的数据集 |
| --- | --- | --- |
| `train.finetune`（M03） | 只读 `src_train` / `src_val` | **只有 TrashNet（86.1 MB）** |
| `train.export_logits`（M04） | 按 `--split` 读 | 导 `tgt_*` / `ood_test` 时才需要 RealWaste（688.3 MB） |

所以本次训练冒烟只传 **阶段 A** 的包。RealWaste 留到 M04 全量导出时一起传。

---

## 1. 本机准备（一次性，已完成 ✅）

```powershell
cd D:\wood
$CONDA = "C:\Users\13399\anaconda3\Scripts\conda.exe"
& $CONDA run -n wood python tools\make_colab_bundle.py --stage A
```

产出：`dist\colab_stageA.zip`（**85.4 MB**）

```
sha256 = 280ae158c0892e15bb736720ec2418d4d4bf40e3acc18fa9c198c5a16d2965ab
```

包内结构（解压到仓库根即形成规范布局）：

```
data/raw/trashnet/<6 个类目录>/...      2528 个文件
data/splits/{samples.csv, split_manifest.json, mapping_report.md, data_sources.json}
```

---

## 2. Colab 会话步骤

> 每次开新会话都要从「步骤 1」重来（`/content` 会被清空）。

### 步骤 1｜选 GPU 并确认

运行时 → 更改运行类型 → 硬件加速器 **T4 GPU**。然后：

```python
import torch
assert torch.cuda.is_available(), "没拿到 GPU，重开会话"
print(torch.__version__, torch.cuda.get_device_name(0))
```

### 步骤 2｜把 GitHub token 放进 Secrets（只需一次）

左侧 🔑 图标 → 添加 Secret：

| 名称 | 值 |
| --- | --- |
| `GH_TOKEN` | 你的 GitHub Personal Access Token（**只勾 `repo` 权限**） |

> 仓库是私有的，必须带 token 才能 clone。不要用明文密码，也不要贴到对话里。
> 创建入口：GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → 只勾该仓库的 **Contents: Read**。

### 步骤 3｜clone 仓库

```python
from google.colab import userdata
import os

os.environ["GH_TOKEN"] = userdata.get("GH_TOKEN")
!git clone -q https://{os.environ["GH_TOKEN"]}@github.com/Xie-mingtao/crossdomain-garbage-deferral.git /content/wood
%cd /content/wood
!git log --oneline -1
```

### 步骤 4｜上传数据包并解压到仓库根

左侧 📁 → 上传 → 选 `dist\colab_stageA.zip`。然后：

```python
!sha256sum /content/colab_stageA.zip      # 必须等于 280ae158c0892e15...（与第 1 节核对）
!unzip -q -o /content/colab_stageA.zip -d /content/wood
```

### 步骤 5｜预检（三条，全过再训练）

```python
# ① 划分文件与图片就位
!ls data/splits/
!ls data/raw/trashnet | head
!find data/raw/trashnet -name '*.jpg' | wc -l        # 期望 2527（若含 ds_store 会多）

# ② 包能被导入（模拟 `-m` 的导入路径）
!python -c "import train.finetune, analysis.lib.runlog; print('imports OK')"

# ③ 训练用的 split 行数正确
!python -c "
import csv
rows=list(csv.DictReader(open('data/splits/samples.csv',encoding='utf-8')))
print('src_train', sum(1 for r in rows if r['split_name']=='src_train'))
print('src_val  ', sum(1 for r in rows if r['split_name']=='src_val'))
"
# 期望 src_train 1769 / src_val 379
```

若 ① 的图片数不是 2527，说明解压结构不对（应形成 `data/raw/trashnet/glass/...`）。

### 步骤 6｜正式训练（**本次的核心目的**）

```python
import time
t0 = time.time()
!python -m train.finetune --config configs/train_msp.yaml --seed 0 \
        --raw-root data/raw --splits-csv data/splits/samples.csv \
        --out artifacts/weights
print(f"\n墙上时钟：{(time.time()-t0)/60:.1f} 分钟")
```

配置（`configs/train_msp.yaml`）：EfficientNet-B0 / 224px / 15 epochs / batch 32 / AdamW /
余弦退火 / AMP / 早停 patience 3。**早停生效就提前结束，这很正常。**

### 步骤 7｜立刻把证据下载回本机（会话可能被回收）

```python
import glob, json, shutil, os
os.makedirs('/content/to_download', exist_ok=True)

# 训练日志（计时证据在这里）
for f in glob.glob('train/logs/*.jsonl'):
    shutil.copy(f, '/content/to_download/')
# 权重旁挂 json（含 run_id / config_hash / n_train / n_val）
for f in glob.glob('artifacts/weights/*.json'):
    shutil.copy(f, '/content/to_download/')
# 时长摘要（便于我直接读数）
lines = [json.loads(x) for x in open(glob.glob('train/logs/*.jsonl')[-1], encoding='utf-8') if x.strip()]
from datetime import datetime
p = lambda s: datetime.fromisoformat(s.replace('Z','+00:00'))
print("run_id      :", lines[0].get('run_id'))
print("总耗时(秒)  :", round((p(lines[-1]['ts'])-p(lines[0]['ts'])).total_seconds(), 1))
print("epoch 数    :", sum(1 for r in lines if r['event']=='epoch_end'))
print("是否早停    :", any(r['event']=='early_stop' for r in lines))

shutil.make_archive('/content/to_download', 'zip', '/content/to_download')
from google.colab import files
files.download('/content/to_download.zip')
```

> **注意**：`files.download` 会把 `to_download` 目录里已有的文件也一起打包，属预期。

### 步骤 8｜（强烈建议）顺手验 ONNX 导出路径

本地 torch 是 `2.14.1+cpu`，Colab 是 `2.11.0+cu130`——**版本不同**。`export_logits.py` 用的是
`torch.onnx.export(..., dynamo=False)`，该路径在 torch 2.11 下**尚未验证过**（docs\17 的"本机与
Colab 均验证过"这句话在 Colab 侧其实不成立）。所以趁这次会话把它验掉：

```python
!python tools/check_onnx_roundtrip.py
# 判据：退出码 0；概率最大偏差 < 1e-4；dynamic batch 生效
```

若这一步失败，**M04 会卡住**，请把完整报错发我——那是必须在进入批量导出前解决的问题。

---

## 3. 拿回本机后我要做什么

| 步骤 | 动作 |
| --- | --- |
| 1 | 用 `tools/run_timing.py` 从日志提取总耗时与逐 epoch 均值 |
| 2 | 回填 `docs\00 §8.3`：Python/torch 版本、GPU 名称、单次微调实测耗时、epoch 数 |
| 3 | 销掉 `docs\00 §16` 待验证第 5 项；若实测与"5–15 分钟"偏差 > 2×，重排 §8.3 的 GPU 小时核算 |
| 4 | 记录 torch 2.11 vs 2.14 的差异到 `docs\17` 与风险表 |

你只需把 `to_download.zip` 解压后放到 `D:\wood\_colab_return\`（这个目录我会加进 .gitignore），
或者直接把日志文件内容贴给我。

---

## 4. 常见问题

| 现象 | 原因与处理 |
| --- | --- |
| `samples.csv 不存在` | 步骤 4 解压位置不对；必须解压到 `/content/wood`，形成 `data/splits/samples.csv` |
| 图片数不是 2527 | 同上；检查是否变成 `data/raw/trashnet/trashnet/...` |
| `ModuleNotFoundError: train` | 没在 `/content/wood` 下执行；`%cd /content/wood` |
| `samples.csv 中没有 ["src_train"] 的样本` | 传的是 B 包或旧 samples.csv；用 `tools/make_colab_bundle.py --stage A` 重新生成 |
| clone 失败/要密码 | GH_TOKEN 未设或权限不足；fine-grained token 需勾 **Contents: Read** |
| 训练中途断连 | Colab 闲置回收。重启会话后从步骤 1 重来；产物已下载就没损失 |

---

## 5. 下一步（M04 全量导出，等本次成功后再做）

```powershell
# 本机
& $CONDA run -n wood python tools\make_colab_bundle.py --stage B   # ~775 MB
```

导出会话要求（`docs\00 §5.2` 已写死）：**raw 包上传一次 → 同一会话内跑完该 seed 的 5 个 split 导出**，
不允许跨会话攒导出（`/content` 会被清空）。导出命令形如：

```python
for split in ["src_val", "tgt_val", "src_test", "tgt_test", "ood_test"]:
    !python -m train.export_logits --config configs/train_msp.yaml --seed 0 \
            --split {split} --raw-root data/raw --splits-csv data/splits/samples.csv
```

> 冒烟/试跑时务必把 `--out artifacts/_smoke_train` 换成临时目录（例如 `--out /content/_tmp_runs`），
> 避免假产物污染正式的 `artifacts/runs/` 与 `index.csv`（`export_logits.py` 有该保护，但显式给更安全）。
