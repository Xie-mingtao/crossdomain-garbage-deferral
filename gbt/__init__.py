"""gbt - GB/T 19095-2019 生活垃圾分类四分类语义层 + 三数据集结构化清单。

模块
----
- gbt.taxonomy   四分类语义 (中英文名/语义色/GB/T 依据/投放引导) + 三套冻结映射
- gbt.garbage12  Kaggle Garbage Classification (12 细类) 清单读取
- gbt.trashnet   TrashNet (6 类) 分层划分
- gbt.taco       TACO (COCO 目标检测, 60 类) 对象级/图像级清单

设计约束
--------
1. 本包只读原始数据与 data4/splits/samples4.csv, 只写 data4/splits/** 下自己的产物;
   不触碰 clf4/** (训练队列依赖其冻结映射与 digest) 与 app/**。
2. 映射是冻结的: 改动会使论文表格、模型卡与前端文案失配。改映射必须同步更新
   data4/splits/mapping_report4_taco.md 与 docs/28_四分类映射与第三数据集.md。
3. 规范大类 key 为 recyclable / hazardous / kitchen / residual (另有 unknown 决策态)。
   other 仅作输入别名, 通过 gbt.taxonomy.normalize_coarse4 归一为 residual;
   与历史 clf4.mapping 的 residual 口径完全一致。
4. 概率字典键序固定为 (recyclable, hazardous, kitchen, residual);
   unknown 表示无法识别/待人工确认 (选择性弃权), 不参与 4 类 softmax。

快速开始
--------
    from gbt import taxonomy, garbage12, trashnet, taco

    rows = garbage12.load_rows()                 # 15515 行, 带 coarse4/fine_zh
    rows = trashnet.load_rows()                  # 2527 行 70/15/15
    objects = taco.build_objects()               # 4784 框, 带 coarse4
    images = taco.build_images()                 # 1500 图, 多目标 n_objects
    taxonomy.guidance_for("residual")            # 投放引导 (标题 + 3 步 + 容器色)

一键重建: python -m tools.gbt_build ; 单测: python -m pytest tests/gbt -q
"""

from __future__ import annotations

__all__ = ["taxonomy", "garbage12", "trashnet", "taco", "__version__"]

__version__ = "1.0.0"

from gbt import taxonomy  # noqa: E402  (纯常量, 无副作用)


def __getattr__(name: str):
    """惰性导出数据读取模块, 避免 import gbt 时触碰文件系统/读取 CSV。"""
    if name in {"garbage12", "trashnet", "taco"}:
        import importlib

        return importlib.import_module(f"gbt.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
