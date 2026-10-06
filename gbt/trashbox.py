"""gbt.trashbox - TrashBox（17,785 张真实物体照）-> GB/T 四大类映射。

数据来源（网络核实 2026-10-06）
------------------------------
    GitHub  nikhilvenkatkumsetty/TrashBox（~70 star，2.79 GB）
    Kaggle  thanhnt6469/trashbox-train-dataset-subfolders（2.22 GB 镜像，本仓库采用）
    论文    "TrashBox: Trash Detection and Classification using Quantum Transfer Learning",
            IEEE FRUCT'31（Xplore doc 9770922）
    许可    **unknown**：上游 README 未声明 license（仅有 CITATION.cff）。
            按项目规则「未知一律写 unknown，不替用户猜」，仅用于科研/非商业，论文如实披露。

为什么引入
----------
补齐 D-23 暴露的覆盖缺口：**过期药品（medicines）**、**烟蒂（cigarette butt）**、
**喷雾罐（spray cans，对应油漆桶/杀虫剂）**、**废旧金属容器（不锈钢盆/锅类最接近的邻居）**。
这些正是 GB/T 无法从 garbage12/RealWaste/TACO 获得监督信号的类目。

目录约定（只读）
------------
    data4/raw/trashbox/TrashBox_train_dataset_subfolders/<class>/[<subclass>/]<file>.jpg
其中 ``cardboard`` / ``glass`` 为平铺（无子目录），其余类有子目录。

映射口径（冻结）
------------
- 键 = ``<class>`` 或 ``<class>/<subclass>``；未登记一律 ``TrashboxError``（禁止猜测）。
- 电子废弃物（e-waste）：GB/T 有害垃圾清单为「废电池/废灯管/废药品/废油漆/废杀虫剂/废胶片」，
  **不含**废旧电器电子产品；后者按可回收物口径（实践上应送专门电子回收渠道）。
  因此 e-waste/* -> recyclable，并在模型卡注明「应送电子回收渠道」。
"""
from __future__ import annotations

from pathlib import Path

__all__ = [
    "RAW_ROOT", "DATASET_TAG", "FLAT_CLASSES", "TRASHBOX_TO_COARSE4",
    "TRASHBOX_TO_FINE12", "TRASHBOX_REASON", "TrashboxError",
    "coarse4_of_trashbox", "fine12_of_trashbox", "scan_files",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data4" / "raw" / "trashbox" / "TrashBox_train_dataset_subfolders"
DATASET_TAG = "trashbox"
FLAT_CLASSES = ("cardboard", "glass")     # 这两个类没有子目录

TRASHBOX_TO_COARSE4: dict[str, str] = {
    # --- 平铺类 ---
    "cardboard": "recyclable",
    "glass": "recyclable",
    # --- 医疗（有害/其他） ---
    "medical/medicines": "hazardous",      # 过期药品（GB/T 有害垃圾示例）
    "medical/syringe": "hazardous",        # 家用注射器（医疗废物，按有害口径）
    "medical/masks": "residual",
    "medical/gloves": "residual",
    # --- 金属 ---
    "metal/beverage cans": "recyclable",
    "metal/construction scrap": "recyclable",
    "metal/metal containers": "recyclable",
    "metal/other metal objects": "recyclable",
    "metal/spray cans": "hazardous",       # 压力喷雾罐（油漆/杀虫剂）
    # --- 纸 ---
    "paper/news paper": "recyclable",
    "paper/paper": "recyclable",
    "paper/paper cups": "residual",        # 淋膜一次性纸杯
    "paper/tetra pak": "recyclable",
    # --- 塑料 ---
    "plastic/plastic bottles": "recyclable",
    "plastic/plastic containers": "recyclable",
    "plastic/cigarette butt": "residual",  # 烟蒂（GB/T 其他垃圾示例）
    "plastic/plastic bags": "residual",
    "plastic/plastic cups": "residual",
    # --- 电子废弃物（GB/T 未列入有害清单；按可回收物口径） ---
    "e-waste/electrical cables": "recyclable",
    "e-waste/electronic chips": "recyclable",
    "e-waste/laptops": "recyclable",
    "e-waste/small appliances": "recyclable",
    "e-waste/smartphones": "recyclable",
}

TRASHBOX_TO_FINE12: dict[str, str | None] = {
    "cardboard": "cardboard",
    "glass": "white-glass",
    "medical/medicines": None,
    "medical/syringe": None,
    "medical/masks": None,
    "medical/gloves": None,
    "metal/beverage cans": "metal",
    "metal/construction scrap": "metal",
    "metal/metal containers": "metal",
    "metal/other metal objects": "metal",
    "metal/spray cans": None,
    "paper/news paper": "paper",
    "paper/paper": "paper",
    "paper/paper cups": "trash",
    "paper/tetra pak": None,
    "plastic/plastic bottles": "plastic",
    "plastic/plastic containers": "plastic",
    "plastic/cigarette butt": None,
    "plastic/plastic bags": None,
    "plastic/plastic cups": None,
    "e-waste/electrical cables": None,
    "e-waste/electronic chips": None,
    "e-waste/laptops": None,
    "e-waste/small appliances": None,
    "e-waste/smartphones": None,
}

TRASHBOX_REASON: dict[str, str] = {
    "medical/syringe": "家用医疗废物按有害垃圾口径（各地执行存在差异）",
    "medical/masks": "一次性口罩受污染，按其他垃圾口径",
    "medical/gloves": "一次性手套受污染，按其他垃圾口径",
    "paper/tetra pak": "纸基复合包装按可回收口径；各地执行存在差异",
    "e-waste/electrical cables": "废旧电器电子产品不在 GB/T 有害垃圾清单，按可回收口径（应送电子回收渠道）",
    "e-waste/laptops": "同上；实际应交由正规电子废弃物回收",
    "e-waste/smartphones": "同上；实际应交由正规电子废弃物回收",
    "plastic/plastic cups": "一次性塑料杯按其他垃圾口径",
}


class TrashboxError(RuntimeError):
    """目录/类名不符合冻结约定（禁止猜测）。"""


def _check() -> None:
    for name, key in TRASHBOX_TO_COARSE4.items():
        if key not in ("recyclable", "hazardous", "kitchen", "residual"):
            raise TrashboxError(f"trashbox 映射非法大类：{name} -> {key}")
    if set(TRASHBOX_TO_FINE12) != set(TRASHBOX_TO_COARSE4):
        raise TrashboxError("trashbox 细类表与大类表键不一致")


_check()


def _key_of(class_name: str, subclass: str | None) -> str:
    if class_name in FLAT_CLASSES:
        return class_name
    if not subclass:
        raise TrashboxError(f"{class_name!r} 需要子目录，但未提供")
    return f"{class_name}/{subclass}"


def coarse4_of_trashbox(class_name: str, subclass: str | None = None) -> str:
    key = _key_of(class_name, subclass)
    try:
        return TRASHBOX_TO_COARSE4[key]
    except KeyError:
        raise TrashboxError(
            f"未登记的 TrashBox 目录 {key!r}；请先在 gbt/trashbox.py 登记（禁止猜测）。"
            f"已登记：{sorted(TRASHBOX_TO_COARSE4)}"
        ) from None


def fine12_of_trashbox(class_name: str, subclass: str | None = None) -> str | None:
    coarse4_of_trashbox(class_name, subclass)
    return TRASHBOX_TO_FINE12[_key_of(class_name, subclass)]


def scan_files(raw_root: Path | None = None) -> list[dict]:
    """扫描全部类/子类目录；未登记目录直接报错（不静默跳过）。"""
    root = Path(raw_root) if raw_root is not None else RAW_ROOT
    if not root.is_dir():
        raise TrashboxError(f"TrashBox 根目录不存在：{root}（先解压数据集）")
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    out: list[dict] = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cls = cls_dir.name
        if cls in FLAT_CLASSES:
            coarse4_of_trashbox(cls)
            for f in sorted(cls_dir.iterdir()):
                if f.suffix.lower() in exts:
                    out.append({"class": cls, "subclass": None, "rel_path": f.relative_to(REPO_ROOT).as_posix()})
            continue
        for sub_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
            coarse4_of_trashbox(cls, sub_dir.name)          # 未登记子类在此报错
            for f in sorted(sub_dir.iterdir()):
                if f.suffix.lower() in exts:
                    out.append({"class": cls, "subclass": sub_dir.name,
                                "rel_path": f.relative_to(REPO_ROOT).as_posix()})
    if not out:
        raise TrashboxError(f"{root} 下未扫描到任何图片")
    return out