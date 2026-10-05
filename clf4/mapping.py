"""clf4.mapping - GB/T 19095-2019 四大类与 Kaggle 12 细类的固定映射。

- 依据：docs\28_四分类映射与第三数据集.md
- 本文件的映射是**冻结**的：改动会使 clf4 的全部产物、模型卡与论文表格失效。
- 12 细类顺序 = 字母序（与数据集目录名一致），class_id 0..11。
"""

from __future__ import annotations

__all__ = [
    "FINE_CLASSES", "FINE_CLASS_ZH", "CATEGORY_KEYS", "CATEGORY_ZH", "CATEGORY_COLORS",
    "FINE_TO_CATEGORY", "GUIDANCE", "COVERED", "UNCOVERED_NOTES",
    "normalize_fine", "resolve_fine", "category_of", "category_zh", "fine_zh",
    "assert_mapping_complete", "mapping_table", "coverage_note",
]

# ---------------------------------------------------------------- 12 细类（数据集原始类别，字母序）
FINE_CLASSES: tuple[str, ...] = (
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
)

FINE_CLASS_ZH: dict[str, str] = {
    "battery": "废电池",
    "biological": "生物质（剩饭菜叶果皮等）",
    "brown-glass": "棕色玻璃瓶",
    "cardboard": "纸板/纸箱",
    "clothes": "旧衣物",
    "green-glass": "绿色玻璃瓶",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "shoes": "旧鞋",
    "trash": "其他杂物",
    "white-glass": "无色玻璃瓶",
}

# ---------------------------------------------------------------- 4 大类（GB/T 19095-2019）
CATEGORY_KEYS: tuple[str, ...] = ("recyclable", "hazardous", "kitchen", "residual")

CATEGORY_ZH: dict[str, str] = {
    "recyclable": "可回收物",
    "hazardous": "有害垃圾",
    "kitchen": "厨余垃圾",
    "residual": "其他垃圾",
}

# 四类语义色（冻结；与 docs\31 的 Dashboard token 一致）
CATEGORY_COLORS: dict[str, str] = {
    "recyclable": "#2563EB",
    "hazardous": "#DC2626",
    "kitchen": "#16A34A",
    "residual": "#6E7A93",
}

# ---------------------------------------------------------------- 12 -> 4 映射（冻结）
FINE_TO_CATEGORY: dict[str, int] = {
    # 可回收物（8 个子类）
    "cardboard": 0, "paper": 0, "plastic": 0, "metal": 0,
    "brown-glass": 0, "green-glass": 0, "white-glass": 0, "clothes": 0,
    # 有害垃圾（1 个子类）
    "battery": 1,
    # 厨余垃圾（湿垃圾，1 个子类）
    "biological": 2,
    # 其他垃圾（干垃圾，2 个子类）
    "trash": 3, "shoes": 3,
}

# ---------------------------------------------------------------- 投放引导文案（前端与模型卡共用）
GUIDANCE: dict[str, dict] = {
    "recyclable": {
        "tip": "清空内容物、保持干燥洁净后投放；纸类被油污污染时改投其他垃圾。",
        "examples": ["废纸", "塑料瓶", "玻璃瓶", "金属", "旧衣物", "纸箱"],
    },
    "hazardous": {
        "tip": "单独投放至有害垃圾收集点，不要混入其他垃圾；破损电池请包裹后投放。",
        "examples": ["废充电电池", "纽扣电池", "废灯管", "过期药品", "油漆桶", "杀虫剂"],
    },
    "kitchen": {
        "tip": "沥干水分后投放，去除包装袋等非生物质杂物。",
        "examples": ["剩菜剩饭", "菜叶", "果皮", "蛋壳", "茶渣", "小骨头", "过期食品"],
    },
    "residual": {
        "tip": "投入其他垃圾（干垃圾）容器。",
        "examples": ["卫生纸", "纸巾", "尿不湿", "烟蒂", "陶瓷", "大骨头", "贝壳", "榴莲壳"],
    },
}

# 数据集**实际覆盖**的子项（必须与界面/论文的声明一致，禁止扩大）
COVERED: dict[str, tuple[str, ...]] = {
    "recyclable": ("cardboard", "paper", "plastic", "metal",
                   "brown-glass", "green-glass", "white-glass", "clothes"),
    "hazardous": ("battery",),
    "kitchen": ("biological",),
    "residual": ("trash", "shoes"),
}

UNCOVERED_NOTES: dict[str, str] = {
    "hazardous": "仅有『废电池』一个子类；废灯管、过期药品、油漆桶、杀虫剂**无覆盖**，不得声称可识别全部有害垃圾。",
    "kitchen": "仅有『生物质』一个子类；大骨头、贝壳、榴莲壳按 GB/T 属其他垃圾，本数据集未单列。",
    "residual": "『旧鞋』按多数城市口径归其他垃圾（存在地区争议，已注明）；卫生纸/尿不湿/烟蒂/陶瓷等无单列子类。",
    "recyclable": "覆盖纸/塑/金属/玻璃/织物等主要可回收材质；复合材料与小型电子废弃物无覆盖。",
}


# ---------------------------------------------------------------- 归一化与解析
def normalize_fine(name: str) -> str:
    """目录名归一化：小写 -> 下划线/空格转连字符 -> 压缩连续连字符。

    仅用于匹配，不写回数据；`orig_class` 保留目录原名用于溯源。
    """
    s = str(name).strip().lower().replace("_", "-").replace(" ", "-")
    while "--" in s:
        s = s.replace("--", "-")
    return s.strip("-")


_BY_NORMALIZED = {normalize_fine(k): k for k in FINE_CLASSES}


def resolve_fine(orig_class: str) -> str | None:
    """目录名 -> 12 细类标准名；未知返回 None（调用方须记入异常栏，禁止猜测）。"""
    return _BY_NORMALIZED.get(normalize_fine(orig_class))


def category_of(fine: str) -> int:
    return FINE_TO_CATEGORY[fine]


def category_zh(category_id: int) -> str:
    return CATEGORY_ZH[CATEGORY_KEYS[category_id]]


def fine_zh(fine: str) -> str:
    return FINE_CLASS_ZH[fine]


# ---------------------------------------------------------------- 自检
def assert_mapping_complete() -> None:
    missing = [c for c in FINE_CLASSES if c not in FINE_TO_CATEGORY]
    extra = [c for c in FINE_TO_CATEGORY if c not in FINE_CLASSES]
    if missing or extra:
        raise AssertionError(f"映射不完整：missing={missing} extra={extra}")
    covered = [f for cat in CATEGORY_KEYS for f in COVERED[cat]]
    if sorted(covered) != sorted(FINE_CLASSES):
        raise AssertionError(f"COVERED 与 FINE_CLASSES 不一致：{sorted(covered)}")
    for cat in CATEGORY_KEYS:
        for f in COVERED[cat]:
            if CATEGORY_KEYS[FINE_TO_CATEGORY[f]] != cat:
                raise AssertionError(f"{f} 在 COVERED 中归 {cat}，但映射表指向 "
                                     f"{CATEGORY_KEYS[FINE_TO_CATEGORY[f]]}")


def mapping_table() -> list[dict]:
    """给模型卡 / 报告用的 12 行映射表。"""
    out = []
    for fine in FINE_CLASSES:
        cid = FINE_TO_CATEGORY[fine]
        key = CATEGORY_KEYS[cid]
        out.append({
            "fine_id": FINE_CLASSES.index(fine), "fine": fine, "fine_zh": FINE_CLASS_ZH[fine],
            "category_id": cid, "category": key, "category_zh": CATEGORY_ZH[key],
            "color": CATEGORY_COLORS[key],
        })
    return out


def coverage_note() -> str:
    """覆盖缺口声明（模型卡与论文共用同一段文字，避免两处不一致）。"""
    parts = ["本模型输出 GB/T 19095-2019 四大类，由 Kaggle 12 细类数据集映射而来。"]
    for key in ("hazardous", "kitchen", "residual", "recyclable"):
        parts.append(f"{CATEGORY_ZH[key]}：{UNCOVERED_NOTES[key]}")
    return "".join(parts)


assert_mapping_complete()