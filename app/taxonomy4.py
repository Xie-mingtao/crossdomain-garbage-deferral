"""app.taxonomy4 - gbt.taxonomy 的薄适配层（**不定义任何分类语义**）。

单一事实来源
------------
四大类/细类的键、中文名、英文名、颜色、投放文案、覆盖统计**全部**来自 gbt.taxonomy
（data-eng 交付，含自检单测）。本模块只做两件 API 层的事：
1. 入参归一（/review 接受 0..3、residual/other/dry/wet、中文名、英文名）；
2. 出参整形（契约 v2 的 probs 键序、fine_space、guidance{title_zh,steps_zh,bin_color}）。

冻结约定（与 gbt/clf4 一致，本模块不重新解释）
--------------------------------------------
- 第 4 类 canonical key = residual（GB/T 官方英文 Residual Waste）；other 仅作**入参别名**；
  unknown 是弃权决策态，不是可确认类别。
- 细类索引顺序 = gbt.FINE12_ORDER，且**必须**等于 clf4.mapping.FINE_CLASSES
  （训练侧 class_id 顺序）；import 时校验，不一致立刻报错而不是静默贴错标签。
- gbt 未提供细类英文名（label_en），由本模块 FINE12_EN 补充，不参与任何映射或分类语义。
"""

from __future__ import annotations

from gbt import taxonomy as _t

__all__ = [
    "COARSE4_CODES", "COARSE4_ZH", "COARSE4_EN", "COARSE4_COLORS", "GB_T_STANDARD",
    "coarse4_code", "coarse4_index", "coarse4_info", "coarse4_probs", "fine_codes",
    "fine_space", "fine_info", "fine_label_zh", "fine_english", "fine_to_coarse4",
    "guidance4", "coverage_gaps", "source", "statement_zh", "gb_standard_meta",
]

# ---------------------------------------------------------------- 直接取自 gbt（无副本）
COARSE4_CODES: tuple = tuple(_t.COARSE4)
COARSE4_CODES_LEGACY: tuple = tuple(_t.COARSE4)
COARSE4_ZH = dict(_t.COARSE4_ZH)
COARSE4_EN = dict(_t.COARSE4_EN)
COARSE4_COLORS = dict(_t.COARSE4_COLORS)
GB_T_STANDARD = _t.GB_STANDARD
GB_STANDARD_META = dict(_t.GB_STANDARD_META)
GB_REFERENCE_ZH = _t.GB_REFERENCE_ZH

FINE12_EN = {
    "battery": "Battery",
    "biological": "Food / organic waste",
    "brown-glass": "Brown glass",
    "cardboard": "Cardboard",
    "clothes": "Clothes / textiles",
    "green-glass": "Green glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "shoes": "Shoes",
    "trash": "Trash / mixed residual",
    "white-glass": "Clear glass",
}


def _assert_index_alignment() -> None:
    """细类索引顺序必须与训练侧一致（否则 12 类头的 class_id 会贴错标签）。"""
    if tuple(_t.COARSE4) != ("recyclable", "hazardous", "kitchen", "residual"):
        raise AssertionError("gbt.COARSE4 顺序必须为 recyclable/hazardous/kitchen/residual")
    try:
        from clf4.mapping import FINE_CLASSES as clf4_order
    except Exception:                                               # noqa: BLE001
        return
    if tuple(_t.FINE12_ORDER) != tuple(clf4_order):
        raise AssertionError("gbt.FINE12_ORDER 与 clf4.mapping.FINE_CLASSES 顺序不一致："
                             + str(tuple(_t.FINE12_ORDER)) + " != " + str(tuple(clf4_order)))


_assert_index_alignment()


def source() -> str:
    """词表来源（模型卡展示用）：固定 gbt.taxonomy。"""
    return "gbt.taxonomy"


def gb_standard_meta() -> dict:
    return dict(_t.GB_STANDARD_META)


def statement_zh() -> str:
    return _t.GB_REFERENCE_ZH


# ---------------------------------------------------------------- 入参归一（只此一处）
def coarse4_index(value):
    """任意写法 -> 内部索引 0..3；无法解析返回 None（unknown 不是可确认类别）。

    接受：0..3、规范 key、gbt 的全部别名（other/dry/wet/food...）、中文名、英文名。
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value < len(COARSE4_CODES) else None
    s = str(value).strip()
    if not s:
        return None
    if s.isdigit():
        i = int(s)
        return i if 0 <= i < len(COARSE4_CODES) else None
    key = _t.normalize_coarse4(s)                       # gbt 的唯一归一入口
    if key in COARSE4_CODES:
        return COARSE4_CODES.index(key)
    low = s.lower()
    for i, code in enumerate(COARSE4_CODES):            # 中文名/英文名（gbt 别名表未含）
        if s == COARSE4_ZH[code] or low == COARSE4_EN[code].lower():
            return i
    return None


def coarse4_code(index):
    if index is None:
        return None
    i = int(index)
    return COARSE4_CODES[i] if 0 <= i < len(COARSE4_CODES) else None


def coarse4_info(code):
    """大类信息；code=None 时返回 unknown 文案（契约：无法识别）。不抛错。"""
    if code is None:
        return {"code": "unknown", "label_zh": "无法识别", "label_en": "Unknown",
                "color": COARSE4_COLORS["residual"]}
    key = _t.normalize_coarse4(code)
    if key not in COARSE4_CODES:
        return {"code": str(code), "label_zh": str(code), "label_en": str(code),
                "color": COARSE4_COLORS["residual"]}
    return {"code": key, "label_zh": COARSE4_ZH[key], "label_en": COARSE4_EN[key],
            "color": COARSE4_COLORS[key]}


def coarse4_probs(probs):
    """4 维概率 -> 契约 v2 的 {recyclable,hazardous,kitchen,residual}（键序 = gbt.COARSE4）。"""
    vals = [round(float(p), 6) for p in list(probs)[:4]]
    while len(vals) < 4:
        vals.append(0.0)
    return {code: vals[i] for i, code in enumerate(COARSE4_CODES)}


# ---------------------------------------------------------------- 细类
def fine_codes():
    """12 细类 code（顺序 = gbt.FINE12_ORDER = clf4.FINE_CLASSES = 训练 class_id）。"""
    return tuple(_t.FINE12_ORDER)


def fine_info(code):
    if not code:
        return {"code": None, "label_zh": None, "label_en": None, "coarse4": None}
    code = str(code)
    zh = _t.FINE12_ZH.get(code)
    coarse = _t.FINE12_TO_COARSE4.get(code)
    return {"code": code, "label_zh": zh or code,
            "label_en": FINE12_EN.get(code, code), "coarse4": coarse or None}


def fine_space():
    """12 细类词表：[{code,label_zh,label_en,coarse4}]（契约 v2 的 fine_space）。"""
    return [{"code": info["code"], "label_zh": info["label_zh"], "label_en": info["label_en"],
             "coarse4": info["coarse4"]} for info in (fine_info(c) for c in fine_codes())]


def fine_label_zh(code):
    return fine_info(code)["label_zh"]


def fine_english(code):
    return fine_info(code)["label_en"]


def fine_to_coarse4(code):
    return fine_info(code)["coarse4"] if code else None


# ---------------------------------------------------------------- 投放引导
def guidance4(code):
    """契约 v2 的 guidance：{title_zh,steps_zh[],bin_color}（文案来自 gbt.guidance_for）。"""
    if code is None:
        return None
    key = _t.normalize_coarse4(code)
    if key not in COARSE4_CODES:
        return None
    g = _t.guidance_for(key)
    payload = {
        "title_zh": g["title_zh"],
        "steps_zh": list(g["steps_zh"]),
        "bin_color": g["color"],
        "bin_color_zh": g.get("bin_color_zh"),
        "coarse4": key,
        "code": key,
        "label_zh": COARSE4_ZH[key],
        "label_en": COARSE4_EN[key],
        "category": key,                 # 与 clf4.mapping 的冻结 key 一致（历史字段）
        "category_zh": COARSE4_ZH[key],
    }
    try:                                                            # clf4 的示例/提示（只读引用）
        from clf4.mapping import GUIDANCE as _G
        if key in _G:
            payload["tip"] = _G[key]["tip"]
            payload["examples"] = list(_G[key]["examples"])
    except Exception:                                               # noqa: BLE001
        pass
    return payload


# ---------------------------------------------------------------- 覆盖缺口（数字取自 gbt）
def coverage_gaps():
    """覆盖缺口声明：细类计数来自 gbt.coverage_report()，措辞为模型卡/界面文案。"""
    rep = _t.coverage_report()
    per = (rep.get("garbage12") or {}).get("per_coarse4") or {}
    taco = rep.get("taco") or {}
    unresolved = taco.get("unresolved") or {}
    gaps = [
        "有害垃圾：gbt 细类表仅覆盖 " + str(per.get("hazardous", 0)) + "/12 个细类（废电池）；"
        "废灯管、过期药品、油漆桶、杀虫剂等无覆盖，不得声称可识别全部有害垃圾。",
        "厨余垃圾：gbt 细类表仅覆盖 " + str(per.get("kitchen", 0)) + "/12 个细类（生物质）；"
        "大骨头、贝壳、榴莲壳等本数据集未单列。",
        "其他垃圾：覆盖 " + str(per.get("residual", 0)) + "/12 个细类（其他杂物、旧鞋）；"
        "卫生纸、尿不湿、烟蒂、陶瓷等无单列子类。",
        "可回收物：覆盖 " + str(per.get("recyclable", 0)) + "/12 个细类（纸/塑/金属/玻璃/织物）；"
        "复合材料与小型电子废弃物无覆盖。",
    ]
    if unresolved:
        gaps.append("TACO 检测类别中有 " + str(len(unresolved))
                    + " 个未能归入四大类（按 gbt 的 unknown 处理，不扩大声明）。")
    gaps.append("四类样本量极不均衡（可回收物 8 子类 vs 有害/厨余各 1 子类），须看 macro-F1。")
    return gaps
