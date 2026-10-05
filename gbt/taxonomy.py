"""gbt.taxonomy - GB/T 19095-2019 四分类语义层与三套冻结映射。

规范大类 key: recyclable / hazardous / kitchen / residual (+ unknown 决策态)。
历史别名: other -> residual (仅作输入别名; 输出一律用 residual)。

依据 (2026-10-05 联网核实, 不臆造):
- 国家标准全文公开系统 openstd.samr.gov.cn: GB/T 19095-2019《生活垃圾分类标志》,
  推荐性国家标准, 现行; 2019-10-18 发布, 2019-12-01 实施; 代替 GB/T 19095-2008 (已废止)。
- 标准正文: 生活垃圾分类标志由 4 个大类标志和 11 个小类标志组成; 4 大类为
  可回收物(纸类/塑料/金属/玻璃/织物)、有害垃圾(灯管/家用化学品/电池)、
  厨余垃圾(又称湿垃圾)、其他垃圾(又称干垃圾, Residual Waste)。
- 标准 5.3.3: 标志色标 绿色 PANTONE 2259C、红色 PANTONE 485C、蓝色 PANTONE 647C、
  黑色 PANTONE Black 7C; 并注明该色标仅针对分类标志, 不代表收集容器与运输车辆的颜色。
- 本文件不复刻标准原文, 只做分类映射与投放引导文案 (面向产品界面与论文表格)。

冻结声明: 本文件的映射改动会使 clf4 模型卡、论文表格、前端文案与
data4/splits/mapping_report4_taco.md 失配; 改映射必须同步更新 docs/28。
"""

from __future__ import annotations

__all__ = [
    "COARSE4", "COARSE4_ALL", "COARSE4_ZH", "COARSE4_EN", "COARSE4_COLORS",
    "COARSE4_BIN_COLOR_ZH", "COARSE4_CATEGORY_ID", "COARSE4_ALIASES",
    "GB_STANDARD", "GB_STANDARD_TITLE", "GB_STANDARD_META", "GB_REFERENCE_ZH",
    "GB_STANDARD_COLORS", "GUIDANCE",
    "FINE12_ORDER", "FINE12_ZH", "FINE12_TO_COARSE4",
    "TRASHNET_ORDER", "TRASHNET_TO_COARSE4",
    "TACO_CATEGORY_ORDER", "TACO_TO_COARSE4", "TACO_UNRESOLVED", "TACO_MAPPING_REASON",
    "is_coarse4", "normalize_coarse4", "coarse4_zh", "coarse4_en", "coarse4_color",
    "guidance_for", "fine12_zh", "coarse4_of_fine12", "coarse4_of_trashnet",
    "coarse4_of_taco", "assert_taxonomy_complete", "coverage_report",
]

# ==================================================================== 1. GB/T 依据
GB_STANDARD = "GB/T 19095-2019"
GB_STANDARD_TITLE = "生活垃圾分类标志"
GB_STANDARD_TITLE_EN = "Signs for classification of municipal solid waste"

GB_STANDARD_META: dict[str, str] = {
    "standard_no": "GB/T 19095-2019",
    "title_zh": GB_STANDARD_TITLE,
    "title_en": GB_STANDARD_TITLE_EN,
    "nature_zh": "推荐性国家标准",
    "status_zh": "现行",
    "issued": "2019-10-18",
    "effective": "2019-12-01",
    "replaces": "GB/T 19095-2008 (已废止: 2008-08-07 发布 / 2009-04-01 实施)",
    "issuer_zh": "国家市场监督管理总局、中国国家标准化管理委员会",
    "proposer_zh": "中华人民共和国住房和城乡建设部",
    "committee_zh": "全国城镇环境卫生标准化技术委员会 (SAC/TC 451)",
    "structure_zh": "4 个大类标志 + 11 个小类标志",
    "source_url": "https://openstd.samr.gov.cn/bzgk/gb/std_list?p.p2=19095",
    "verified_on": "2026-10-05",
    "source_note": (
        "发布/实施日期、现行状态与 4 大类+11 小类结构核对自国家标准全文公开系统 (openstd.samr.gov.cn) "
        "及标准正文 PDF; 色标核对自标准 5.3.3。本文件不复刻标准原文。"
    ),
}

# 标准 5.3.3 规定的标志色标 (注意: 标准明确该色标仅针对分类标志, 不代表收集容器颜色)
GB_STANDARD_COLORS: dict[str, str] = {
    "kitchen": "PANTONE 2259C (C100 M0 Y100 K30) 绿",
    "hazardous": "PANTONE 485C (C0 M100 Y100 K0) 红",
    "recyclable": "PANTONE 647C (C100 M60 Y0 K20) 蓝",
    "residual": "PANTONE Black 7C (C0 M0 Y0 K100) 黑",
}

GB_REFERENCE_ZH = (
    "依据 " + GB_STANDARD + "《生活垃圾分类标志》(推荐性国家标准, 2019-10-18 发布, "
    "2019-12-01 实施, 代替 GB/T 19095-2008): 生活垃圾分类标志由 4 个大类标志和 11 个小类标志组成。"
    "可回收物 (Recyclable) 表示适宜回收利用的生活垃圾, 包括纸类、塑料、金属、玻璃、织物等; "
    "有害垃圾 (Hazardous Waste) 表示《国家危险废物名录》中的家庭源危险废物, 包括灯管、家用化学品和电池等; "
    "厨余垃圾 (Food Waste, 又称湿垃圾) 表示易腐烂的、含有机质的生活垃圾; "
    "其他垃圾 (Residual Waste, 又称干垃圾) 表示除上述三类以外的生活垃圾。"
    "标准 5.3.3 规定标志色标: 绿 PANTONE 2259C、红 PANTONE 485C、蓝 PANTONE 647C、黑 PANTONE Black 7C; "
    "标准同时注明该色标仅针对生活垃圾分类标志, 不代表分类收集容器和运输车辆的颜色。"
    "本产品只输出上述 4 个大类 (数据集未覆盖的小类以 unknown 决策态表示, 不扩大声明)。"
)

# ==================================================================== 2. 四大类语义
COARSE4: tuple[str, ...] = ("recyclable", "hazardous", "kitchen", "residual")
COARSE4_ALL: tuple[str, ...] = COARSE4 + ("unknown",)

COARSE4_ZH: dict[str, str] = {
    "recyclable": "可回收物",
    "hazardous": "有害垃圾",
    "kitchen": "厨余垃圾",
    "residual": "其他垃圾",
    "unknown": "待人工确认",
}

COARSE4_EN: dict[str, str] = {
    "recyclable": "Recyclable",
    "hazardous": "Hazardous Waste",
    "kitchen": "Food Waste",
    "residual": "Residual Waste",
    "unknown": "Unknown (manual review)",
}

# 语义色 (冻结, 与 docs/31 Dashboard token 及 clf4.mapping.CATEGORY_COLORS 一致)
COARSE4_COLORS: dict[str, str] = {
    "recyclable": "#2563EB",
    "hazardous": "#DC2626",
    "kitchen": "#16A34A",
    "residual": "#6E7A93",
    "unknown": "#6E7A93",
}

# 收集容器习惯色 (各地口径不一, 仅供界面提示; GB/T 只规定标志色标)
COARSE4_BIN_COLOR_ZH: dict[str, str] = {
    "recyclable": "蓝色",
    "hazardous": "红色",
    "kitchen": "绿色",
    "residual": "灰色",
    "unknown": "灰色",
}

# 与 clf4.mapping.CATEGORY_KEYS 的顺序完全一致 (category_id 0..3)
COARSE4_CATEGORY_ID: dict[str, int] = {
    "recyclable": 0,
    "hazardous": 1,
    "kitchen": 2,
    "residual": 3,
}

# 输入别名: 只做读入归一, 输出永远是规范 key
COARSE4_ALIASES: dict[str, str] = {
    "other": "residual",
    "other-waste": "residual",
    "residual-waste": "residual",
    "residualwaste": "residual",
    "non-recyclable": "residual",
    "recycle": "recyclable",
    "recyclables": "recyclable",
    "hazard": "hazardous",
    "harmful": "hazardous",
    "wet": "kitchen",
    "food": "kitchen",
    "foodwaste": "kitchen",
    "kitchen-waste": "kitchen",
    "dry": "residual",
    "unresolved": "unknown",
    "unlabeled": "unknown",
    "": "unknown",
}

# ==================================================================== 3. 投放引导
GUIDANCE: dict[str, dict] = {
    "recyclable": {
        "title_zh": "可回收物投放指引",
        "steps_zh": (
            "清空瓶罐内残余物, 撕掉不可回收的胶带与标签; 纸类被油污污染时改投其他垃圾。",
            "纸类压平、塑料瓶压扁、玻璃轻放, 保持干燥洁净后集中存放。",
            "投入蓝色可回收物收集容器 (或按社区两网融合回收点指引投放)。",
        ),
        "bin_color_zh": "蓝色",
        "bin_color_en": "blue",
    },
    "hazardous": {
        "title_zh": "有害垃圾投放指引",
        "steps_zh": (
            "废电池保持完整; 已破损的电池用绝缘胶带封住电极后单独包裹。",
            "灯管、过期药品、油漆桶、杀虫剂等保持原包装或密封, 防止破损泄漏。",
            "投入红色有害垃圾收集容器, 或就近送至社区有害垃圾收集点。",
        ),
        "bin_color_zh": "红色",
        "bin_color_en": "red",
    },
    "kitchen": {
        "title_zh": "厨余垃圾投放指引",
        "steps_zh": (
            "沥干水分, 去除塑料袋、一次性餐盒、牙签等非厨余杂物。",
            "大骨头、贝壳、榴莲壳、玉米芯等按 GB/T 与多数城市口径改投其他垃圾。",
            "投入绿色厨余垃圾 (湿垃圾) 收集容器, 袋装时使用可降解袋或破袋投放。",
        ),
        "bin_color_zh": "绿色",
        "bin_color_en": "green",
    },
    "residual": {
        "title_zh": "其他垃圾投放指引",
        "steps_zh": (
            "尽量沥干水分与油污, 装袋后扎紧袋口, 避免散落。",
            "碎玻璃、针头、刀片等尖锐物先用硬纸或厚布包裹再投放。",
            "投入灰色或黑色其他垃圾 (干垃圾) 收集容器。",
        ),
        "bin_color_zh": "灰色",
        "bin_color_en": "grey",
    },
    "unknown": {
        "title_zh": "无法判定: 请人工确认",
        "steps_zh": (
            "该类别未指明材质或形态, 系统不做自动归类 (选择性弃权)。",
            "请补拍单物体、清晰、光线充足的照片, 或查看包装上的材质标识。",
            "按当地分类指引人工投放, 或咨询社区垃圾分类督导员。",
        ),
        "bin_color_zh": "灰色",
        "bin_color_en": "grey",
    },
}

# ==================================================================== 4. garbage12: 12 细类 -> 大类
FINE12_ORDER: tuple[str, ...] = (
    "battery", "biological", "brown-glass", "cardboard", "clothes", "green-glass",
    "metal", "paper", "plastic", "shoes", "trash", "white-glass",
)

FINE12_ZH: dict[str, str] = {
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

FINE12_TO_COARSE4: dict[str, str] = {
    "cardboard": "recyclable",
    "paper": "recyclable",
    "plastic": "recyclable",
    "metal": "recyclable",
    "brown-glass": "recyclable",
    "green-glass": "recyclable",
    "white-glass": "recyclable",
    "clothes": "recyclable",
    "battery": "hazardous",
    "biological": "kitchen",
    "shoes": "residual",
    "trash": "residual",
}

FINE12_CLASS_ID: dict[str, int] = {code: i for i, code in enumerate(FINE12_ORDER)}

# ==================================================================== 5. TrashNet: 6 类 -> 大类
TRASHNET_ORDER: tuple[str, ...] = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

TRASHNET_ZH: dict[str, str] = {
    "cardboard": "纸板",
    "glass": "玻璃",
    "metal": "金属",
    "paper": "纸张",
    "plastic": "塑料",
    "trash": "其他垃圾/杂物",
}

TRASHNET_TO_COARSE4: dict[str, str] = {
    "cardboard": "recyclable",
    "glass": "recyclable",
    "metal": "recyclable",
    "paper": "recyclable",
    "plastic": "recyclable",
    "trash": "residual",
}

# ==================================================================== 6. TACO: 60 类 -> 大类
# 顺序与 data4/raw/taco/annotations.json 的 categories[].id (0..59) 严格一致;
# 由 tests/gbt/test_taxonomy.py 与 annotations.json 逐条比对。
TACO_CATEGORY_ORDER: tuple[str, ...] = (
    "Aluminium foil", "Battery", "Aluminium blister pack", "Carded blister pack",
    "Other plastic bottle", "Clear plastic bottle", "Glass bottle", "Plastic bottle cap",
    "Metal bottle cap", "Broken glass", "Food Can", "Aerosol", "Drink can", "Toilet tube",
    "Other carton", "Egg carton", "Drink carton", "Corrugated carton", "Meal carton",
    "Pizza box", "Paper cup", "Disposable plastic cup", "Foam cup", "Glass cup",
    "Other plastic cup", "Food waste", "Glass jar", "Plastic lid", "Metal lid",
    "Other plastic", "Magazine paper", "Tissues", "Wrapping paper", "Normal paper",
    "Paper bag", "Plastified paper bag", "Plastic film", "Six pack rings", "Garbage bag",
    "Other plastic wrapper", "Single-use carrier bag", "Polypropylene bag", "Crisp packet",
    "Spread tub", "Tupperware", "Disposable food container", "Foam food container",
    "Other plastic container", "Plastic glooves", "Plastic utensils", "Pop tab",
    "Rope & strings", "Scrap metal", "Shoe", "Squeezable tube", "Plastic straw",
    "Paper straw", "Styrofoam piece", "Unlabeled litter", "Cigarette",
)

_TACO_TABLE: tuple[tuple[str, str, str], ...] = (
    ("Aluminium foil", "recyclable", "金属箔; 洁净铝箔属可回收金属, 油污严重时应改投其他垃圾。"),
    ("Battery", "hazardous", "GB/T 有害垃圾小类明确包含电池。"),
    ("Aluminium blister pack", "residual", "铝塑复合泡罩包装, 材质难以分离。"),
    ("Carded blister pack", "residual", "纸塑复合卡纸泡罩, 复合材料。"),
    ("Other plastic bottle", "recyclable", "瓶状硬质塑料容器, 回收价值高。"),
    ("Clear plastic bottle", "recyclable", "透明塑料瓶 (PET 等), 典型可回收物。"),
    ("Glass bottle", "recyclable", "GB/T 可回收物小类明确包含玻璃。"),
    ("Plastic bottle cap", "recyclable", "硬质塑料瓶盖。"),
    ("Metal bottle cap", "recyclable", "金属瓶盖, 属可回收金属。"),
    ("Broken glass", "recyclable", "玻璃材质属可回收物; 应包裹后投放以免划伤 (镜面/陶瓷等非容器玻璃各地口径不一)。"),
    ("Food Can", "recyclable", "金属食品罐。"),
    ("Aerosol", "hazardous", "压力罐体多残留化学品/推进剂, 按有害垃圾处理。"),
    ("Drink can", "recyclable", "金属饮料罐。"),
    ("Toilet tube", "recyclable", "纸芯筒, 纸类。"),
    ("Other carton", "recyclable", "纸板/纸盒。"),
    ("Egg carton", "recyclable", "纸浆蛋盒, 纸类 (发泡蛋盒应改投其他垃圾)。"),
    ("Drink carton", "recyclable", "纸基复合饮料盒, 洗净压扁后可回收。"),
    ("Corrugated carton", "recyclable", "瓦楞纸箱。"),
    ("Meal carton", "residual", "一次性餐盒, 多被油污污染。"),
    ("Pizza box", "residual", "沾油纸盒不可回收。"),
    ("Paper cup", "residual", "淋膜纸杯, 纸塑复合且多被污染。"),
    ("Disposable plastic cup", "residual", "一次性塑料杯, 低值且常被污染。"),
    ("Foam cup", "residual", "发泡塑料杯, 不可回收。"),
    ("Glass cup", "recyclable", "玻璃材质属可回收物; 破损后包裹投放。"),
    ("Other plastic cup", "residual", "杯状一次性塑料, 低值。"),
    ("Food waste", "kitchen", "食物残渣, 属厨余垃圾。"),
    ("Glass jar", "recyclable", "玻璃罐, 容器玻璃。"),
    ("Plastic lid", "recyclable", "硬质塑料盖。"),
    ("Metal lid", "recyclable", "金属盖。"),
    ("Other plastic", "unknown", "仅写 Other plastic, 未指明形态 (瓶/膜/发泡) 与洁净度, 无法判定可否回收。"),
    ("Magazine paper", "recyclable", "杂志纸, 纸类。"),
    ("Tissues", "residual", "卫生纸/纸巾水溶性强、纤维短, 不可回收。"),
    ("Wrapping paper", "recyclable", "洁净包装纸, 纸类。"),
    ("Normal paper", "recyclable", "普通纸张。"),
    ("Paper bag", "recyclable", "纸袋, 纸类。"),
    ("Plastified paper bag", "residual", "淋膜纸袋为纸塑复合, 难以回收。"),
    ("Plastic film", "residual", "塑料薄膜, 低值且易污染。"),
    ("Six pack rings", "residual", "塑料提环, 低值塑料。"),
    ("Garbage bag", "residual", "垃圾袋, 薄膜塑料。"),
    ("Other plastic wrapper", "residual", "塑料包装膜。"),
    ("Single-use carrier bag", "residual", "一次性塑料袋。"),
    ("Polypropylene bag", "residual", "聚丙烯编织袋/包装袋, 多按其他垃圾。"),
    ("Crisp packet", "residual", "零食多层复合包装膜。"),
    ("Spread tub", "recyclable", "硬质塑料盒/罐 (PP 等), 洗净后可回收。"),
    ("Tupperware", "recyclable", "耐用塑料保鲜盒。"),
    ("Disposable food container", "residual", "一次性餐盒, 多被油污污染。"),
    ("Foam food container", "residual", "发泡塑料餐盒, 不可回收。"),
    ("Other plastic container", "recyclable", "箱/盒类硬质塑料容器, 回收价值较高 (未标明为一次性)。"),
    ("Plastic glooves", "residual", "一次性塑料手套, 低值且易污染。"),
    ("Plastic utensils", "residual", "一次性塑料餐具。"),
    ("Pop tab", "recyclable", "金属易拉罐拉环。"),
    ("Rope & strings", "residual", "绳索/线材, 纤维混杂, 无回收价值。"),
    ("Scrap metal", "recyclable", "金属废料, 属可回收物小类 (金属)。"),
    ("Shoe", "residual", "旧鞋按多数城市口径归其他垃圾 (存在地区争议), 与 garbage12 的 shoes 子类口径一致。"),
    ("Squeezable tube", "residual", "复合软管 (如牙膏管), 材质复合难以回收。"),
    ("Plastic straw", "residual", "一次性塑料吸管。"),
    ("Paper straw", "residual", "纸吸管多被沾湿污染且常为复合材质。"),
    ("Styrofoam piece", "residual", "发泡聚苯乙烯, 不可回收。"),
    ("Unlabeled litter", "unknown", "类别本身即未标注垃圾, 无法判定材质与处置方式。"),
    ("Cigarette", "residual", "烟蒂属其他垃圾。"),
)

TACO_TO_COARSE4: dict[str, str] = {name: key for name, key, _ in _TACO_TABLE}
TACO_MAPPING_REASON: dict[str, str] = {name: reason for name, _, reason in _TACO_TABLE}
TACO_UNRESOLVED: dict[str, str] = {
    name: TACO_MAPPING_REASON[name] for name, key in TACO_TO_COARSE4.items() if key == "unknown"
}

# ==================================================================== 7. 访问函数
def is_coarse4(key: object) -> bool:
    """key 是否为规范大类 (不含 unknown)。"""
    return isinstance(key, str) and key in COARSE4


def normalize_coarse4(key: object) -> str:
    """输入别名 -> 规范大类; 无法识别返回 unknown (不抛异常, 便于前端容错)。"""
    if not isinstance(key, str):
        return "unknown"
    k = key.strip().lower().replace(" ", "-")
    if k in COARSE4_ALL:
        return k
    return COARSE4_ALIASES.get(k, "unknown")


def coarse4_zh(key: str) -> str:
    return COARSE4_ZH[normalize_coarse4(key)]


def coarse4_en(key: str) -> str:
    return COARSE4_EN[normalize_coarse4(key)]


def coarse4_color(key: str) -> str:
    return COARSE4_COLORS[normalize_coarse4(key)]


def guidance_for(key: str) -> dict:
    """投放引导 (title_zh + 3 条 steps_zh + 容器色)。返回副本, 调用方可安全修改。"""
    g = GUIDANCE[normalize_coarse4(key)]
    return {
        "coarse4": normalize_coarse4(key),
        "title_zh": g["title_zh"],
        "steps_zh": list(g["steps_zh"]),
        "bin_color_zh": g["bin_color_zh"],
        "bin_color_en": g["bin_color_en"],
        "color": COARSE4_COLORS[normalize_coarse4(key)],
    }


def fine12_zh(code: str) -> str:
    return FINE12_ZH[code]


def coarse4_of_fine12(code: str) -> str:
    return FINE12_TO_COARSE4[code]


def coarse4_of_trashnet(code: str) -> str:
    return TRASHNET_TO_COARSE4[code]


def coarse4_of_taco(cat_name: str) -> str:
    """TACO 类别名 -> 大类; 未登记类别返回 unknown (调用方应记入异常)。"""
    return TACO_TO_COARSE4.get(cat_name, "unknown")


# ==================================================================== 8. 自检
def assert_taxonomy_complete() -> None:
    """冻结映射自检: 覆盖完备、值域合法、互斥。import 时执行。"""
    if len(COARSE4) != 4 or len(set(COARSE4)) != 4:
        raise AssertionError("COARSE4 必须为 4 个互不相同的规范大类")
    for group in (COARSE4_ALL, COARSE4_ZH, COARSE4_EN, COARSE4_COLORS, COARSE4_BIN_COLOR_ZH,
                  COARSE4_CATEGORY_ID, GUIDANCE):
        if set(group) != set(COARSE4_ALL) and group is not COARSE4_CATEGORY_ID:
            raise AssertionError(f"语义表键集与 COARSE4_ALL 不一致: {sorted(set(group))}")
    if set(COARSE4_CATEGORY_ID) != set(COARSE4):
        raise AssertionError("COARSE4_CATEGORY_ID 必须恰好覆盖 COARSE4 (clf4 category_id 0..3)")
    if sorted(COARSE4_CATEGORY_ID.values()) != [0, 1, 2, 3]:
        raise AssertionError("COARSE4_CATEGORY_ID 必须是 0..3")

    for label, order, table in (
        ("garbage12", FINE12_ORDER, FINE12_TO_COARSE4),
        ("trashnet", TRASHNET_ORDER, TRASHNET_TO_COARSE4),
    ):
        if set(order) != set(table):
            raise AssertionError(f"{label}: 映射表与类别表不一致 missing={set(order) - set(table)} extra={set(table) - set(order)}")
        bad = {k: v for k, v in table.items() if v not in COARSE4}
        if bad:
            raise AssertionError(f"{label}: 存在非法大类 {bad}")

    if set(TACO_CATEGORY_ORDER) != set(TACO_TO_COARSE4) or len(TACO_CATEGORY_ORDER) != 60:
        raise AssertionError(f"TACO 映射必须恰好覆盖 60 个类别, 当前 {len(TACO_TO_COARSE4)}")
    bad_taco = {k: v for k, v in TACO_TO_COARSE4.items() if v not in COARSE4_ALL}
    if bad_taco:
        raise AssertionError(f"TACO: 存在非法大类 {bad_taco}")
    for name, key in TACO_TO_COARSE4.items():
        if not TACO_MAPPING_REASON.get(name):
            raise AssertionError(f"TACO 类别缺理由: {name}")
        if key == "unknown" and name not in TACO_UNRESOLVED:
            raise AssertionError(f"unresolved 类别未登记理由: {name}")

    for key, g in GUIDANCE.items():
        if key not in COARSE4_ALL:
            raise AssertionError(f"GUIDANCE 出现非法 key: {key}")
        if not g.get("title_zh") or len(g.get("steps_zh", ())) != 3 or not g.get("bin_color_zh"):
            raise AssertionError(f"GUIDANCE[{key}] 必须含 title_zh + 3 条 steps_zh + bin_color_zh")


def coverage_report() -> dict:
    """给报告/模型卡用的覆盖统计。"""
    taco_counts: dict[str, int] = {k: 0 for k in COARSE4_ALL}
    for key in TACO_TO_COARSE4.values():
        taco_counts[key] += 1
    return {
        "coarse4": list(COARSE4),
        "coarse4_all": list(COARSE4_ALL),
        "garbage12": {
            "n_fine": len(FINE12_ORDER),
            "per_coarse4": {
                k: sum(1 for v in FINE12_TO_COARSE4.values() if v == k) for k in COARSE4_ALL
            },
        },
        "trashnet": {
            "n_fine": len(TRASHNET_ORDER),
            "per_coarse4": {
                k: sum(1 for v in TRASHNET_TO_COARSE4.values() if v == k) for k in COARSE4_ALL
            },
        },
        "taco": {
            "n_categories": len(TACO_CATEGORY_ORDER),
            "per_coarse4": taco_counts,
            "unresolved": sorted(TACO_UNRESOLVED),
        },
        "gb_standard": GB_STANDARD,
    }


assert_taxonomy_complete()
