"""gbt.realwaste - RealWaste (9 类真实照片) 在 GB/T 19095-2019 四大类下的冻结映射。

数据来源 (本机 data/raw/realwaste，实测计数已与官方逐类核对)
    RealWaste, UCI Machine Learning Repository, id=908
    https://archive.ics.uci.edu/dataset/908/realwaste
    DOI: 10.24432/C5SS4G
    许可: CC BY 4.0（允许分享与改编，须署名）
    出处: Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste: A Novel
          Real-Life Data Set for Landfill Waste Classification Using Deep
          Learning. Information, 14(12), 633. https://doi.org/10.3390/info14120633
    实测计数 4752 张: Cardboard 461 / Food Organics 411 / Glass 420 / Metal 790 /
    Miscellaneous Trash 495 / Paper 500 / Plastic 921 / Textile Trash 318 /
    Vegetation 436。

定位（重要，勿混用）
--------------------
- 本模块只做「原始类名 -> GB/T 四大类」的**只读语义映射**，不改写任何数据文件。
- 它服务于**域外新图诚实评测** (tools/eval_open_set.py)：RealWaste 是真实生活照
  而非影棚单物体照，与训练集（Kaggle garbage12 / TrashNet）分布不同，因此可作为
  「数据集外新图」的性能证据。
- 映射与 data/splits/samples.csv 的既有划分**互不干扰**：论文主线的 tgt_val /
  tgt_test / ood_test 语义不变，本模块不写入任何 split 文件。

覆盖缺口（如实声明，禁止扩大）
------------------------------
- RealWaste **没有"有害垃圾"类**：电池、灯管、过期药品、油漆桶、杀虫剂全部无覆盖。
  用本数据集测出的四大类指标**不含有害垃圾类别**，不得据此声称有害垃圾可识别。
- "Miscellaneous Trash" 归其他垃圾（干垃圾）；"Textile Trash"（旧衣物/织物）
  按 GB/T 归可回收物（纸类/塑料/金属/玻璃/织物中的织物）。
"""

from __future__ import annotations

__all__ = [
    "RAW_ROOT", "REALWASTE_CLASSES", "REALWASTE_ZH", "REALWASTE_TO_COARSE4",
    "OFFICIAL_COUNTS", "DATASET_META", "DATASET_CITATION",
    "normalize_realwaste", "resolve_realwaste", "coarse4_of_realwaste",
    "assert_mapping_complete", "mapping_table", "coverage_note",
]

from pathlib import Path

from gbt.taxonomy import COARSE4_ZH

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "realwaste"

DATASET_META: dict[str, str] = {
    "name": "RealWaste",
    "source_url": "https://archive.ics.uci.edu/dataset/908/realwaste",
    "doi": "10.24432/C5SS4G",
    "license": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "measured_count": "4752 张 / 9 类（本机实测，与官方一致）",
}

DATASET_CITATION = (
    "Single, S., Iranmanesh, S., & Raad, R. (2023). RealWaste [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G"
)

# 目录名（磁盘原样，含空格）；顺序 = 字母序，与磁盘枚举顺序一致
REALWASTE_CLASSES: tuple[str, ...] = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)

REALWASTE_ZH: dict[str, str] = {
    "Cardboard": "纸板/纸箱",
    "Food Organics": "厨余（食物残渣）",
    "Glass": "玻璃瓶",
    "Metal": "金属",
    "Miscellaneous Trash": "其他杂物",
    "Paper": "纸张",
    "Plastic": "塑料",
    "Textile Trash": "旧织物/衣物",
    "Vegetation": "植物性废弃物",
}

# 9 -> 4 映射（冻结）。依据 GB/T 19095-2019：
#   可回收物 = 纸类 / 塑料 / 金属 / 玻璃 / 织物
#   厨余垃圾 = 易腐生物质
#   其他垃圾 = 上述以外难回收干垃圾
REALWASTE_TO_COARSE4: dict[str, str] = {
    "Cardboard": "recyclable",
    "Paper": "recyclable",
    "Plastic": "recyclable",
    "Metal": "recyclable",
    "Glass": "recyclable",
    "Textile Trash": "recyclable",
    "Food Organics": "kitchen",
    "Vegetation": "kitchen",
    "Miscellaneous Trash": "residual",
}

# 本机实测计数（2026-10-03 核对，见 data\splits\mapping_report.md）
OFFICIAL_COUNTS: dict[str, int] = {
    "Cardboard": 461, "Food Organics": 411, "Glass": 420, "Metal": 790,
    "Miscellaneous Trash": 495, "Paper": 500, "Plastic": 921,
    "Textile Trash": 318, "Vegetation": 436,
}

_NORMALIZED = {c.strip().lower().replace("_", " "): c for c in REALWASTE_CLASSES}


def normalize_realwaste(name: str) -> str:
    """目录名归一化：小写 + 下划线转空格 + 压缩连续空格（仅用于匹配）。"""
    s = str(name).strip().lower().replace("_", " ").replace("-", " ")
    while "  " in s:
        s = s.replace("  ", " ")
    return s


def resolve_realwaste(orig_class: str) -> str | None:
    """原始目录名 -> 9 类标准名；未登记返回 None（调用方须记入异常栏，绝不猜）。"""
    return _NORMALIZED.get(normalize_realwaste(orig_class))


def coarse4_of_realwaste(orig_class: str) -> str:
    """原始目录名 -> 四大类 key；未登记抛 KeyError（不静默回退）。"""
    std = resolve_realwaste(orig_class)
    if std is None:
        raise KeyError(f"未登记的 RealWaste 类名：{orig_class!r}")
    return REALWASTE_TO_COARSE4[std]


def assert_mapping_complete() -> None:
    """自检：9 类全覆盖且粗类取值合法（import 时执行，防止静默失配）。"""
    missing = [c for c in REALWASTE_CLASSES if c not in REALWASTE_TO_COARSE4]
    extra = [c for c in REALWASTE_TO_COARSE4 if c not in REALWASTE_CLASSES]
    if missing or extra:
        raise AssertionError(f"RealWaste 映射不完整：missing={missing} extra={extra}")
    bad = {c: v for c, v in REALWASTE_TO_COARSE4.items() if v not in COARSE4_ZH}
    if bad:
        raise AssertionError(f"非法 coarse4 取值：{bad}")
    if sorted(OFFICIAL_COUNTS) != sorted(REALWASTE_CLASSES):
        raise AssertionError("OFFICIAL_COUNTS 与 REALWASTE_CLASSES 不一致")


def mapping_table() -> list[dict]:
    """给报告 / 论文表格用的 9 行映射表。"""
    rows = []
    for i, name in enumerate(REALWASTE_CLASSES):
        key = REALWASTE_TO_COARSE4[name]
        rows.append({
            "fine_id": i, "orig_class": name, "fine_zh": REALWASTE_ZH[name],
            "coarse4": key, "coarse4_zh": COARSE4_ZH[key],
            "count": OFFICIAL_COUNTS[name],
        })
    return rows


def coverage_note() -> str:
    """覆盖缺口声明（模型卡 / 论文共用同一段文字，避免两处不一致）。"""
    return (
        "RealWaste 覆盖 可回收物（纸板/纸张/塑料/金属/玻璃/旧织物）、"
        "厨余垃圾（食物残渣/植物性废弃物）、其他垃圾（其他杂物）三类；"
        "**不含有害垃圾**——电池、灯管、过期药品、油漆桶、杀虫剂均无样本，"
        "故基于本数据集的指标不得用于声称有害垃圾识别能力。"
    )


assert_mapping_complete()
