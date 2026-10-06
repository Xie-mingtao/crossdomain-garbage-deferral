"""gbt.household - Kaggle「Recyclable and Household Waste Classification」30 类 -> GB/T 四大类映射。

数据来源（网络核实 2026-10-06）
------------------------------
    Kaggle alistairking/recyclable-and-household-waste-classification
    https://www.kaggle.com/datasets/alistairking/recyclable-and-household-waste-classification
    许可：**MIT**（Kaggle 页面 licenseName 原文；version 1，2024-05-18）
    规模：15,000 张 PNG（30 类 × 500；每类 default 250 + real_world 250），每张 256×256

类别名以 ``/api/v1/datasets/list`` 分页拉取的文件清单为准（15,001 个条目，30 个类目录，
每类恰好 500 张），见 ``HOUSEHOLD_CLASSES`` 冻结名单（D-26）。

为什么引入
----------
D-23 实测暴露的两类弱项：``hazardous``（库内仅 672 张）与 ``kitchen``（仅 697 张）样本量
比 ``recyclable``（9,944 张）小一个量级，跨域真实照片上这两类几乎无监督信号
（TACO val@1 all-coverage accuracy 0.777，macro-F1 0.43）。
本数据集直接补齐 GB/T 明示例项中的：**压力罐/喷雾罐（有害）**、
**蛋壳/食物残余/茶渣/咖啡渣（厨余）**，以及大量可回收物与一次性塑料制品。

覆盖缺口（如实声明，禁止过度声明）
------------------------------
本数据集 **不含** 废电池（batteries）、废灯管（light_bulbs）、陶瓷（ceramic_dishes）、
过期药品、油漆桶/杀虫剂原装容器。这些缺口由 garbage12（battery）与 TrashBox
（medical/medicines、metal/spray cans）承担；仍无覆盖的项（大骨头/贝壳/榴莲壳、
卫生纸/尿不湿）必须在模型卡与论文中明示。

目录约定（只读，由 tools/extract_datasets.py 解压产生）
--------------------------------------------------
    data4/raw/household30/images/images/<class>/<default|real_world>/Image_*.png

映射口径（冻结；改动会使 clf4 模型卡、论文表格与前端文案失配）
---------------------------------------------------
- 逐类写死，见 ``HOUSEHOLD_TO_COARSE4``；未登记类一律 ``HouseholdError``（**禁止猜测**）。
- 硬质塑料容器/瓶/盖 -> 可回收物；薄膜袋/吸管/一次性餐具/发泡聚苯乙烯 -> 其他垃圾。
- ``real_world`` 子目录是关键增益：默认版本为影棚图，real_world 为真实场景，接近用户上传的随手拍。
- 细类（FINE12）只在**有明确同义项**时映射，否则 ``None``（`clf4.train --fine`
  会自动过滤 class_id<0 的样本，见 clf4/train.py:180），因此不影响细类头训练。
"""
from __future__ import annotations

from pathlib import Path

__all__ = [
    "RAW_ROOT", "DATASET_TAG", "VARIANTS", "HOUSEHOLD_CLASSES",
    "HOUSEHOLD_TO_COARSE4", "HOUSEHOLD_TO_FINE12", "HOUSEHOLD_REASON",
    "HouseholdError", "coarse4_of_household", "fine12_of_household", "scan_files",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data4" / "raw" / "household30" / "images" / "images"
DATASET_TAG = "household30"
VARIANTS = ("default", "real_world")

# ------------------------------------------------------------------ 冻结名单
# 由 Kaggle 文件清单页（15,001 条，30 个类目录 × 500 张）核对写入；顺序为字典序。
HOUSEHOLD_CLASSES: tuple[str, ...] = (
    "aerosol_cans",
    "aluminum_food_cans",
    "aluminum_soda_cans",
    "cardboard_boxes",
    "cardboard_packaging",
    "clothing",
    "coffee_grounds",
    "disposable_plastic_cutlery",
    "eggshells",
    "food_waste",
    "glass_beverage_bottles",
    "glass_cosmetic_containers",
    "glass_food_jars",
    "magazines",
    "newspaper",
    "office_paper",
    "paper_cups",
    "plastic_cup_lids",
    "plastic_detergent_bottles",
    "plastic_food_containers",
    "plastic_shopping_bags",
    "plastic_soda_bottles",
    "plastic_straws",
    "plastic_trash_bags",
    "plastic_water_bottles",
    "shoes",
    "steel_food_cans",
    "styrofoam_cups",
    "styrofoam_food_containers",
    "tea_bags",
)

# 类名 -> GB/T 四大类（taxonomy 规范 key）
HOUSEHOLD_TO_COARSE4: dict[str, str] = {
    # --- 可回收物：金属 / 纸 / 玻璃 / 织物 / 硬质塑料 ---
    "aluminum_food_cans": "recyclable",
    "aluminum_soda_cans": "recyclable",
    "steel_food_cans": "recyclable",
    "cardboard_boxes": "recyclable",
    "cardboard_packaging": "recyclable",
    "clothing": "recyclable",
    "glass_beverage_bottles": "recyclable",
    "glass_cosmetic_containers": "recyclable",
    "glass_food_jars": "recyclable",
    "magazines": "recyclable",
    "newspaper": "recyclable",
    "office_paper": "recyclable",
    "plastic_cup_lids": "recyclable",
    "plastic_detergent_bottles": "recyclable",
    "plastic_food_containers": "recyclable",
    "plastic_soda_bottles": "recyclable",
    "plastic_water_bottles": "recyclable",
    # --- 有害垃圾 ---
    "aerosol_cans": "hazardous",           # 压力罐（油漆桶/杀虫剂同形态）
    # --- 厨余垃圾 ---
    "coffee_grounds": "kitchen",
    "eggshells": "kitchen",
    "food_waste": "kitchen",
    "tea_bags": "kitchen",
    # --- 其他垃圾 ---
    "disposable_plastic_cutlery": "residual",
    "paper_cups": "residual",              # 淋膜一次性纸杯（纸塑复合）
    "plastic_shopping_bags": "residual",
    "plastic_straws": "residual",
    "plastic_trash_bags": "residual",
    "shoes": "residual",                   # 多数城市口径；地区存在争议，已记入模型卡
    "styrofoam_cups": "residual",          # 发泡聚苯乙烯不可回收
    "styrofoam_food_containers": "residual",
}

# 类名 -> 12 细类（仅在有明确同义项时登记；None -> -1，不参与细类头训练）
HOUSEHOLD_TO_FINE12: dict[str, str | None] = {
    "aluminum_food_cans": "metal",
    "aluminum_soda_cans": "metal",
    "steel_food_cans": "metal",
    "cardboard_boxes": "cardboard",
    "cardboard_packaging": "cardboard",
    "clothing": "clothes",
    "glass_beverage_bottles": "white-glass",
    "glass_cosmetic_containers": "white-glass",
    "glass_food_jars": "white-glass",
    "magazines": "paper",
    "newspaper": "paper",
    "office_paper": "paper",
    "plastic_cup_lids": "plastic",
    "plastic_detergent_bottles": "plastic",
    "plastic_food_containers": "plastic",
    "plastic_soda_bottles": "plastic",
    "plastic_water_bottles": "plastic",
    "coffee_grounds": "biological",
    "eggshells": "biological",
    "food_waste": "biological",
    "tea_bags": "biological",
    "disposable_plastic_cutlery": "trash",
    "paper_cups": "trash",
    "plastic_shopping_bags": "trash",
    "plastic_straws": "trash",
    "plastic_trash_bags": "trash",
    "shoes": "shoes",
    "styrofoam_cups": "trash",
    "styrofoam_food_containers": "trash",
    # 无对应细类（class_id=-1，不参与细类头）
    "aerosol_cans": None,
}

# 逐类判据（论文/模型卡披露用；未列出的按 GB/T 明示例项直接对应）
HOUSEHOLD_REASON: dict[str, str] = {
    "aerosol_cans": "压力喷雾罐（油漆/杀虫剂同形态）按有害垃圾口径",
    "clothing": "废旧纺织物按可回收物口径（GB/T 可回收物示例）",
    "disposable_plastic_cutlery": "一次性塑料刀叉勺（受污染、低值）按其他垃圾口径",
    "paper_cups": "一次性淋膜纸杯不可回收（纸塑复合），按其他垃圾口径",
    "plastic_cup_lids": "硬质塑料杯盖，与硬质塑料容器同口径",
    "plastic_food_containers": "硬质塑料餐盒/容器按可回收物口径",
    "plastic_shopping_bags": "薄塑料袋/购物袋按其他垃圾口径（与硬质塑料容器口径区分）",
    "plastic_straws": "一次性塑料吸管按其他垃圾口径",
    "plastic_trash_bags": "垃圾袋（受污染，不可回收）",
    "shoes": "多数城市归其他垃圾；存在地区争议，不扩大声明",
    "styrofoam_cups": "发泡聚苯乙烯餐盒/杯不可回收",
    "styrofoam_food_containers": "发泡聚苯乙烯餐盒不可回收",
}


class HouseholdError(RuntimeError):
    """目录/类名不符合冻结约定（禁止猜测）。"""


def _check() -> None:
    for name, key in HOUSEHOLD_TO_COARSE4.items():
        if key not in ("recyclable", "hazardous", "kitchen", "residual"):
            raise HouseholdError(f"household30 映射非法大类：{name} -> {key}")
    if set(HOUSEHOLD_CLASSES) != set(HOUSEHOLD_TO_COARSE4):
        missing = set(HOUSEHOLD_CLASSES) - set(HOUSEHOLD_TO_COARSE4)
        extra = set(HOUSEHOLD_TO_COARSE4) - set(HOUSEHOLD_CLASSES)
        raise HouseholdError(f"冻结名单与映射表不一致 missing={missing} extra={extra}")
    if set(HOUSEHOLD_TO_FINE12) != set(HOUSEHOLD_TO_COARSE4):
        missing = set(HOUSEHOLD_TO_COARSE4) - set(HOUSEHOLD_TO_FINE12)
        extra = set(HOUSEHOLD_TO_FINE12) - set(HOUSEHOLD_TO_COARSE4)
        raise HouseholdError(f"细类表与大类表类名不一致 missing={missing} extra={extra}")


_check()


def coarse4_of_household(class_name: str) -> str:
    try:
        return HOUSEHOLD_TO_COARSE4[class_name]
    except KeyError:
        raise HouseholdError(
            f"未登记的 household30 类目录 {class_name!r}；"
            f"请先在 gbt/household.py 登记（禁止猜测）。已登记：{sorted(HOUSEHOLD_TO_COARSE4)}"
        ) from None


def fine12_of_household(class_name: str) -> str | None:
    coarse4_of_household(class_name)
    return HOUSEHOLD_TO_FINE12[class_name]


def scan_files(raw_root: Path | None = None) -> list[dict]:
    """扫描 default/real_world 两个变体，返回 [{class, variant, rel_path, abs_path}]。"""
    root = Path(raw_root) if raw_root is not None else RAW_ROOT
    if not root.is_dir():
        raise HouseholdError(f"household30 根目录不存在：{root}（先解压数据集）")
    out: list[dict] = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        coarse4_of_household(cls_dir.name)          # 未登记类在此报错
        for variant in VARIANTS:
            vdir = cls_dir / variant
            if not vdir.is_dir():
                raise HouseholdError(f"缺少变体目录：{vdir}")
            for f in sorted(vdir.iterdir()):
                if f.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
                    continue
                out.append({
                    "class": cls_dir.name, "variant": variant,
                    "abs_path": f, "rel_path": f.relative_to(REPO_ROOT).as_posix(),
                })
    if not out:
        raise HouseholdError(f"{root} 下未扫描到任何图片")
    return out