# -*- coding: utf-8 -*-
"""clf4.prompts4 - GB/T 19095-2019 四大类的 CLIP 文本提示词库（D-39）。

作用
----
给 CLIP 零样本分类提供"词表"。与 12 细类头不同，这里的词表是**开放**的：
只要写清"这个东西叫什么"，CLIP 就能对训练集里没有见过的物体做判断
（用户实拍：不锈钢盆、陶瓷碗、旧台灯罩等）。

为什么用英文
------------
CLIP 的文本编码器是英文语料训练的，中文会被切成字节级 BPE，语义几乎失效。
因此 `en` 是真正送进模型的字符串，`zh` 只用于界面显示。

结构
----
每条 = 一个"物体"（obj_key），归属一个 GB/T 大类（cid）。
同一物体可配多条模板（TEMPLATES）做提示词集成（prompt ensembling），
按物体平均后再归一化，既得到**物体名**也得到**类概率**。

依据：docs\\40_CLIP零样本增强设计.md
"""

from __future__ import annotations

from clf4.mapping import CATEGORY_KEYS

__all__ = ["TEMPLATES", "OBJECTS", "obj_meta", "objects_of", "class_prompt_table",
           "n_objects", "PROMPT_BANK_VERSION"]

PROMPT_BANK_VERSION = "1.0.0"

# 提示词模板（{} 处填物体名词）。4 条模板是准确率与开销的折中：
# 实测模板数从 1 增到 4，四分类零样本准确率提升明显；再往上收益递减。
TEMPLATES: tuple[str, ...] = (
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a photo of a {} on the ground.",
    "a photo of a {} in a household.",
)

# (obj_key, cid, en, zh)
#   obj_key 用于去重与命名；cid 为 GB/T 四大类序号（见 clf4.mapping.CATEGORY_KEYS）：
#     0 可回收物 / 1 有害垃圾 / 2 厨余垃圾 / 3 其他垃圾
OBJECTS: tuple[tuple[str, int, str, str], ...] = (
    # ---------------- 0 可回收物 ----------------
    ("paper", 0, "a sheet of waste paper", "废纸"),
    ("newspaper", 0, "a stack of old newspapers", "旧报纸"),
    ("cardboard", 0, "a flattened cardboard box", "纸箱/纸板"),
    ("book", 0, "an old book", "旧书"),
    ("magazine", 0, "an old magazine", "旧杂志"),
    ("milk_carton", 0, "a paper beverage carton", "牛奶/饮料纸盒"),
    ("plastic_bottle", 0, "an empty plastic drink bottle", "塑料瓶"),
    ("plastic_container", 0, "a plastic food container", "塑料餐盒"),
    ("plastic_bucket", 0, "a plastic bucket", "塑料桶"),
    ("plastic_toy", 0, "a plastic toy", "塑料玩具"),
    ("plastic_hanger", 0, "a plastic clothes hanger", "塑料衣架"),
    ("glass_bottle", 0, "an empty glass bottle", "玻璃瓶"),
    ("glass_jar", 0, "a glass jar", "玻璃罐"),
    ("wine_glass", 0, "a broken wine glass", "玻璃酒杯"),
    ("aluminium_can", 0, "an empty aluminium drink can", "易拉罐"),
    ("tin_can", 0, "an empty food tin can", "金属罐头盒"),
    ("steel_pot", 0, "a stainless steel cooking pot", "不锈钢锅/盆"),
    ("steel_bowl", 0, "a stainless steel bowl", "不锈钢碗/盆"),
    ("metal_spoon", 0, "a metal spoon", "金属勺"),
    ("metal_pan", 0, "a metal frying pan", "金属平底锅"),
    ("metal_kettle", 0, "a stainless steel kettle", "不锈钢水壶"),
    ("metal_lid", 0, "a metal jar lid", "金属瓶盖"),
    ("metal_cutlery", 0, "metal forks and knives", "金属餐具"),
    ("clothes", 0, "a pile of old clothes", "旧衣物"),
    ("shoes", 0, "a pair of worn-out shoes", "旧鞋"),
    ("towel", 0, "an old towel", "旧毛巾"),
    ("blanket", 0, "an old blanket", "旧毛毯"),
    ("teddy_bear", 0, "a used soft toy", "毛绒玩具"),
    ("recyclable_generic", 0, "recyclable household waste", "可回收物（泛指）"),
    ("recyclable_bin", 0, "a recycling bin full of clean waste", "可回收物收集桶"),

    # ---------------- 1 有害垃圾 ----------------
    ("battery_aa", 1, "a used AA battery", "废电池（5/7号）"),
    ("battery_button", 1, "a button cell battery", "纽扣电池"),
    ("battery_lithium", 1, "a swollen lithium phone battery", "废锂电池/充电电池"),
    ("battery_pack", 1, "a used lead-acid battery", "废蓄电池"),
    ("fluorescent_tube", 1, "a used fluorescent light tube", "废荧光灯管"),
    ("cfl_bulb", 1, "a used compact fluorescent light bulb", "废节能灯"),
    ("mercury_thermometer", 1, "a broken mercury thermometer", "废水银温度计"),
    ("expired_medicine", 1, "expired medicine pills", "过期药品"),
    ("pill_bottle", 1, "a medicine bottle", "药瓶"),
    ("paint_can", 1, "a paint can with leftover paint", "废油漆桶"),
    ("paint_brush", 1, "a paint brush covered in paint", "废油漆刷"),
    ("pesticide_bottle", 1, "a pesticide bottle", "杀虫剂瓶"),
    ("aerosol_can", 1, "an aerosol spray can", "气雾喷雾罐"),
    ("nail_polish", 1, "a bottle of nail polish", "指甲油"),
    ("ink_cartridge", 1, "a printer ink cartridge", "废墨盒"),
    ("toner_cartridge", 1, "a printer toner cartridge", "废硒鼓"),
    ("syringe", 1, "a used medical syringe", "废注射器"),
    ("hazardous_generic", 1, "hazardous household waste", "有害垃圾（泛指）"),
    ("hazardous_bin", 1, "a red hazardous waste bin", "有害垃圾收集桶"),

    # ---------------- 2 厨余垃圾 ----------------
    ("banana_peel", 2, "a banana peel", "香蕉皮"),
    ("apple_core", 2, "an apple core", "苹果核"),
    ("orange_peel", 2, "orange peels", "橘子皮"),
    ("watermelon_rind", 2, "a watermelon rind", "西瓜皮"),
    ("vegetable_scraps", 2, "vegetable scraps", "菜叶菜梗"),
    ("leftover_rice", 2, "leftover rice", "剩饭"),
    ("leftover_noodles", 2, "leftover noodles", "剩面条"),
    ("leftover_meal", 2, "leftover cooked food", "剩菜"),
    ("bread", 2, "a piece of stale bread", "过期面包"),
    ("eggshell", 2, "broken eggshells", "蛋壳"),
    ("fish_bone", 2, "fish bones", "鱼骨"),
    ("small_bone", 2, "a small animal bone", "小骨头"),
    ("tea_leaves", 2, "used tea leaves", "茶渣"),
    ("coffee_grounds", 2, "used coffee grounds", "咖啡渣"),
    ("fruit_pit", 2, "a fruit pit", "果核"),
    ("corn_cob", 2, "a corn cob", "玉米芯"),
    ("spoiled_fruit", 2, "a spoiled rotten fruit", "腐烂水果"),
    ("expired_food", 2, "spoiled expired food", "过期食品"),
    ("meat_scraps", 2, "raw meat scraps", "肉类边角料"),
    ("kitchen_generic", 2, "kitchen food waste", "厨余垃圾（泛指）"),
    ("kitchen_bin", 2, "a green kitchen waste bin", "厨余垃圾收集桶"),

    # ---------------- 3 其他垃圾 ----------------
    ("used_tissue", 3, "a used tissue", "用过的纸巾"),
    ("toilet_paper", 3, "used toilet paper", "卫生纸"),
    ("paper_towel", 3, "a used paper towel", "厨房纸巾"),
    ("diaper", 3, "a disposable baby diaper", "尿不湿"),
    ("sanitary_pad", 3, "a used sanitary pad", "卫生巾"),
    ("cigarette_butt", 3, "a cigarette butt", "烟蒂"),
    ("ceramic_shard", 3, "a broken ceramic shard", "陶瓷碎片"),
    ("broken_mug", 3, "a broken ceramic mug", "破碎陶瓷杯"),
    ("porcelain_plate", 3, "a broken porcelain plate", "破碎瓷盘"),
    ("large_bone", 3, "a large animal bone", "大骨头"),
    ("seashell", 3, "seashells", "贝壳"),
    ("durian_shell", 3, "a durian shell", "榴莲壳"),
    ("coconut_shell", 3, "a coconut shell", "椰子壳"),
    ("chopsticks", 3, "disposable wooden chopsticks", "一次性筷子"),
    ("toothbrush", 3, "a used toothbrush", "旧牙刷"),
    ("toothpaste_tube", 3, "an empty toothpaste tube", "牙膏皮"),
    ("straw", 3, "a used plastic straw", "塑料吸管"),
    ("face_mask", 3, "a used disposable face mask", "用过的口罩"),
    ("styrofoam_box", 3, "a styrofoam takeaway box", "泡沫餐盒"),
    ("dirty_plastic_bag", 3, "a dirty used plastic bag", "污损塑料袋"),
    ("pen", 3, "a used ballpoint pen", "旧笔"),
    ("adhesive_tape", 3, "a roll of used adhesive tape", "胶带"),
    ("cat_litter", 3, "used cat litter", "猫砂"),
    ("hair", 3, "a clump of hair", "毛发"),
    ("chewing_gum", 3, "chewed chewing gum", "口香糖"),
    ("dust_sweepings", 3, "household dust and sweepings", "尘土/扫地灰"),
    ("residual_generic", 3, "non-recyclable general waste", "其他垃圾（泛指）"),
    ("residual_bin", 3, "a grey general waste bin", "其他垃圾收集桶"),
)

# 校验：cid 必须落在四大类内；obj_key 不得重复
_CIDS = set(range(len(CATEGORY_KEYS)))
_KEYS = [o[0] for o in OBJECTS]
assert len(set(_KEYS)) == len(_KEYS), "OBJECTS 的 obj_key 有重复"
for _o in OBJECTS:
    assert _o[1] in _CIDS, "OBJECTS 的 cid 越界：%r" % (_o,)


def obj_meta() -> list[dict]:
    """每个物体一条元数据（含其全部英文模板），顺序与 embedding 行一一对应。"""
    out = []
    for key, cid, en, zh in OBJECTS:
        out.append({"key": key, "cid": int(cid), "en": en, "zh": zh,
                    "coarse": CATEGORY_KEYS[int(cid)],
                    "prompts": [t.format(en) for t in TEMPLATES]})
    return out


def objects_of(cid: int) -> list[dict]:
    return [m for m in obj_meta() if m["cid"] == int(cid)]


def class_prompt_table() -> dict:
    """四大类的中文名与物体数（用于模型卡与界面说明）。"""
    from clf4.mapping import CATEGORY_ZH
    return {CATEGORY_KEYS[c]: {"zh": CATEGORY_ZH[CATEGORY_KEYS[c]],
                               "n_objects": sum(1 for o in OBJECTS if o[1] == c)}
            for c in range(len(CATEGORY_KEYS))}


def n_objects() -> int:
    return len(OBJECTS)