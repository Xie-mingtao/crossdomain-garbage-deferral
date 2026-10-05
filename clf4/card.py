"""clf4.card - 四分类分类器模型卡（`GET /classifier_card` 与论文附录共用）。

如实声明（禁止省略）
--------------------
- 12 细类 -> GB/T 19095-2019 四大类的**冻结映射**与**覆盖缺口**；
- 数据集来源/许可/引用（读 ``data4/splits/data_sources4.json``，缺失时显式标注）；
- 已知局限：四类样本极不均衡、camera-ready 场景未验证、研究原型不得用于实际投放指导；
- 主指标为 macro-F1（accuracy 会被"可回收物"主导）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from clf4.mapping import (CATEGORY_KEYS, CATEGORY_ZH, FINE_CLASSES, FINE_CLASS_ZH,
                          UNCOVERED_NOTES, coverage_note, mapping_table)

SCHEMA_VERSION = "1.0.0"
SCHEMA4_VERSION = "1.0.0"
DEFAULT_OUT = "artifacts/clf4/classifier_card.json"
DEFAULT_SPLITS = "data4/splits"


def _read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                              # noqa: BLE001
        return None


def _read_csv(path: Path) -> list:
    import csv
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build_card(run_id: str | None = None, backbone: str = "gcnet_eb3",
               image_size: int = 224, tau_conf: float = 0.60, tau_ent: float | None = None,
               memory_accept: float = 0.90, memory_hint: float = 0.95,
               onnx_path: str = "artifacts/clf4/models/gcnet_eb3.onnx",
               splits_dir: str = DEFAULT_SPLITS, tables_dir: str = "artifacts/clf4/tables",
               code_commit: str | None = None) -> dict:
    if code_commit is None:
        try:
            from analysis.lib.config import code_commit as _cc
            code_commit = _cc()
        except Exception:                                          # noqa: BLE001
            code_commit = None
    sources = _read_json(Path(splits_dir) / "data_sources4.json")
    manifest = _read_json(Path(splits_dir) / "split_manifest4.json")
    t8 = _read_csv(Path(tables_dir) / "T8_model_comparison.csv")
    t9 = _read_csv(Path(tables_dir) / "T9_per_class_metrics.csv")
    table = mapping_table()
    covered = {k: [row["fine"] for row in table if row["category"] == k] for k in CATEGORY_KEYS}

    card = {
        "schema_version": SCHEMA_VERSION,
        "classifier_schema_version": SCHEMA4_VERSION,
        "service": "app.serve (四分类投放引导原型)",
        "run_id": run_id,
        "backbone": backbone,
        "model_name": "GCNet-EB3 (GCNet global context blocks + EfficientNet-B3)",
        "image_size": image_size,
        "onnx_path": onnx_path,
        "preprocess": f"resize{image_size}_centercrop_imagenet_norm",
        "code_commit": code_commit,
        "output_schema": {"n_classes": 4, "order": list(CATEGORY_KEYS),
                          "order_zh": [CATEGORY_ZH[k] for k in CATEGORY_KEYS],
                          "note": "四类顺序冻结（可回收物/有害垃圾/厨余垃圾/其他垃圾）。"},
        "decision_policy": {"tau_conf": tau_conf, "tau_entropy": tau_ent,
                            "memory_accept_cos": memory_accept,
                            "memory_hint_cos": memory_hint,
                            "defer_if": "conf4 < tau_conf 或 entropy4 > tau_entropy",
                            "note": "阈值由 val 集标定后回填；未标定时如实标记为默认值。"},
        "mapping_12_to_4": table,
        "gb_standard": {"code": "GB/T 19095-2019", "name": "生活垃圾分类标志",
                        "categories": [{"key": k, "zh": CATEGORY_ZH[k]} for k in CATEGORY_KEYS]},
        "fine_classes": [{"id": row["fine_id"], "key": row["fine"], "zh": row["fine_zh"],
                          "category": row["category"]} for row in table],
        "coverage": {"covered": covered,
                     "uncovered_notes": {k: UNCOVERED_NOTES[k] for k in CATEGORY_KEYS},
                     "statement": coverage_note()},
        "training_data": {
            "dataset": "Kaggle Garbage Classification (12 classes)",
            "source_declared": bool(sources),
            "provenance": sources,
            "splits": manifest,
            "note": "仅在 train 上拟合；val 用于模型选择与阈值标定；test 只评一次。",
        },
        "metrics": {
            "primary": "macro-F1",
            "secondary": ["accuracy", "weighted-F1", "macro-precision", "macro-recall"],
            "model_comparison": t8,
            "per_class_main_model": t9,
            "note": "四类样本量极不均衡（可回收物 8 子类 vs 有害/厨余各 1 子类），"
                    "不得只报 accuracy。",
        },
        "known_limitations": [
            "研究原型：仅用于论文实验与答辩演示，不得用于实际投放指导。",
            "覆盖缺口见 coverage.uncovered_notes：厨余与有害各只有 1 个子类，"
            "不得声称可识别全部厨余/有害垃圾。",
            "『旧鞋』归其他垃圾存在地区争议（已注明）；普通无汞干电池各地口径不一。",
            "人工审核 v1 只做原型记忆（画像最近邻），不做在线再训练。",
            "概率与置信度来自单模型前向；未做 MC Dropout / 集成，不确定性为预测熵代理。",
        ],
        "references": [
            "GB/T 19095-2019《生活垃圾分类标志》",
            "Tan & Le, EfficientNet, ICML 2019",
            "Cao et al., GCNet: Non-local Networks Meet Squeeze-Excitation Networks, ICCV 2019",
            "Chhabra, Mao; Lin, Yuan - 垃圾分类迁移学习（GCNet-EB3 组合的实现参考）",
        ],
    }
    return card


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成四分类分类器模型卡")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--backbone", default="gcnet_eb3")
    ap.add_argument("--tau-conf", type=float, default=0.60)
    ap.add_argument("--tau-ent", type=float, default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    card = build_card(run_id=args.run_id, backbone=args.backbone,
                      tau_conf=args.tau_conf, tau_ent=args.tau_ent)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[clf4.card] 已写出 {out}（覆盖缺口 {len(card['coverage']['uncovered_notes'])} 条已声明）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
