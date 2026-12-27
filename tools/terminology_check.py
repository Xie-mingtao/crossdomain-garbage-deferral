"""tools/terminology_check.py - 论文术语与口径一致性终检。

检查项
------
- 禁用/过时表述：我们、自动训练、自动学习、升级率、子类 等（双场景下“社区居民”为合法用语）；
- 易混术语的计数：临时区 / 临时分类区、复核率 / 弃权率 / 升级率；
- 必备术语是否出现；
- 关键数字与评测口径是否成组出现（0.9180/0.9318/0.9222/5.8%/1.7% 等）。

输出 JSON + Markdown，便于在定稿前逐条核对。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

BANNED = {
    "我们": "论文不使用第一人称",
    "自动训练": "场景口径为人工标注沉淀，不承诺自动训练",
    "自动学习": "同上；旧称自动学习闭环已归档",
    "升级率": "统一术语为复核率",
    "子类": "统一术语为细类",
    "准确度": "统一术语为准确率",
}
PAIRS = {
    "临时区": "临时分类区（首次出现后可用简称）",
    "临时分类区": "完整术语",
    "复核率": "主术语",
    "弃权率": "旧口径，正文应统一为复核率",
}
REQUIRED = ["分拣流水线", "复核率", "临时分类区", "迁移学习", "轻量化", "多任务",
            "知识蒸馏", "三级决策", "FP16", "INT8", "ONNX Runtime", "GB/T 19095—2019"]
KEY_NUMBERS = ["0.9180", "0.9318", "0.9222", "5.8%", "1.7%", "8.07", "7.72",
               "4.16", "9.13", "39,147", "2,830", "5,023",
               "1,053", "84.16%", "1.98", "92.05%", "92.45%"]


def paragraphs(docx: Path):
    from docx import Document
    d = Document(str(docx))
    return [p.text.strip() for p in d.paragraphs if p.text.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default="论文_轻量化迁移学习驱动的垃圾投放引导系统_草稿.docx")
    ap.add_argument("--out-json", default="artifacts/thesis/terminology_check.json")
    ap.add_argument("--out-md", default="artifacts/thesis/terminology_check.md")
    args = ap.parse_args(argv)
    docx = Path(args.docx); docx = docx if docx.is_absolute() else ROOT / docx
    paras = paragraphs(docx)
    text = "\n".join(paras)

    banned_hits = []
    for term, why in BANNED.items():
        for i, p in enumerate(paras):
            if term in p:
                banned_hits.append({"term": term, "why": why, "paragraph": i, "context": p[:100]})
    pair_counts = {t: text.count(t) for t in PAIRS}
    missing = [t for t in REQUIRED if t not in text]
    num_counts = {n: text.count(n) for n in KEY_NUMBERS}
    missing_nums = [n for n in KEY_NUMBERS if text.count(n) == 0]

    report = {"docx": str(docx), "n_paragraphs": len(paras),
              "banned_hits": banned_hits, "pair_counts": pair_counts,
              "missing_terms": missing, "key_number_counts": num_counts,
              "missing_key_numbers": missing_nums,
              "passed": not banned_hits and not missing and not missing_nums}
    outj = Path(args.out_json); outj = outj if outj.is_absolute() else ROOT / outj
    outj.parent.mkdir(parents=True, exist_ok=True)
    outj.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    lines = ["# 术语与口径终检", "", "- 文档：`%s`" % docx.name,
             "- 段落数：%d" % len(paras), "- 结论：%s" % ("通过" if report["passed"] else "有待处理项"), ""]
    lines.append("## 禁用/过时表述")
    if banned_hits:
        for h in banned_hits:
            lines.append("- **%s**（%s）第 %d 段：%s" % (h["term"], h["why"], h["paragraph"], h["context"]))
    else:
        lines.append("- 未发现。")
    lines += ["", "## 术语计数", ""]
    for t, c in pair_counts.items():
        lines.append("- %s：%d 次（%s）" % (t, c, PAIRS[t]))
    lines += ["", "## 缺失必备术语", ""]
    lines.append("- " + ("、".join(missing) if missing else "无"))
    lines += ["", "## 关键数字", ""]
    for n, c in num_counts.items():
        lines.append("- %s：%d 次" % (n, c))
    lines += ["", "## 缺失关键数字", ""]
    lines.append("- " + ("、".join(missing_nums) if missing_nums else "无"))
    outm = Path(args.out_md); outm = outm if outm.is_absolute() else ROOT / outm
    outm.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "banned": len(banned_hits),
                      "missing": missing, "missing_numbers": missing_nums}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
