"""tools/autolearn_seed_local - 用本地未入池图片跑一轮「自动采集->共识标注->入库」。"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(r"D:\wood")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="artifacts/autolearn/autolearn.db")
    ap.add_argument("--raw", default="data4/raw")
    ap.add_argument("--samples", default="data4/splits/samples4v3.csv")
    ap.add_argument("--limit", type=int, default=800)
    ap.add_argument("--out", default="artifacts/autolearn/seed_report.json")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    import csv
    from app.autolearn import labeling, store as st
    cls = [v for k, v in vars(st).items() if isinstance(v, type) and k.endswith("Store")][0]
    s = cls(str(ROOT / a.db))
    used = set()
    with open(ROOT / a.samples, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            used.add(str(Path(r["rel_path"]).resolve()).lower())
    raws = []
    for p in sorted((ROOT / a.raw).rglob("*")):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and str(p.resolve()).lower() not in used:
            raws.append(p)
    raws = raws[: a.limit]
    acc = rej = err = 0
    labels = {}
    for p in raws:
        try:
            res = labeling.auto_label(str(p))
        except Exception as exc:
            err += 1
            continue
        status = "accepted" if res.get("accepted") else "rejected"
        lab = res.get("label")
        if status == "accepted":
            acc += 1
            labels[lab] = labels.get(lab, 0) + 1
        else:
            rej += 1
        data = p.read_bytes()
        sha1 = hashlib.sha1(data).hexdigest()[:16]
        try:
            s.add_candidate(sha1, str(p), triggers=("new_class",), auto_label=lab,
                            label_source="consensus", source="local_unused",
                            consensus=float(res.get("consensus") or 0.0), status=status)
        except Exception:
            err += 1
    rep = {"scanned": len(raws), "accepted": acc, "rejected": rej, "error": err,
           "labels": labels, "db_stats": s.stats() if hasattr(s, "stats") else None}
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
