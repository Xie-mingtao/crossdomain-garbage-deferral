import json
names = [l.strip() for l in open(r"D:\wood\oa\mnames.txt", encoding="utf-8") if l.strip()]
rows = []
for i, name in enumerate(names, 1):
    d = json.load(open(r"D:\wood\oa\s2-%d.json" % i, encoding="utf-8"))
    best = None
    for r in d.get("data", []):
        affs = r.get("affiliations") or []
        is_m = any("Monash" in a for a in affs)
        score = (is_m, r.get("paperCount") or 0)
        if best is None or score > best[0]:
            best = (score, r)
    if not best:
        rows.append((name, "-", "NO-HIT")); continue
    r = best[1]
    rows.append((name, r["authorId"], "%s | papers=%s | h=%s | %s" % (r["name"], r.get("paperCount"), r.get("hIndex"), "; ".join((r.get("affiliations") or [])[:3]))))
with open(r"D:\wood\oa\s2resolved.txt", "w", encoding="utf-8") as f:
    for name, aid, info in rows:
        f.write("%s\t%s\t%s\n" % (name, aid, info))
        print("%-24s %-14s %s" % (name, aid, info[:100]))
