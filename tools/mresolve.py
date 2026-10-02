import json
names = [l.strip() for l in open(r"D:\wood\oa\mnames.txt", encoding="utf-8") if l.strip()]
rows = []
def insts(r):
    out = []
    for key in ("last_known_institutions", "affiliations"):
        for a in r.get(key) or []:
            inst = a.get("institution", a)
            if isinstance(inst, dict) and inst.get("display_name"):
                out.append(inst["display_name"])
    return out
for i, name in enumerate(names, 1):
    d = json.load(open(r"D:\wood\oa\mauthor-%d.json" % i, encoding="utf-8"))
    best = None
    for r in d.get("results", []):
        ins = insts(r)
        is_mum = any("Monash" in x for x in ins)
        score = (is_mum, r.get("works_count") or 0)
        if best is None or score > best[0]:
            best = (score, r)
    if not best:
        rows.append((name, "-", "NO-HIT")); continue
    r = best[1]
    rows.append((name, r["id"].rsplit("/", 1)[-1], "%s | works=%s | h=%s | %s" % (r["display_name"], r.get("works_count"), (r.get("summary_stats") or {}).get("h_index"), "; ".join(insts(r)[:3]))))
with open(r"D:\wood\oa\mresolved.txt", "w", encoding="utf-8") as f:
    for name, aid, info in rows:
        f.write("%s\t%s\t%s\n" % (name, aid, info))
        print("%-26s %-13s %s" % (name, aid, info[:110]))
