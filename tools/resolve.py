import json, os
names = [l.strip() for l in open(r"D:\wood\oa\names.txt", encoding="utf-8") if l.strip()]
def rors_of(r):
    out = set()
    for key in ("last_known_institutions", "affiliations"):
        for a in r.get(key) or []:
            inst = a.get("institution", a)
            if isinstance(inst, dict) and inst.get("ror"):
                out.add(inst["ror"])
    return out
rows = []
for i, name in enumerate(names, 1):
    p = r"D:\wood\oa\author-%d.json" % i
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception:
        rows.append((name, "-", "PARSE-ERR")); continue
    best = None
    for r in d.get("results", []):
        score = ("https://ror.org/00rzspn62" in rors_of(r), r.get("works_count") or 0)
        if best is None or score > best[0]:
            best = (score, r)
    if not best:
        rows.append((name, "-", "NO-HIT")); continue
    r = best[1]
    inst = r["last_known_institutions"][0].get("display_name", "?") if r.get("last_known_institutions") else "?"
    rows.append((name, r["id"].rsplit("/", 1)[-1], "%s | works=%s | h=%s | %s" % (r["display_name"], r.get("works_count"), (r.get("summary_stats") or {}).get("h_index"), inst)))
with open(r"D:\wood\oa\resolved.txt", "w", encoding="utf-8") as f:
    for name, aid, info in rows:
        f.write("%s\t%s\t%s\n" % (name, aid, info))
        print("%-30s %-13s %s" % (name, aid, info))
