import json, collections
lines = [l.rstrip("\n") for l in open(r"D:\wood\oa\s2resolved.txt", encoding="utf-8") if "\t" in l]
for i, l in enumerate(lines, 1):
    name, aid, info = l.split("\t", 2)
    try:
        d = json.load(open(r"D:\wood\oa\s2p-%d.json" % i, encoding="utf-8"))
    except Exception:
        print(name, "NO DATA"); continue
    ps = [p for p in d.get("data", []) if (p.get("year") or 0) >= 2024]
    ps.sort(key=lambda p: -(p.get("year") or 0))
    venues = collections.Counter(p.get("venue") or "?" for p in ps)
    print("## %s  (2024+ = %d)" % (name, len(ps)))
    print("   venues:", "; ".join("%s(%d)" % (v, c) for v, c in venues.most_common(4)))
    for p in ps[:3]:
        print("   -", (p.get("year") or "?"), (p.get("title") or "")[:130], "|", (p.get("venue") or "")[:45])
