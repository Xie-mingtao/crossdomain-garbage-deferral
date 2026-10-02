import json, collections
lines = [l.rstrip("\n") for l in open(r"D:\wood\oa\resolved.txt", encoding="utf-8") if "\tA" in l]
out = []
for i, l in enumerate(lines, 1):
    name, aid, info = l.split("\t", 2)
    d = json.load(open(r"D:\wood\oa\works-%d.json" % i, encoding="utf-8"))
    ws = d.get("results", [])
    topics = collections.Counter(); years = collections.Counter(); titles = []
    for w in ws:
        years[w.get("publication_year")] += 1
        for t in (w.get("topics") or [])[:1]:
            topics[t["display_name"]] += 1
        titles.append((w.get("publication_year"), w.get("display_name")))
    top = "; ".join("%s(%d)" % (t, c) for t, c in topics.most_common(4))
    titles.sort(key=lambda x: -(x[0] or 0))
    ex = " || ".join(t for _, t in titles[:2] if t)
    out.append("%-28s n=%2d %-28s %s\n      eg: %s" % (name, len(ws), str(dict(sorted(years.items()))), top, ex[:200]))
print("\n".join(out))
