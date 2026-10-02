import json
for i in range(1, 13):
    d = json.load(open(r"D:\wood\oa\xref-%d.json" % i, encoding="utf-8"))
    print("===== query", i, "=====")
    for it in d["message"]["items"]:
        t = (it.get("title") or ["?"])[0]
        au = it.get("author") or []
        a1 = (au[0].get("family", "") + " " + au[0].get("given", "")[:12]).strip() if au else "?"
        yr = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        ven = (it.get("container-title") or ["?"])[0]
        print("  %-6s %-5s %-38s | %s | cites=%s | %s" % (it.get("DOI"), yr, a1, t[:78], it.get("is-referenced-by-count"), ven[:38]))
