# -*- coding: utf-8 -*-
import sys, json, glob, re, io
sys.stdout.reconfigure(encoding="utf-8")
CJK = re.compile(r"[\u4e00-\u9fff]")
found = []
for path in sorted(glob.glob(r"D:\wood\oa\works-*.json")) + sorted(glob.glob(r"D:\wood\oa\xref-*.json")):
    try:
        d = json.load(io.open(path, encoding="utf-8"))
    except Exception as e:
        continue
    items = []
    if isinstance(d, dict) and "message" in d and isinstance(d["message"], dict):
        items = d["message"].get("items", [])
    elif isinstance(d, dict) and "results" in d:
        items = d["results"]
    elif isinstance(d, list):
        items = d
    for it in items:
        if not isinstance(it, dict):
            continue
        title = it.get("display_name") or it.get("title") or ""
        if isinstance(title, list):
            title = title[0] if title else ""
        lang = it.get("language") or ""
        if CJK.search(title) or lang == "zh":
            jr = ""
            host = it.get("host_venue") or it.get("primary_location") or {}
            if isinstance(host, dict):
                jr = (host.get("display_name") or (host.get("source") or {}).get("display_name") or "") if host else ""
            j2 = it.get("container-title") or []
            if isinstance(j2, list) and j2:
                jr = j2[0]
            yr = it.get("publication_year") or (it.get("issued", {}).get("date-parts", [[None]])[0][0] if it.get("issued") else None)
            auth = it.get("authorships") or []
            names = ", ".join(a.get("author", {}).get("display_name", "") for a in auth[:3]) if auth else ""
            if not names:
                au = it.get("author") or []
                names = ", ".join((a.get("family", "") + a.get("given", "")[:6]) for a in au[:3])
            doi = it.get("doi") or ""
            vol = it.get("biblio", {}).get("volume") or ""
            iss = it.get("biblio", {}).get("issue") or ""
            fp = it.get("biblio", {}).get("first_page") or ""
            lp = it.get("biblio", {}).get("last_page") or ""
            found.append((path.split("\\")[-1], yr, names, title[:80], jr[:40], vol, iss, fp, lp, doi))
print("total CJK items:", len(found))
for f in found:
    print(" | ".join(str(x) for x in f))