# -*- coding: utf-8 -*-
"""按 DOI 拉取完整作者与卷期页码，用于准确著录。"""
import sys, json, time, urllib.parse, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
HDR = {"User-Agent": "proposal-ref-check/1.0 (mailto:student@example.edu)"}
DOIS = [
    "10.3788/lop202259.0415002",
    "10.3788/lop220603",
    "10.3788/aos202242.0415001",
    "10.3788/lop202259.1615004",
]
for doi in DOIS:
    url = "https://api.openalex.org/works/https://doi.org/" + doi + "?mailto=student@example.edu"
    try:
        req = urllib.request.Request(url, headers=HDR)
        d = json.loads(urllib.request.urlopen(req, timeout=45).read().decode("utf-8"))
    except Exception as e:
        print(doi, "ERROR", e); continue
    b = d.get("biblio") or {}
    src = ((d.get("primary_location") or {}).get("source") or {}).get("display_name")
    print("DOI      :", doi)
    print("title    :", d.get("display_name"))
    print("journal  :", src, "| year:", d.get("publication_year"), "| vol", b.get("volume"), "issue", b.get("issue"),
          "pages", b.get("first_page"), "-", b.get("last_page"))
    for a in d.get("authorships") or []:
        print("   author:", a["author"]["display_name"], "| corresponding:", a.get("is_corresponding"))
    print()
    time.sleep(1)