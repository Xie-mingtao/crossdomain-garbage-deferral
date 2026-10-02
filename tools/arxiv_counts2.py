# -*- coding: utf-8 -*-
import sys, time, urllib.parse, urllib.request, re
sys.stdout.reconfigure(encoding="utf-8")
queries = [
    'all:"waste classification"',
    'all:"waste image classification"',
    'all:"garbage classification"',
    'all:"selective classification" AND all:"distribution shift"',
    'all:"calibration" AND all:"distribution shift"',
]
hdr = {"User-Agent": "Mozilla/5.0 (research-literature-check; mailto:student@example.com)"}
for q in queries:
    url = "http://export.arxiv.org/api/query?search_query=%s&start=0&max_results=1" % urllib.parse.quote(q)
    got = False
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=hdr)
            raw = urllib.request.urlopen(req, timeout=45).read().decode("utf-8")
            m = re.search(r"<opensearch:totalResults[^>]*>(\d+)<", raw)
            print("%-62s total=%s" % (q, m.group(1) if m else "?"), flush=True)
            got = True
            break
        except Exception as e:
            print("   retry %d: %s" % (attempt, e), flush=True)
            time.sleep(12)
    if not got:
        print("%-62s FAILED" % q, flush=True)
    time.sleep(12)