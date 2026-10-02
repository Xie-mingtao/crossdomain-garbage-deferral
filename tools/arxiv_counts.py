# -*- coding: utf-8 -*-
import sys, io, time, urllib.parse, urllib.request, re
sys.stdout.reconfigure(encoding="utf-8")
queries = [
    'all:"waste classification"',
    'all:"waste image classification"',
    'all:"garbage classification"',
    'all:"selective classification" AND all:"distribution shift"',
    'all:"calibration" AND all:"distribution shift"',
    'all:"learning to defer"',
]
for q in queries:
    url = "http://export.arxiv.org/api/query?search_query=%s&start=0&max_results=1" % urllib.parse.quote(q)
    try:
        raw = urllib.request.urlopen(url, timeout=30).read().decode("utf-8")
        m = re.search(r"<opensearch:totalResults[^>]*>(\d+)<", raw)
        print("%-62s total=%s" % (q, m.group(1) if m else "?"))
    except Exception as e:
        print("%-62s ERROR %s" % (q, e))
    time.sleep(3.5)