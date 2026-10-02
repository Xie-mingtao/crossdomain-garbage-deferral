import re, html, sys
src = r"D:\wood\raw\mn-staff-academic.html"
raw = open(src, encoding="utf-8", errors="replace").read()
blocks = re.split(r"<h2>(.*?)</h2>", raw)
for i in range(1, len(blocks), 2):
    rank = html.unescape(blocks[i]).strip()
    body = blocks[i+1]
    m = re.search(r'"researcherProfilesQueries":\s*\[(.*?)\]', body, re.S)
    emails = re.findall(r'"([^"]+@[^"]+)"', m.group(1)) if m else []
    print("## %s (%d)" % (rank, len(emails)))
    for e in emails:
        print("   ", e)
