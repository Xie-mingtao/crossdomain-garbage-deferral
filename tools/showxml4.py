import sys, io, re
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\template_xml.txt", encoding="utf-8").read()
t = re.sub(r'\sxmlns:[a-zA-Z0-9]+="[^"]*"', '', t)
chunk = [c for c in t.split("#### ") if c.startswith("TABLE0")][0]
# find second <w:tr ...> block start
idx = chunk.find('<w:tr', chunk.find('<w:tr') + 5)
print(chunk[idx:idx+2600])