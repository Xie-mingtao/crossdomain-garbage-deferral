import sys, io, re
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\template_xml.txt", encoding="utf-8").read()
t = re.sub(r'\sxmlns:[a-zA-Z0-9]+="[^"]*"', '', t)
chunk = [c for c in t.split("#### ") if c.startswith("TABLE0")][0]
parts = chunk.split("<w:tr ")
print("rows:", len(parts) - 1)
print("<w:tr " + parts[2][:1500])