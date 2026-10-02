import sys, io, re
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\template_xml.txt", encoding="utf-8").read()
t = re.sub(r'\sxmlns:[a-zA-Z0-9]+="[^"]*"', '', t)
chunks = t.split("#### ")
for chunk in chunks:
    name = chunk.split("\n")[0]
    if name.startswith("TABLE0"):
        print("#### " + chunk[:6000])