import sys, io, re
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\template_xml.txt", encoding="utf-8").read()
t = re.sub(r'\sxmlns:[a-zA-Z0-9]+="[^"]*"', '', t)
for chunk in t.split("#### "):
    name = chunk.split("\n")[0]
    if name == "P021 image para":
        print(chunk[:1400])