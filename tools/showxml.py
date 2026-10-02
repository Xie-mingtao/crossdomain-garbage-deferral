import sys, io, re
sys.stdout.reconfigure(encoding="utf-8")
t = io.open(r"D:\wood\tools\template_xml.txt", encoding="utf-8").read()
t = re.sub(r'\sxmlns:[a-zA-Z0-9]+="[^"]*"', '', t)
chunks = t.split("#### ")
want = sys.argv[1:]
for chunk in chunks:
    name = chunk.split("\n")[0]
    if name in want:
        print("#### " + chunk[:4000])
        print()