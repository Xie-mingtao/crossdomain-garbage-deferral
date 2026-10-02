p = r"D:\wood\tools\pdftext2.py"
s = open(p, encoding="utf-8").read()
old = "for m in re.finditer(rb\"/(\\\\w+)\\\\s+[\\\\d.]+\\\\s+Tf|\\\\[(.*?)\\\\]\\\\s*TJ|\\\\((?://\\\\\\\\.|[^\\\\\\\\()])*\\\\)\\\\s*Tj|T\\\\*|(Td|TD|ET)\", st, re.S):"
lines = s.split("\n")
for i, l in enumerate(lines):
    if "for m in re.finditer(rb" in l and "Tf" in l:
        lines[i] = '        for m in re.finditer(rb"/(\\w+)\\s+[\\d.]+\\s+Tf|\\[[^\\]]*\\]\\s*TJ|<[0-9A-Fa-f\\s]*>\\s*Tj|\\(((?:\\\\.|[^\\\\()])*)\\)\\s*Tj|T\\*|(Td|TD|ET)", st, re.S):'
        print("patched line", i)
        break
open(p, "w", encoding="utf-8").write("\n".join(lines))
