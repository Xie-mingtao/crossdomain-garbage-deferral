p = r"D:\wood\tools\pdftext2.py"
s = open(p, encoding="utf-8").read()
s = s.replace('if tok in (b"T*", b"ET") or m.group(3):', 'if tok in (b"T*", b"ET"):')
s = s.replace('out.append(cur.get((1, ch), allmap.get((1, ch), chr(ch))))', 'out.append(cur.get((1, ch), allmap.get((1, ch), " ")))')
s = s.replace('out.append(cur.get((n, code), allmap.get((n, code), "")))', 'out.append(cur.get((n, code), allmap.get((n, code), " ")))')
s = s.replace('t = re.sub(r"[ \\t]+", " ", t)', 't = re.sub(r"[ \\t]{2,}", " ", t)')
open(p, "w", encoding="utf-8").write(s)
print("ok")
