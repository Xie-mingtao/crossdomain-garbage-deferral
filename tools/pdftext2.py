import re, zlib, sys

def get_objects(data):
    objs = {}
    for m in re.finditer(rb"(\d+)\s+(\d+)\s+obj\b", data):
        num = int(m.group(1))
        start = m.end()
        e = data.find(b"endobj", start)
        objs[num] = data[start:e if e > 0 else len(data)]
    return objs

def stream_of(body):
    m = re.search(rb"stream\r?\n", body)
    if not m: return None
    s = m.end()
    e = body.rfind(b"endstream")
    raw = body[s:e]
    if b"/FlateDecode" in body[:m.start()]:
        try: return zlib.decompress(raw)
        except Exception:
            try: return zlib.decompressobj().decompress(raw)
            except Exception: return None
    return raw

def parse_cmap(txt):
    cmap = {}
    for m in re.finditer(rb"beginbfchar(.*?)endbfchar", txt, re.S):
        for a, b in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", m.group(1)):
            src = int(a, 16)
            try: dst = bytes.fromhex(b.decode()).decode("utf-16-be", "ignore")
            except Exception: dst = ""
            cmap[(len(a)//2, src)] = dst
    for m in re.finditer(rb"beginbfrange(.*?)endbfrange", txt, re.S):
        for a, b, c in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", m.group(1)):
            lo, hi = int(a,16), int(b,16); base = int(c,16)
            for k in range(hi - lo + 1):
                try: dst = chr(base + k)
                except Exception: dst = ""
                cmap[(len(a)//2, lo + k)] = dst
    return cmap

def build(data):
    objs = get_objects(data)
    # font name -> cmap, resolved per page resource dicts
    name_maps = {}
    for num, body in objs.items():
        mres = re.search(rb"/Font\s*<<(.*?)>>", body, re.S)
        if not mres: continue
        for fname, ref in re.findall(rb"/(\w+)\s+(\d+)\s+0\s+R", mres.group(1)):
            fo = objs.get(int(ref), b"")
            tu = re.search(rb"/ToUnicode\s+(\d+)\s+0\s+R", fo)
            if not tu: continue
            st = stream_of(objs.get(int(tu.group(1)), b""))
            if st: name_maps.setdefault(fname.decode(), {}).update(parse_cmap(st))
    return objs, name_maps

def text(path):
    data = open(path, "rb").read()
    objs, name_maps = build(data)
    merged = {}
    for d in name_maps.values(): merged.update(d)
    allmap = dict(merged)
    for d in name_maps.values():
        for k, v in d.items(): allmap.setdefault(k, v)
    out = []
    for num, body in objs.items():
        st = stream_of(body)
        if not st or (b"Tj" not in st and b"TJ" not in st): continue
        cur = allmap
        pos = 0
        for m in re.finditer(rb"/(\w+)\s+[\d.]+\s+Tf|\[[^\]]*\]\s*TJ|<[0-9A-Fa-f\s]*>\s*Tj|\(((?:\\.|[^\\()])*)\)\s*Tj|T\*|(Td|TD|ET)", st, re.S):
            tok = m.group(0)
            if m.group(1):
                cur = name_maps.get(m.group(1).decode(), allmap)
                continue
            if tok in (b"T*", b"ET"):
                out.append("\n"); continue
            for sm in re.finditer(rb"\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]+>", tok):
                raw = sm.group(0)
                if raw.startswith(b"("):
                    b = raw[1:-1]
                    b = re.sub(rb"\\(.)", lambda mm: mm.group(1), b)
                    for ch in b:
                        out.append(cur.get((1, ch), allmap.get((1, ch), " ")))
                else:
                    hx = re.sub(rb"\s", b"", raw[1:-1])
                    if len(hx) % 2: hx += b"0"
                    bs = bytes.fromhex(hx.decode())
                    n = 2 if (2, int.from_bytes(bs[:2], "big")) in allmap else 1
                    for i in range(0, len(bs), n):
                        code = int.from_bytes(bs[i:i+n], "big")
                        out.append(cur.get((n, code), allmap.get((n, code), " ")))
    t = "".join(out)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{2,}", "\n", t)
    return "\n".join(l.strip() for l in t.split("\n") if l.strip())

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(text(sys.argv[1]))
