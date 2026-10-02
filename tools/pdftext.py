import sys, zlib, re

def streams(data):
    out=[]
    for m in re.finditer(rb"stream\r?\n", data):
        s=m.end()
        e=data.find(b"endstream", s)
        if e<0: continue
        raw=data[s:e]
        try: out.append(zlib.decompress(raw))
        except Exception:
            try: out.append(zlib.decompressobj().decompress(raw))
            except Exception: pass
    return out

unesc={b"n":b"\n",b"r":b"\r",b"t":b"\t",b"b":b"\b",b"f":b"\f",b"(":b"(",b")":b")",b"\\":b"\\"}

def unescape(b):
    out=bytearray(); i=0
    while i<len(b):
        c=b[i:i+1]
        if c==b"\\" and i+1<len(b):
            n=b[i+1:i+2]
            if n in unesc: out+=unesc[n]; i+=2; continue
            if n.isdigit():
                j=i+1; oct_=b""
                while j<len(b) and len(oct_)<3 and b[j:j+1].isdigit(): oct_+=b[j:j+1]; j+=1
                out.append(int(oct_,8)&0xFF); i=j; continue
            i+=2; continue
        out+=c; i+=1
    return bytes(out)

def pdftext(path):
    data=open(path,"rb").read()
    parts=[]
    for st in streams(data):
        if b"Tj" not in st and b"TJ" not in st: continue
        for m in re.finditer(rb"\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]+>|T\*|Td|TD|ET|TJ|Tj", st):
            tok=m.group(0)
            if tok in (b"T*",b"Td",b"TD",b"ET",b"TJ"):
                parts.append("\n")
            elif tok.startswith(b"("):
                parts.append(unescape(tok[1:-1]).decode("latin-1"))
            elif tok.startswith(b"<"):
                hx=re.sub(rb"\s",b"",tok[1:-1])
                if len(hx)%2: hx+=b"0"
                try: parts.append(bytes.fromhex(hx.decode()).decode("utf-16-be","replace"))
                except Exception: pass
    txt="".join(parts)
    txt=re.sub(r"[ \t]+"," ",txt)
    txt=re.sub(r"\n{2,}","\n",txt)
    return txt.strip()

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(pdftext(sys.argv[1]))
