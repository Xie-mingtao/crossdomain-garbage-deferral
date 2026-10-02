import re,sys,os,glob,html
def links(src):
    raw=open(src,encoding="utf-8",errors="replace").read()
    out=[]
    for m in re.finditer(r"<a\b[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", raw, re.S|re.I):
        href=m.group(1); txt=re.sub(r"<[^>]+>"," ",m.group(2))
        txt=" ".join(html.unescape(txt).split())
        out.append((txt,href))
    return out
tgt=sys.argv[1]
for t,h in links(tgt):
    if t: print("%-70s %s" % (t[:70], h))
