import sys, re, html, os
from html.parser import HTMLParser

SKIP = {"script","style","noscript","svg","head","iframe","template"}

class T(HTMLParser):
    def __init__(self, keep_links=False):
        super().__init__(convert_charrefs=True)
        self.out=[]; self.skip=0; self.links=[]; self.href=None; self.buf=""
        self.keep_links=keep_links
        self.block={"p","div","br","li","tr","h1","h2","h3","h4","h5","h6","section","article","table","ul","ol","td","th","option","header","footer","nav","main","figure","figcaption","dt","dd","label","button"}
    def handle_starttag(self, tag, attrs):
        a=dict(attrs)
        if tag in SKIP: self.skip+=1
        if tag=="a":
            self.href=a.get("href"); self.buf=""
        if tag in self.block: self.out.append("\n")
    def handle_endtag(self, tag):
        if tag in SKIP and self.skip: self.skip-=1
        if tag=="a" and self.href is not None:
            txt=" ".join(self.buf.split())
            if txt and self.href: self.links.append((txt,self.href))
            self.href=None; self.buf=""
        if tag in self.block: self.out.append("\n")
    def handle_data(self, d):
        if self.skip: return
        self.out.append(d)
        if self.href is not None: self.buf+=d

def to_text(h):
    p=T(); p.feed(h)
    t=html.unescape("".join(p.out))
    t=re.sub(r"[ \t\xa0]+"," ",t)
    t=re.sub(r"\n\s*\n+","\n",t)
    return "\n".join(l.strip() for l in t.split("\n") if l.strip()).strip()

if __name__=="__main__":
    src=sys.argv[1]
    raw=open(src,encoding="utf-8",errors="replace").read()
    print(to_text(raw))
