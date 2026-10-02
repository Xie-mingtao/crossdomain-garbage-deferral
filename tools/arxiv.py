import re, html
raw = open(r"D:\wood\oa\arxiv.xml", encoding="utf-8").read()
entries = re.findall(r"<entry>(.*?)</entry>", raw, re.S)
print("entries:", len(entries))
for e in entries:
    idu = re.search(r"<id>(.*?)</id>", e).group(1)
    ti = " ".join(re.search(r"<title>(.*?)</title>", e, re.S).group(1).split())
    au = re.findall(r"<name>(.*?)</name>", e)
    pub = re.search(r"<published>(.*?)</published>", e).group(1)[:10]
    print("%-42s %s" % (idu.replace("http://arxiv.org/abs/", "arXiv:"), pub))
    print("    %s" % ti[:110])
    print("    %s" % ", ".join(au[:4]))
