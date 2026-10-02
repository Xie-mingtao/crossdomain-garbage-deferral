# -*- coding: utf-8 -*-
import io, sys
sys.stdout.reconfigure(encoding="utf-8")
p = r"D:\wood\tools\make_kaiti_v2.py"
t = io.open(p, encoding="utf-8").read()

pairs = [
 ("Can you trust your model uncertainty? Evaluating predictive uncertainty under dataset shift",
  "Can you trust your model\u2019s uncertainty? Evaluating predictive uncertainty under dataset shift"),
 ("Conformal selective prediction with cost aware deferral for safe clinical triage under distribution shift",
  "Conformal selective prediction with cost-aware deferral for safe clinical triage under distribution shift"),
]
for a, b in pairs:
    assert a in t, a[:40]
    t = t.replace(a, b, 1)

old = '''doc.save(str(OUT))
print("saved:", OUT, OUT.stat().st_size)'''
new = '''# drop image relationships that are no longer referenced (the template's own figure)
used = set()
for el in body.iter(qn("a:blip")):
    rid = el.get(qn("r:embed"))
    if rid:
        used.add(rid)
for rid, rel in list(doc.part.rels.items()):
    if rel.reltype.endswith("/image") and rid not in used:
        doc.part.drop_rel(rid)

doc.save(str(OUT))
print("saved:", OUT, OUT.stat().st_size)'''
assert old in t
t = t.replace(old, new, 1)
io.open(p, "w", encoding="utf-8").write(t)
print("patched refs + image cleanup")