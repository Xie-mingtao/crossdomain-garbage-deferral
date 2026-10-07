# -*- coding: utf-8 -*-
"""定位 /classify 每次请求泄漏的线程（Flask test_client 单线程，线程增长只能来自库代码）。"""
import io, os, sys, threading, time
from collections import Counter

sys.path.insert(0, r"D:\wood")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
os.chdir(r"D:\wood")

from app.serve import create_app, load_app_config

def snap():
    return threading.active_count(), Counter(t.name for t in threading.enumerate())

cfg = load_app_config("configs/app.yaml")
t0 = time.time()
app, service = create_app(cfg)
print("create_app %.1fs" % (time.time() - t0), flush=True)
c = app.test_client()
raw = open(r".tmp\probe\basin_test.jpg", "rb").read()

n, names = snap()
print("BASELINE threads=%d" % n, flush=True)
print("  top:", names.most_common(8), flush=True)

for i in range(4):
    t1 = time.time()
    r = c.post("/classify", data={"image": (io.BytesIO(raw), "basin.jpg")},
               content_type="multipart/form-data")
    try:
        j = r.get_json()
        lab = (j or {}).get("coarse4", {}).get("label_zh")
    except Exception:
        lab = "?"
    n2, names2 = snap()
    print("req%d status=%s %.1fs threads=%d label=%s" % (i + 1, r.status_code, time.time() - t1, n2, lab), flush=True)
    print("  top:", names2.most_common(8), flush=True)

# 线程栈转储：看是谁创建的
for t in threading.enumerate():
    if t is threading.main_thread():
        continue
    fr = sys._current_frames().get(t.ident)
    if fr is None:
        continue
    import traceback
    stack = "".join(traceback.format_stack(fr)[-4:])
    if "Thread-(" in t.name or t.name.startswith("Thread-"):
        print("--- %s ---" % t.name, flush=True)
        print(stack, flush=True)