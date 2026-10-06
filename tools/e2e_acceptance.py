"""D-23 验收：走**真实 HTTP** 端到端评测（Flask + 预处理 + 融合 + 决策），
样本全部来自**未参与训练/画像库**的留出集。

用最严格的口径：
  coverage           = 系统自主给出结论（accept / accept_memory）的比例
  selective_accuracy = 给出结论的那些里，四大类答对的比例
  autonomous_acc     = 全样本中「自主答对」的比例（= 用户要的"不用人工帮忙的准确率"）
"""
from __future__ import annotations

import io
import json
import sys
import uuid
import urllib.request
from pathlib import Path

sys.path.insert(0, "D:/wood")
from tools.eval_open_set import rows_realwaste_split, rows_taco  # noqa: E402

URL = "http://127.0.0.1:5080/classify"
ORDER = {"recyclable": 0, "hazardous": 1, "kitchen": 2, "residual": 3}


def post(path: str):
    data = Path(path).read_bytes()
    b = uuid.uuid4().hex
    head = ('--%s\r\nContent-Disposition: form-data; name="image"; filename="q.jpg"\r\n'
            'Content-Type: image/jpeg\r\n\r\n' % b).encode()
    body = head + data + ('\r\n--%s--\r\n' % b).encode()
    req = urllib.request.Request(URL, data=body,
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    return json.loads(urllib.request.urlopen(req, timeout=180).read().decode("utf-8"))


def run(name: str, rows: list[dict], limit: int):
    rows = rows[:limit]
    n = len(rows)
    accepted = correct = mem = 0
    per = {"accept": 0, "accept_memory": 0, "unknown": 0}
    confs, wrong = [], []
    for i, r in enumerate(rows, 1):
        res = post(r["path"])
        st = res["decision"]["state"]
        per[st] = per.get(st, 0) + 1
        confs.append(res["decision_basis"]["conf"])
        if st == "unknown":
            continue
        accepted += 1
        if st == "accept_memory":
            mem += 1
        top = res["prediction"].get("category")
        if top is None:
            top = (res.get("coarse4") or {}).get("code")
        ok = ORDER.get(str(top)) == int(r["coarse"])
        correct += int(ok)
        if not ok:
            wrong.append((Path(r["path"]).name, top, r["orig"]))
    cov = accepted / n
    sel = (correct / accepted) if accepted else 0.0
    print(f"\n=== {name}  n={n} ===")
    print(f"  states           {per}")
    print(f"  coverage         {cov:.4f}  ({accepted}/{n} 自主给出结论)")
    print(f"  selective_acc    {sel:.4f}  (答了的里面答对比例)")
    print(f"  autonomous_acc   {cov*sel:.4f}  (全样本自主答对比例)")
    print(f"  memory_hits      {mem}   mean_conf {sum(confs)/len(confs):.4f}")
    if wrong:
        print(f"  错例（前 8）: {wrong[:8]}")
    return {"n": n, "coverage": cov, "selective_accuracy": sel,
            "autonomous_accuracy": cov * sel, "states": per,
            "mean_confidence": sum(confs) / len(confs), "errors": len(wrong)}


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    out = {}
    taco_val = sorted(rows_taco("val"), key=lambda r: r["path"])[1::2]      # @1，留出
    rw_test = rows_realwaste_split("test")
    out["taco_val@1 (域外真实照片, 最难)"] = run("TACO val@1 域外真实照片", taco_val, lim)
    out["realwaste_test (留出真实照片)"] = run("RealWaste test 留出集", rw_test, lim)
    io.open("D:/wood/artifacts/clf4/tables/T26_e2e_http_acceptance.json", "w",
            encoding="utf-8").write(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n[i] 已写 artifacts/clf4/tables/T26_e2e_http_acceptance.json")