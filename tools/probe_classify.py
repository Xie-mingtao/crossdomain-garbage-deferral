# -*- coding: utf-8 -*-
"""POST images to a running /classify service and print a compact verdict.

Usage examples
--------------
  # explicit files
  python -m tools.probe_classify --images artifacts/review/images/xxx.jpg

  # auto-pick real photos from the split table (ground truth known)
  python -m tools.probe_classify --pick household30:test --variant real_world --per-category 1
  python -m tools.probe_classify --pick trashbox:test --per-category 2

Exit code 0 if every image with a known ground truth was classified correctly,
1 if any was wrong, 2 on transport/shape error.
"""
import argparse
import csv
import json
import mimetypes
import os
import random
import sys
import time
import urllib.error
import urllib.request

CAT_ZH = {0: "可回收物", 1: "有害垃圾", 2: "厨余垃圾", 3: "其他垃圾"}
DEFAULT_SAMPLES = "data4/splits/samples4v3.csv"


def post_image(base, path, timeout=300.0):
    boundary = "----woodprobe%d" % random.randrange(1 << 30)
    name = os.path.basename(path)
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    with open(path, "rb") as fh:
        blob = fh.read()
    head = ("--%s\r\nContent-Disposition: form-data; name=\"image\"; "
            "filename=\"%s\"\r\nContent-Type: %s\r\n\r\n"
            % (boundary, name, ctype)).encode("utf-8")
    tail = ("\r\n--%s--\r\n" % boundary).encode("utf-8")
    body = head + blob + tail
    req = urllib.request.Request(
        base.rstrip("/") + "/classify", data=body, method="POST",
        headers={"Content-Type": "multipart/form-data; boundary=%s" % boundary,
                 "Content-Length": str(len(body))})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload, time.perf_counter() - t0


def pick_rows(samples, split_spec, variant, per_category, seed=0):
    want_ds, want_split = split_spec.split(":")[:2]
    rows = []
    with open(samples, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("dataset") != want_ds or r.get("split") != want_split:
                continue
            rp = (r.get("rel_path") or "").replace("\\", "/")
            if variant == "real_world" and "real_world" not in rp:
                continue
            if variant == "default" and "/default/" not in rp:
                continue
            if not os.path.isfile(rp):
                continue
            rows.append(r)
    rng = random.Random(seed)
    out = []
    for cat in sorted({int(float(r["category_id"])) for r in rows}):
        pool = [r for r in rows if int(float(r["category_id"])) == cat]
        rng.shuffle(pool)
        out.extend(pool[:per_category])
    return out


def _fmt(payload, secs, truth=None):
    pred = payload.get("prediction") or {}
    cat = pred.get("category_id")
    conf = float(pred.get("confidence") or 0.0)
    zh = pred.get("category_zh") or CAT_ZH.get(cat, "?")
    dec = payload.get("decision") or {}
    dec_s = "%s:%s" % (dec.get("code", "?"), dec.get("label") or "?")
    ev = payload.get("evidence") or {}
    ch = ev.get("channels") or []
    ck = ev.get("clipknn") or {}
    cl = ev.get("clip") or {}
    fine = payload.get("fine") or {}
    hint = payload.get("object_hint") or {}
    head = "" if truth is None else ("OK   " if cat is not None and int(cat) == truth else "WRONG")
    line = ("%-5s cat=%-6s conf=%.3f  %-22s t=%4.1fs  ch=%s"
            % (head, zh, conf, dec_s, secs, ",".join(ch)))
    if fine:
        line += "  fine=%s(%.2f)" % (fine.get("label_zh") or fine.get("code"),
                                     float(fine.get("conf") or 0.0))
    if hint:
        line += "  hint=%s(%.2f)" % (hint.get("zh") or hint.get("label"),
                                     float(hint.get("cos") or 0.0))
    if ck:
        line += "  clipknn=%s@%.2f(n=%s)" % (CAT_ZH.get(ck.get("label"), ck.get("label")),
                                             float(ck.get("conf") or 0.0), ck.get("bank_size"))
    if cl:
        line += "  clip=%s" % CAT_ZH.get(cl.get("label"), cl.get("label"))
    if ev.get("agreement") is False:
        line += "  [channels disagree]"
    return line


def main(argv=None):
    ap = argparse.ArgumentParser(description="Probe a running /classify service")
    ap.add_argument("--url", default="http://127.0.0.1:5080")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--pick", default="")
    ap.add_argument("--variant", default="", choices=["", "real_world", "default"])
    ap.add_argument("--per-category", type=int, default=1)
    ap.add_argument("--samples", default=DEFAULT_SAMPLES)
    ap.add_argument("--timeout", type=float, default=300.0)
    args = ap.parse_args(argv)

    jobs = []
    if args.images:
        for p in args.images:
            jobs.append((p, None))
    if args.pick:
        for r in pick_rows(args.samples, args.pick, args.variant, args.per_category):
            jobs.append((r["rel_path"], int(float(r["category_id"]))))
    if not jobs:
        print("nothing to probe")
        return 2

    bad = 0
    err = 0
    for path, truth in jobs:
        try:
            payload, secs = post_image(args.url, path, timeout=args.timeout)
        except urllib.error.HTTPError as exc:
            print("ERROR %s -> HTTP %s %s" % (path, exc.code, exc.read()[:200]))
            err += 1
            continue
        except Exception as exc:  # noqa: BLE001 - probe tool wants the cause
            print("ERROR %s -> %s" % (path, exc))
            err += 1
            continue
        print("%-58s %s" % (os.path.basename(path), _fmt(payload, secs, truth)))
        if truth is not None:
            got = (payload.get("prediction") or {}).get("category_id")
            if got is None or int(got) != truth:
                bad += 1
    print("\n%d probed, %d wrong, %d transport errors" % (len(jobs), bad, err))
    if err:
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())