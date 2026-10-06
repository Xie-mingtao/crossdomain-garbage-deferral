"""tools.predict_file - 对任意本地照片跑一次线上服务，打印人类可读结论。

用途：把「用户实拍的一张照片」变成可复算的证据，不必打开浏览器；也是修完模型后
最快的回归验证手段（同一张图，改前/改后各跑一次即可对比）。

用法：
    python -m tools.predict_file --image "D:\\path\\to\\photo.jpg"
    python -m tools.predict_file --image photo.jpg --endpoint predict --json

退出码：0 成功；2 参数/网络/服务错误。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def build_multipart(field: str, filename: str, data: bytes, content_type: str):
    """手工拼 multipart/form-data（PS 5.1 的 Invoke-RestMethod 没有 -Form）。"""
    boundary = uuid.uuid4().hex
    body = b"\r\n".join([
        f"--{boundary}".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"'.encode(),
        f"Content-Type: {content_type}".encode(),
        b"",
        data,
        f"--{boundary}--".encode(),
        b"",
    ])
    return body, f"multipart/form-data; boundary={boundary}"


def summarise(payload: dict) -> list:
    """把 /classify 的返回体压成几行可读结论。

    兼容两种字段命名：新契约 `coarse4` / `decision.code`，以及历史的
    `prediction` / `decision.state`；字段缺失一律不报错（只少打一行）。
    """
    lines = []
    coarse = payload.get("coarse4") or payload.get("prediction") or {}
    dec = payload.get("decision") or {}
    cat = coarse.get("label_zh") or coarse.get("category_zh")
    if cat is None:
        cat = f"id={coarse.get('category_id')}"
    lines.append(f"四分类  : {cat} (code={coarse.get('code')}, conf={coarse.get('conf')})")
    state = dec.get("state") or dec.get("code")
    basis = payload.get("decision_basis") or {}
    lines.append(f"决策    : {state}  needs_review={dec.get('needs_review')}  "
                 f"source={basis.get('source')} fused_conf={basis.get('conf')}")
    reason = payload.get("decision_reason_zh") or dec.get("reason")
    if reason:
        lines.append(f"理由    : {reason}")

    fine = payload.get("fine") or payload.get("fine4") or []
    if isinstance(fine, list) and fine:
        top = ", ".join(f"{d.get('label_zh') or d.get('zh') or d.get('name')}={d.get('prob')}"
                        for d in fine[:3] if isinstance(d, dict))
        lines.append(f"细类top3: {top or '(空)'}")

    mem = payload.get("memory") or {}
    if mem:
        lines.append(f"原型记忆: hit={mem.get('hit')} cos1={mem.get('cos1')} "
                     f"label={mem.get('label_zh') or mem.get('label')} "
                     f"novelty_pass={mem.get('novelty_pass')}")

    g = payload.get("guidance") or payload.get("guide")
    if isinstance(g, dict):
        lines.append(f"投放引导: {g.get('bin_zh') or g.get('bin') or g.get('name_zh')}")
    elif isinstance(g, list) and g and isinstance(g[0], dict):
        lines.append(f"投放引导: {g[0].get('bin_zh') or g[0].get('text')}")

    dets = payload.get("detections") or []
    if dets:
        lines.append(f"检测框  : {len(dets)} 个（backend={payload.get('detection_backend')}）")

    t = payload.get("timing") or {}
    lines.append(f"耗时    : {t.get('total_ms')} ms   n_items={payload.get('n_items')}   "
                 f"run={payload.get('model_run_id') or payload.get('run_id')}")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="对单张本地照片调用 /classify 或 /predict")
    ap.add_argument("--image", required=True, help="本地图片路径")
    ap.add_argument("--url", default="http://127.0.0.1:5080", help="服务基地址")
    ap.add_argument("--endpoint", default="classify", choices=["classify", "predict"])
    ap.add_argument("--json", action="store_true", help="只打印原始 JSON")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args(argv)

    p = Path(args.image)
    if not p.is_file():
        print(f"ERROR: 图片不存在：{p}", file=sys.stderr)
        return 2
    ctype = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    body, ctype = build_multipart("image", p.name, p.read_bytes(), ctype)
    url = f"{args.url.rstrip('/')}/{args.endpoint}"
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as f:
            raw = f.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:800]}", file=sys.stderr)
        return 2
    except Exception as exc:                                        # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    payload = json.loads(raw)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"图片: {p.name}  ({p.stat().st_size/1024:.0f} KB, sha1={payload.get('sha1')})")
    print(f"接口: {url}")
    for line in summarise(payload):
        print("  " + line)
    print("---- 原始 JSON ----")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())