"""tools.fetch_kaggle - 可断点续传的 Kaggle 数据集下载器（clf4 扩样数据）。

背景（2026-10-06 实测）
----------------------
GitHub raw 下载被限速到 ~22 KB/s（8 并发聚合），jsDelivr / githack 不可达；
Kaggle CDN 单连接可达 ~150-300 KB/s，且并发会被惩罚（实测 4 并发 -> 0 B/s）。
因此本工具**单连接**分块 Range 下载，断点续传 + 指数退避重试。

用法
----
    python -m tools.fetch_kaggle --ref alistairking/recyclable-and-household-waste-classification \
        --out data4/raw/_zips/householdwaste.zip
退出码：0 完成；2 参数/网络彻底失败。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
API = "https://www.kaggle.com/api/v1/datasets/download/"
UA = {"User-Agent": "Mozilla/5.0 (compatible; wood-fetch/1.0)"}
CHUNK = 1 << 20


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def total_size(url: str, attempts: int = 30) -> int | None:
    """探测远端总字节数；网络抖动时退避重试，彻底失败返回 None（不致命）。"""
    for i in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=60) as f:
                cr = f.headers.get("Content-Range") or ""
                f.read(1)
            if "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            return None
        except Exception as exc:                                  # noqa: BLE001
            log(f"size probe {i}/{attempts} failed: {type(exc).__name__}: {exc}")
            time.sleep(min(20, 1.5 * i))
    return None


CONN_MAX_SECONDS = 25.0     # 单连接存活上限：远端会随时间限速，短连接拿"新鲜突发"
CONN_MAX_BYTES = 6 << 20    # 单连接最多取 6 MB 后主动重连
READ_CHUNK = 1 << 18


def download(url: str, out: Path, expected: int | None, max_retry: int = 100000) -> int:
    """分块 Range 下载；**每个连接都是短命连接**。

    实测（2026-10-06）：Kaggle 新连接约 100-180 KB/s，同一条长连接会逐步掉到 ~30 KB/s。
    因此这里给每个连接设 (时间, 字节) 双上限，到点就断、立刻用 Range 续上，
    以"何时都是新连接"换吞吐。断点由文件大小天然承担，任何时刻中断都可续。
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    tries = 0
    last_log = 0
    t_start = time.time()
    while True:
        have = out.stat().st_size if out.is_file() else 0
        if expected is not None and have >= expected:
            return have
        hdrs = dict(UA)
        mode = "wb"
        if have > 0:
            hdrs["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=hdrs)
            got_conn = 0
            t_conn = time.time()
            with urllib.request.urlopen(req, timeout=20) as f:
                if have > 0 and f.status != 206:
                    log(f"server ignored Range (status {f.status}); restart from 0")
                    have, mode = 0, "wb"
                else:
                    mode = "ab"
                with open(out, mode) as fh:
                    while True:
                        b = f.read(READ_CHUNK)
                        if not b:
                            break
                        fh.write(b)
                        got_conn += len(b)
                        now = out.stat().st_size
                        if now - last_log >= 8 * (1 << 20):
                            el = time.time() - t_start
                            log(f"{out.name}: {now/1e6:8.1f} / {expected/1e6:.1f} MB  "
                                f"avg {now/1024/max(el,1e-9):.0f} KB/s")
                            last_log = now
                        if got_conn >= CONN_MAX_BYTES or (time.time() - t_conn) > CONN_MAX_SECONDS:
                            break
            tries = 0
        except Exception as exc:                                  # noqa: BLE001
            tries += 1
            if tries <= 5 or tries % 50 == 0:
                log(f"retry {tries} {type(exc).__name__}: {str(exc)[:70]}")
            if tries > max_retry:
                raise
            time.sleep(min(15.0, 0.5 * tries))
            continue
        now = out.stat().st_size
        if expected is not None and now >= expected:
            return now


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="可续传 Kaggle 数据集下载")
    ap.add_argument("--ref", required=True, help="owner/slug")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    url = API + args.ref
    out = Path(args.out)
    log(f"ref={args.ref} -> {out}")
    exp = total_size(url)
    log(f"remote total: {exp if exp is None else f'{exp:,} B ({exp/1e6:.1f} MB)'}")
    n = download(url, out, exp)
    ok = exp is None or n >= exp
    log(f"done: {n:,} B  complete={ok}")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())