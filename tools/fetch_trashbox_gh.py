"""tools.fetch_trashbox_gh - 从 GitHub raw 定向抓取 TrashBox 的「缺口类」子集。

背景（2026-10-06 实测）
----------------------
Kaggle 的 dataset 下载接口对本机有时段性拒绝（WinError 10054，~170 MB 后进入冷却），
而 raw.githubusercontent.com 稳定可达（单连接 ~120 KB/s）。因此对**最缺监督信号**的
子类做定向抓取：TrashBox 全量 17,785 张里，真正补 GB/T 缺口的是医疗/喷雾罐/烟蒂/
金属容器等少数子类，先取这些即可让 hazardous/residual 的类目覆盖从 0 变成有。

落盘位置与 Kaggle 全量完全一致
------------------------------
    data4/raw/trashbox/TrashBox_train_dataset_subfolders/<class>/<subclass>/<file>.jpg
因此后续若 Kaggle 全量到位，用 `python -m tools.extract_datasets --which trashbox --force`
覆盖即可，互不冲突。

特性：断点续传（已存在且非空则跳过）、按 --per-folder 限量、失败重试、进度日志。
退出码：0 完成；2 全部失败。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "data4" / "raw" / "trashbox" / "TrashBox_train_dataset_subfolders"
API = "https://api.github.com/repos/nikhilvenkatkumsetty/TrashBox/contents/"
RAW = "https://raw.githubusercontent.com/nikhilvenkatkumsetty/TrashBox/main/"
UA = {"User-Agent": "Mozilla/5.0 (compatible; wood-fetch/1.0)"}

# (class, subclass, cap, 为什么优先) —— 只取 GB/T 映射中「原本零覆盖」或「最接近用户实拍物」的类
TARGETS: list[tuple[str, str, int, str]] = [
    ("metal", "metal containers", 300, "不锈钢盆/锅/容器——用户实拍物的最近邻"),
    ("metal", "other metal objects", 300, "金属杂件（覆盖金属纹理多样性）"),
    ("medical", "medicines", 300, "过期药品（GB/T 有害垃圾明示例项）"),
    ("metal", "spray cans", 300, "喷雾罐（对应油漆桶/杀虫剂）"),
    ("plastic", "cigarette butt", 300, "烟蒂（GB/T 其他垃圾明示例项）"),
    ("medical", "syringe", 250, "家用注射器（有害/医疗废物）"),
    ("metal", "construction scrap", 250, "建筑废金属"),
    ("medical", "masks", 200, "一次性口罩（其他垃圾）"),
    ("paper", "paper cups", 200, "淋膜纸杯（其他垃圾）"),
    ("plastic", "plastic cups", 200, "一次性塑料杯（其他垃圾）"),
    ("metal", "beverage cans", 150, "饮料罐（金属大类补充）"),
    ("medical", "gloves", 150, "一次性手套（其他垃圾）"),
    ("paper", "tetra pak", 150, "利乐包（可回收，口径有争议）"),
    ("e-waste", "electrical cables", 120, "电线（新材质/新形态）"),
    ("e-waste", "electronic chips", 100, "电路板/芯片"),
    ("e-waste", "small appliances", 100, "小家电"),
    ("e-waste", "smartphones", 100, "手机"),
    ("e-waste", "laptops", 80, "笔记本"),
]
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def get(url: str, tries: int = 6, timeout: int = 60) -> bytes:
    last = None
    for i in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as f:
                return f.read()
        except Exception as exc:                                  # noqa: BLE001
            last = exc
            time.sleep(min(12.0, 0.6 * i))
    raise RuntimeError(f"GET 失败 {url}: {last}")


def list_folder(cls: str, sub: str) -> list[str]:
    url = API + urllib.parse.quote(f"TrashBox_train_dataset_subfolders/{cls}/{sub}") + "?ref=main"
    data = json.loads(get(url))
    return [it["name"] for it in data if it["type"] == "file"
            and it["name"].lower().endswith(EXTS)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-folder", type=int, default=0, help="覆盖每个子类的抓取上限(0=用默认表)")
    ap.add_argument("--only", default="", help="只抓这些 class/sub（逗号分隔）")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    ok_total = fail_total = skip_total = 0
    t0 = time.time()
    for cls, sub, cap, why in TARGETS:
        key = f"{cls}/{sub}"
        if only and key not in only:
            continue
        n_cap = args.per_folder or cap
        try:
            names = list_folder(cls, sub)
        except Exception as exc:                                  # noqa: BLE001
            log(f"[X] 列目录失败 {key}: {exc}")
            continue
        dst = DEST / cls / sub
        dst.mkdir(parents=True, exist_ok=True)
        names = names[:n_cap]
        got = fail = skip = 0
        log(f"[{key}] 目标 {len(names)} 张（{why}）")
        for i, name in enumerate(names, 1):
            out = dst / name
            if out.is_file() and out.stat().st_size > 0:
                skip += 1
                continue
            url = RAW + urllib.parse.quote(f"TrashBox_train_dataset_subfolders/{cls}/{sub}/{name}")
            try:
                b = get(url)
                out.write_bytes(b)
                got += 1
            except Exception as exc:                              # noqa: BLE001
                fail += 1
                if fail <= 3:
                    log(f"   [x] {name}: {type(exc).__name__}")
            if i % 50 == 0:
                el = time.time() - t0
                log(f"   {i}/{len(names)} new={got} skip={skip} fail={fail} ({el:.0f}s)")
        log(f"[{key}] 完成 new={got} skip={skip} fail={fail}")
        ok_total += got
        fail_total += fail
        skip_total += skip
    log(f"总计 新增 {ok_total} / 跳过 {skip_total} / 失败 {fail_total}，用时 {time.time()-t0:.0f}s")
    return 0 if ok_total or skip_total else 2


if __name__ == "__main__":
    raise SystemExit(main())