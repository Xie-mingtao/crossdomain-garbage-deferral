"""tools.fetch_datasets - D3：按类别多通道检索 -> 下载 -> 共识自动标注 -> 写入候选池。

流程（每类）
------------
1. 读 configs/autolearn.yaml 的关键词，按启用通道检索（local / huggingface 元数据 /
   huggingface_download / modelscope / zenodo / github / openverse / wikimedia）；
2. 只下载各通道文件清单里公开、且许可可再分发的图片 URL（cc0/by/by-sa 或
   MIT/Apache 等宽松许可；缺失、nc/nd、GPL、unknown 一律跳过；绝不访问清单外域名）；
3. 每张图调用 app.autolearn.labeling.auto_label（双接受路径）：
   Path A = T1+T2 共识且与 query->taxonomy 映射一致（旧路径）；
   Path B = query 不是 4 大类/12 细类的新类，T1/T2 彼此一致过 0.80 且嵌入簇纯度合理
            （首个样本 bootstrap；之后与已接受参考嵌入最大余弦 >= purity_min）；
4. 落库：candidates（accepted/rejected，triggers='new_class'）、assets（逐图元数据）、
   fetch_log（每通道一行，失败也写）、new_classes（n=累计接受数 + 共识大类映射 coarse）、
   class_embeddings（Path B 纯度参考嵌入）；
5. 去重：sha1 + 64-bit 平均哈希；训练池已有的 file_sha1 直接跳过；
6. 配额：每类每轮 <= max_per_class（默认 60），全库每日 <= daily_download_cap（300）。

网络失败/超时/许可缺失不会让工具崩溃：只写 fetch_log.error 并继续下一通道。

CLI
---
    python tools/fetch_datasets.py --classes 灯管,陶瓷,大骨头,尿不湿 --max-per-class 20 --channels all
    python tools/fetch_datasets.py --classes 灯管 --max-per-class 5 --channels local,huggingface
退出码：0 正常（含全部通道失败）；2 参数非法 / 数据库无法打开。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from app.autolearn import labeling, retrieval                     # noqa: E402
from app.autolearn.config import class_keywords, load_config      # noqa: E402
from app.autolearn.store import AutoLearnStore, utc_now           # noqa: E402

DEFAULT_CLASSES = ("灯管", "陶瓷", "大骨头", "尿不湿")


def _parse_channels(cfg: dict, channels) -> list:
    """'all' / None -> 配置里启用的通道；显式列表逐项校验。"""
    if channels in (None, "", "all"):
        flags = cfg.get("channels") or {}
        out = [c for c in retrieval.CHANNELS if bool(flags.get(c, True))]
        return out or ["local"]
    chunks = (channels if isinstance(channels, (list, tuple))
              else str(channels).replace(";", ",").split(","))
    out = []
    for chunk in chunks:
        name = str(chunk).strip()
        if not name:
            continue
        if name not in retrieval.CHANNELS:
            raise ValueError("未知通道 %r（合法值：%s / all）"
                             % (name, ",".join(retrieval.CHANNELS)))
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError("--channels 为空")
    return out


def _append_jsonl(path: Path, rows) -> bool:
    """HuggingFace 数据集 id 的旁路审计（metadata-only 通道不产生候选行）。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return True
    except Exception:                                           # noqa: BLE001
        return False


def purity_fn(store: AutoLearnStore, *, limit: int = 200):
    """Path B 嵌入簇纯度：与同一新类历史已接受嵌入的最大余弦相似度。

    返回 fn(query_class, embedding) -> {"purity": float|None, "n_refs": int}；
    n_refs=0 表示还没有参考（labeling 侧按 bootstrap 处理）。
    """
    def _purity(query_class, embedding):
        refs = store.list_class_embeddings(query_class, limit=limit)
        if not refs:
            return {"purity": None, "n_refs": 0}
        sims = [labeling.cosine_similarity(embedding, ref) for ref in refs]
        return {"purity": max(sims), "n_refs": len(sims)}
    return _purity


def _safe_label(image_path, cls: str, cfg: dict, purity=None) -> dict:
    """调用共识标注（Path A/B）；任何异常折算成 rejected（绝不把异常当 accepted）。"""
    image_cfg = cfg.get("image") or {}
    thresholds = cfg.get("thresholds") or {}
    try:
        return labeling.auto_label(
            image_path, query_class=cls,
            t1_onnx=image_cfg.get("t1_onnx", labeling.DEFAULT_T1_ONNX),
            t2_onnx=image_cfg.get("t2_onnx", labeling.DEFAULT_T2_ONNX),
            min_conf=float(thresholds.get("conf", labeling.CONF_THRESHOLD)),
        min_conf_b=float(thresholds.get("conf_b", labeling.CONF_THRESHOLD_B)),
            fine_min_conf=float(thresholds.get("fine_conf", labeling.FINE_MIN_CONF)),
            size=int(image_cfg.get("size", labeling.DEFAULT_IMAGE_SIZE)),
            purity_fn=purity,
            purity_min=float(thresholds.get("purity_min", labeling.PURITY_MIN)))
    except Exception as exc:                                    # noqa: BLE001
        return {"accepted": False, "label": None, "consensus": None,
                "source": "rejected:labeling_crashed", "accept_path": None,
                "query_taxonomy": None,
                "error": type(exc).__name__ + ": " + str(exc)[:200]}


def run(classes, *, channels=None, max_per_class=None, cfg=None, db_path=None,
        raw_dir=None, splits_csv=None, download: bool = True,
        sleep=None) -> dict:
    """执行一轮 D3 检索+标注+落库，返回汇总（不抛网络异常）。"""
    cfg = cfg or load_config()
    thresholds = cfg.get("thresholds") or {}
    network = cfg.get("network") or {}
    max_per_class = int(max_per_class if max_per_class is not None
                        else thresholds.get("max_per_class", retrieval.MAX_PER_CLASS))
    max_per_class = max(0, max_per_class)
    db = Path(db_path or (cfg.get("store") or {}).get("db_path")
              or "artifacts/autolearn/autolearn.db")
    raw = Path(raw_dir or (cfg.get("store") or {}).get("raw_dir")
               or "artifacts/autolearn/raw")
    splits = splits_csv if splits_csv is not None else cfg.get("splits_csv")
    chans = _parse_channels(cfg, channels)
    store = AutoLearnStore(db, raw_dir=raw)
    purity = purity_fn(store)
    known = retrieval.load_known_sha1(splits or retrieval.DEFAULT_SPLITS_CSV)
    deduper = retrieval.Deduper(known_sha1=known)
    try:
        deduper.load_dir(raw)
    except Exception:                                           # noqa: BLE001
        pass
    daily_cap = int(thresholds.get("daily_download_cap", 300) or 0)
    used_before = store.downloads_today()
    remaining = max(0, daily_cap - used_before) if daily_cap > 0 else 0
    hf_log = Path(raw).parent / "hf_datasets.jsonl"
    summary = {
        "db_path": str(store.db_path.resolve()),
        "raw_dir": str(raw.resolve()),
        "channels": chans,
        "max_per_class": max_per_class,
        "download": bool(download),
        "daily_download": {"cap": daily_cap, "used_before": used_before,
                           "used_now": 0, "remaining": remaining},
        "hf_datasets_log": str(hf_log),
        "classes": {},
        "totals": {},
    }
    for cls in classes or ():
        cls = str(cls or "").strip()
        if not cls:
            continue
        keywords = class_keywords(cfg, cls)
        cs = {"keywords": keywords, "images": 0, "inserted": 0, "accepted": 0,
              "accepted_a": 0, "accepted_b": 0, "rejected": 0, "duplicates": 0,
              "downloaded": 0, "local": 0, "datasets": 0, "channels": {},
              "errors": []}
        coarse_votes: dict = {}          # Path A/B 接受图的共识大类投票（写入 new_classes）
        try:
            res = retrieval.collect_class(
                cls, chans, keywords, raw_dir=raw, max_per_class=max_per_class,
                known_sha1=known, deduper=deduper,
                daily_budget=remaining if daily_cap > 0 else 0,
                rate_interval=float(network.get("rate_limit_s", retrieval.RATE_LIMIT_S)),
                timeout=float(network.get("timeout_s", retrieval.HTTP_TIMEOUT_S)),
                max_bytes=int(network.get("max_bytes", retrieval.MAX_BYTES)),
                sleep=sleep, download=download)
        except Exception as exc:                                # noqa: BLE001
            err = "collect_crashed: " + type(exc).__name__ + ": " + str(exc)[:200]
            cs["errors"].append(err)
            for channel in chans:
                try:
                    store.log_fetch(channel, " ".join(keywords), n_new=0,
                                    n_rejected=0, error=err)
                except Exception:                               # noqa: BLE001
                    pass
            summary["classes"][cls] = cs
            continue
        accepted_total = 0
        for ch in res.get("channels", []):
            channel = str(ch.get("channel") or "")
            new_rows = accepted = rejected = 0
            accepted_a = accepted_b = 0
            for image in ch.get("images", []):
                out = _safe_label(image.get("image_path"), cls, cfg, purity=purity)
                status = "accepted" if out.get("accepted") else "rejected"
                path = str(out.get("accept_path") or "")
                source = str(out.get("source") or "")
                if path not in ("A", "B"):
                    path = "B" if "path_b" in source else (
                        "A" if source.startswith("consensus") else "")
                try:
                    info = store.add_candidate(
                        image.get("sha1"), image.get("image_path") or "",
                        triggers=["new_class"],
                        auto_label=out.get("label"),
                        label_source=out.get("source"),
                        source=channel, consensus=out.get("consensus"),
                        status=status)
                except Exception as exc:                        # noqa: BLE001
                    cs["errors"].append(channel + " store: " + type(exc).__name__
                                        + ": " + str(exc)[:200])
                    continue
                if info.get("action") == "inserted":
                    new_rows += 1
                    if status == "accepted":
                        accepted += 1
                        if path == "A":
                            accepted_a += 1
                        elif path == "B":
                            accepted_b += 1
                        label = out.get("label")
                        if label:
                            coarse_votes[label] = coarse_votes.get(label, 0) + 1
                        # 非 taxonomy 新类的接受图 -> 嵌入参考（Path B 纯度用）
                        if out.get("query_taxonomy") is False and out.get("embedding"):
                            try:
                                store.add_class_embedding(image.get("sha1"), cls,
                                                          out["embedding"])
                            except Exception as exc:            # noqa: BLE001
                                cs["errors"].append(channel + " embedding: "
                                                    + type(exc).__name__ + ": "
                                                    + str(exc)[:200])
                    else:
                        rejected += 1
                else:
                    cs["duplicates"] += 1
                if image.get("kind") == "download":
                    try:
                        store.record_asset(
                            image.get("sha1"), image.get("image_path") or "",
                            channel, source_url=image.get("source_url"),
                            license=image.get("license"),
                            author=image.get("author"), query=image.get("query"))
                    except Exception as exc:                    # noqa: BLE001
                        cs["errors"].append(channel + " asset: "
                                            + type(exc).__name__ + ": "
                                            + str(exc)[:200])
            error = ch.get("error")
            if not error and res.get("capped") and channel in retrieval.DOWNLOAD_CHANNELS:
                error = "cap_reached"
            try:
                store.log_fetch(channel, " ".join(keywords), n_new=new_rows,
                                n_rejected=rejected, error=error)
            except Exception as exc:                            # noqa: BLE001
                cs["errors"].append(channel + " fetch_log: " + type(exc).__name__
                                    + ": " + str(exc)[:200])
            cs["channels"][channel] = {
                "n_items": int(ch.get("n_items", 0)),
                "n_downloaded": int(ch.get("n_downloaded", 0)),
                "n_dup_sha1": int(ch.get("n_dup_sha1", 0)),
                "n_dup_near": int(ch.get("n_dup_near", 0)),
                "n_license_skipped": int(ch.get("n_license_skipped", 0)),
                "n_skipped_known": int(ch.get("n_skipped_known", 0)),
                "n_errors": int(ch.get("n_errors", 0)),
                "n_datasets": int(ch.get("n_datasets", 0)),
                "n_datasets_no_files": int(ch.get("n_datasets_no_files", 0)),
                "inserted": new_rows, "accepted": accepted,
                "accepted_a": accepted_a, "accepted_b": accepted_b,
                "rejected": rejected, "error": error,
            }
            cs["images"] += len(ch.get("images", []))
            cs["inserted"] += new_rows
            cs["accepted"] += accepted
            cs["accepted_a"] += accepted_a
            cs["accepted_b"] += accepted_b
            cs["rejected"] += rejected
            cs["downloaded"] += int(ch.get("n_downloaded", 0))
            cs["local"] += sum(1 for img in ch.get("images", [])
                               if img.get("kind") == "local")
            if error:
                cs["errors"].append(channel + ": " + str(error))
            accepted_total += accepted
        if res.get("datasets"):
            rows = [{"class": cls, "channel": d.get("channel"),
                     "dataset_id": d.get("dataset_id"), "url": d.get("url"),
                     "license": d.get("license"),
                     "license_norm": d.get("license_norm"),
                     "query": d.get("query"), "created_at": utc_now()}
                    for d in res["datasets"]]
            if _append_jsonl(hf_log, rows):
                cs["datasets"] = len(rows)
        coarse_map = None
        if coarse_votes:
            coarse_map = max(coarse_votes.items(), key=lambda kv: (kv[1], kv[0]))[0]
        try:
            store.upsert_new_class(cls, keywords=keywords, n_delta=accepted_total,
                                   coarse=coarse_map)
        except Exception as exc:                                # noqa: BLE001
            cs["errors"].append("new_classes: " + type(exc).__name__ + ": "
                                + str(exc)[:200])
        if daily_cap > 0:
            remaining = max(0, remaining - int(res.get("n_downloaded", 0)))
        summary["daily_download"]["used_now"] += int(res.get("n_downloaded", 0))
        summary["classes"][cls] = cs
    stats = store.stats()
    summary["daily_download"]["remaining"] = remaining
    summary["totals"] = {
        "classes": len(summary["classes"]),
        "images": sum(c["images"] for c in summary["classes"].values()),
        "inserted": sum(c["inserted"] for c in summary["classes"].values()),
        "accepted": sum(c["accepted"] for c in summary["classes"].values()),
        "accepted_a": sum(c["accepted_a"] for c in summary["classes"].values()),
        "accepted_b": sum(c["accepted_b"] for c in summary["classes"].values()),
        "rejected": sum(c["rejected"] for c in summary["classes"].values()),
        "duplicates": sum(c["duplicates"] for c in summary["classes"].values()),
        "downloaded": sum(c["downloaded"] for c in summary["classes"].values()),
        "datasets": sum(c["datasets"] for c in summary["classes"].values()),
    }
    summary["accept_paths"] = dict(stats.get("by_accept_path") or {})
    summary["db_rows"] = {"candidates": stats["total"],
                          "accepted": stats["by_status"].get("accepted", 0),
                          "accepted_a": (stats.get("by_accept_path") or {}).get("A", 0),
                          "accepted_b": (stats.get("by_accept_path") or {}).get("B", 0),
                          "rejected": stats["by_status"].get("rejected", 0),
                          "pending": stats["by_status"].get("pending", 0),
                          "fetch_log": stats["fetch_log"]["count"],
                          "new_classes": stats["new_classes"]["count"],
                          "assets": stats["assets"]["count"],
                          "class_embeddings": (stats.get("class_embeddings")
                                               or {}).get("count", 0)}
    summary["stats"] = stats
    return summary


def _utf8_console() -> None:
    """把重定向的 stdout/stderr 切到 UTF-8（Windows 控制台默认 cp936 会把中文打成乱码）。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            enc = str(getattr(stream, "encoding", "") or "").lower()
            if enc in ("utf-8", "utf8"):
                continue
            if hasattr(stream, "isatty") and stream.isatty():
                continue
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                                       # noqa: BLE001
            pass


def main(argv=None) -> int:
    _utf8_console()
    ap = argparse.ArgumentParser(description="D3 多通道检索 + 共识自动标注落库")
    ap.add_argument("--classes", default=",".join(DEFAULT_CLASSES),
                    help="逗号分隔的新类名，默认 " + ",".join(DEFAULT_CLASSES))
    ap.add_argument("--max-per-class", type=int, default=None,
                    help="每类每轮下载上限（默认取配置 thresholds.max_per_class）")
    ap.add_argument("--channels", default="all",
                    help="all 或逗号分隔：local,huggingface,openverse,wikimedia")
    ap.add_argument("--db", default=None, help="候选池 SQLite 路径（默认取配置）")
    ap.add_argument("--raw-dir", default=None, help="下载图片目录（默认取配置）")
    ap.add_argument("--config", default=None, help="配置文件路径（默认 configs/autolearn.yaml）")
    ap.add_argument("--no-download", action="store_true", help="只检索不下载（排障用）")
    ap.add_argument("--json", action="store_true", help="打印完整 JSON 汇总")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except ValueError as exc:
        print("[fetch_datasets] 配置错误: " + str(exc), file=sys.stderr)
        return 2
    classes = [c.strip() for c in str(args.classes).replace(";", ",").split(",")
               if c.strip()]
    if not classes:
        print("[fetch_datasets] --classes 为空", file=sys.stderr)
        return 2
    try:
        summary = run(classes, channels=args.channels,
                      max_per_class=args.max_per_class, cfg=cfg,
                      db_path=args.db, raw_dir=args.raw_dir,
                      download=not args.no_download)
    except ValueError as exc:
        print("[fetch_datasets] 参数错误: " + str(exc), file=sys.stderr)
        return 2
    except Exception as exc:                                    # noqa: BLE001
        print("[fetch_datasets] 失败: " + type(exc).__name__ + ": " + str(exc),
              file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        for cls, cs in summary["classes"].items():
            print("[fetch_datasets] class=%s keywords=%s images=%d inserted=%d "
                  "accepted=%d (A=%d B=%d) rejected=%d dup=%d downloaded=%d datasets=%d"
                  % (cls, "/".join(cs["keywords"]), cs["images"], cs["inserted"],
                     cs["accepted"], cs["accepted_a"], cs["accepted_b"],
                     cs["rejected"], cs["duplicates"], cs["downloaded"],
                     cs["datasets"]))
            for channel, chs in cs["channels"].items():
                print("  [%s] found=%d downloaded=%d accepted A=%d B=%d rejected=%d "
                      "datasets=%d lic_skip=%d errors=%d%s"
                      % (channel, chs["n_items"], chs["n_downloaded"],
                         chs["accepted_a"], chs["accepted_b"], chs["rejected"],
                         chs["n_datasets"], chs["n_license_skipped"],
                         chs["n_errors"],
                         (" error=" + str(chs["error"])[:160]) if chs["error"] else ""))
            for err in cs["errors"]:
                print("  ! " + err)
        t = summary["totals"]
        rows = summary["db_rows"]
        print("[fetch_datasets] totals: images=%d inserted=%d accepted=%d (A=%d B=%d) "
              "rejected=%d downloaded=%d datasets=%d"
              % (t["images"], t["inserted"], t["accepted"], t["accepted_a"],
                 t["accepted_b"], t["rejected"], t["downloaded"], t["datasets"]))
        print("[fetch_datasets] db=%s rows: candidates=%d (accepted=%d [A=%d/B=%d]/"
              "rejected=%d/pending=%d) fetch_log=%d new_classes=%d assets=%d "
              "class_embeddings=%d"
              % (summary["db_path"], rows["candidates"], rows["accepted"],
                 rows["accepted_a"], rows["accepted_b"], rows["rejected"],
                 rows["pending"], rows["fetch_log"], rows["new_classes"],
                 rows["assets"], rows["class_embeddings"]))
        print("[fetch_datasets] daily downloads: cap=%d used_before=%d used_now=%d "
              "remaining=%d" % (summary["daily_download"]["cap"],
                                summary["daily_download"]["used_before"],
                                summary["daily_download"]["used_now"],
                                summary["daily_download"]["remaining"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
