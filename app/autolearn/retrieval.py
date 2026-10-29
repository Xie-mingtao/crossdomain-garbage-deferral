"""app.autolearn.retrieval - D3 多通道检索 + 授权图片下载 + 去重（全部 keyless）。

通道（docs/52 §1）
-----------------
- local      data4/raw/** 目录名关键词匹配（已在训练池里的图按 file_sha1 跳过）；
- huggingface https://huggingface.co/api/datasets?search=<kw> —— **只取数据集元数据**，
             不下载（数据集内容许可/结构不可控），dataset id 供审计与后续人工建库；
- openverse  https://api.openverse.org/v1/images/?q=<kw>&license_type=commercial&page_size=20
- wikimedia  https://commons.wikimedia.org/w/api.php?action=query&generator=search&...&prop=imageinfo
             仅下载 openverse / wikimedia 返回的图片 URL，**绝不访问返回 URL 之外的域名**，
             且必须带可商业复用的许可（cc0/pdm/by/by-sa）；许可缺失或含 nc/nd 一律跳过。

约束
----
- 全部 keyless；UA 固定 'wood-thesis-research'；单请求 timeout 20 s；请求间有最小间隔
  （尊重各站速率限制）；
- 失败隔离：单个通道/单张图失败只记录 error，绝不向上抛（每类每轮下载 <= max_per_class）；
- 去重：sha1(bytes) + 64-bit 平均哈希（pHash-lite，汉明距离 <= 2 视为近重复）；
- 文件布局：artifacts/autolearn/raw/<class>/<sha1>.<ext>（class 名做 Windows 安全清洗）。

collect_class() 是本模块唯一编排入口：返回每通道结果 + 待标注 images 列表（本地引用 +
已下载文件），供 tools/fetch_datasets.py 标注、落库与写 fetch_log。
"""

from __future__ import annotations

import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from app.autolearn.store import DEFAULT_RAW_DIR, sha1_file, sha1_hex

__all__ = [
    "CHANNELS", "DOWNLOAD_CHANNELS", "DEFAULT_USER_AGENT", "HTTP_TIMEOUT_S",
    "MAX_BYTES", "MAX_PER_CLASS", "RATE_LIMIT_S", "IMAGE_EXTS",
    "RateLimiter", "Deduper", "average_hash", "normalize_license",
    "search_local", "search_huggingface", "search_openverse", "search_wikimedia",
    "search_channel", "download_url", "save_image_bytes", "collect_class",
    "load_known_sha1", "safe_class_dir",
]

CHANNELS = ("local", "huggingface", "openverse", "wikimedia")
DOWNLOAD_CHANNELS = ("openverse", "wikimedia")
DEFAULT_USER_AGENT = "wood-thesis-research"
HTTP_TIMEOUT_S = 20.0
MAX_BYTES = 8 * 1024 * 1024
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_PER_CLASS = 20
RATE_LIMIT_S = 1.0
MIN_SIDE = 64                   # 小于 64px 的图对训练无价值，直接跳过
NEAR_DUP_HAMMING = 2            # 64-bit 平均哈希汉明距离 <= 2 视为近重复
DEFAULT_LOCAL_ROOT = "data4/raw"
DEFAULT_SPLITS_CSV = "data4/splits/samples4v3.csv"

HUGGINGFACE_URL = "https://huggingface.co/api/datasets"
OPENVERSE_URL = "https://api.openverse.org/v1/images/"
WIKIMEDIA_URL = "https://commons.wikimedia.org/w/api.php"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FMT_EXT = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp",
           "BMP": ".bmp"}

_SHA1_RE = re.compile(r"^[0-9a-f]{16,40}$")


# ---------------------------------------------------------------- HTTP 基础
def _urlopen(url: str, timeout: float = HTTP_TIMEOUT_S) -> bytes:
    """唯一的 HTTP 出口（单测 monkeypatch 本函数即可完全离线）。"""
    req = urllib.request.Request(str(url), headers={
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "*/*",
    })
    with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
        return resp.read()


def _request_json(url: str, *, timeout: float = HTTP_TIMEOUT_S):
    try:
        raw = _urlopen(url, timeout=timeout)
    except Exception as exc:                                    # noqa: BLE001
        return None, type(exc).__name__ + ": " + str(exc)[:300]
    try:
        if len(raw) > MAX_JSON_BYTES:
            return None, "payload_too_large"
        return json.loads(raw.decode("utf-8", "replace")), None
    except Exception as exc:                                    # noqa: BLE001
        return None, "json_error: " + str(exc)[:200]


def _request_bytes(url: str, *, timeout: float = HTTP_TIMEOUT_S,
                   max_bytes: int = MAX_BYTES):
    try:
        raw = _urlopen(url, timeout=timeout)
    except Exception as exc:                                    # noqa: BLE001
        return None, type(exc).__name__ + ": " + str(exc)[:300]
    if not raw:
        return None, "empty_body"
    if len(raw) > int(max_bytes):
        return None, "payload_too_large"
    return raw, None


class RateLimiter:
    """最小请求间隔（同一通道内）。sleep/clock 可注入，单测零等待。"""

    def __init__(self, interval: float = RATE_LIMIT_S, *, sleep=None, clock=None) -> None:
        self.interval = max(0.0, float(interval))
        self._sleep = sleep or time.sleep
        self._clock = clock or time.monotonic
        self._last = None

    def wait(self) -> None:
        if self.interval <= 0.0:
            return
        now = self._clock()
        if self._last is not None:
            delay = self.interval - (now - self._last)
            if delay > 0:
                self._sleep(delay)
                now = self._clock()
        self._last = now


# ---------------------------------------------------------------- 图片工具
def average_hash(image) -> int:
    """64-bit 平均哈希（pHash-lite）：8x8 灰度 -> 与均值比较。可接 PIL.Image 或图片字节。"""
    if isinstance(image, (bytes, bytearray)):
        with Image.open(io.BytesIO(image)) as im:
            return average_hash(im)
    if isinstance(image, (str, Path)):
        with Image.open(str(image)) as im:
            return average_hash(im)
    g = image.convert("L").resize((8, 8), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.float32)
    avg = float(arr.mean())
    bits = 0
    for value in arr.flatten().tolist():
        bits = (bits << 1) | (1 if float(value) > avg else 0)
    return int(bits)


def _hamming(a: int, b: int) -> int:
    return int(a ^ b).bit_count()


def _ahash_informative(ahash: int) -> bool:
    """纯色/极低方差图（平均哈希全 0 或全 1）不参与近重复判定，避免把所有纯色图当成一张。"""
    return int(ahash) not in (0, (1 << 64) - 1)


class Deduper:
    """sha1 + 64-bit 平均哈希去重索引（可预载已有 raw 目录与训练池 sha1）。"""

    def __init__(self, known_sha1=None) -> None:
        self.known_sha1 = set(str(s) for s in (known_sha1 or ()))
        self.sha1s = set()
        self.ahashes: dict = {}
        self.n_sha1_dup = 0
        self.n_near_dup = 0

    def load_dir(self, root: str | Path) -> int:
        """预载已有 raw 目录（跨轮去重）；返回载入图片数。"""
        root = Path(root)
        if not root.is_dir():
            return 0
        loaded = 0
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
                continue
            try:
                with Image.open(path) as im:
                    im.load()
                    ah = average_hash(im)
            except Exception:                                   # noqa: BLE001
                continue
            stem = path.stem.lower()
            sha = stem if _SHA1_RE.match(stem) else sha1_file(path)
            self.add(sha, ah)
            loaded += 1
        return loaded

    def check(self, sha1: str, ahash: int | None = None) -> str | None:
        sha1 = str(sha1 or "")
        if not sha1:
            return None
        if sha1 in self.known_sha1 or sha1 in self.sha1s:
            self.n_sha1_dup += 1
            return "sha1_duplicate"
        if ahash is not None and _ahash_informative(int(ahash)):
            for known, _sha in self.ahashes.items():
                if _hamming(int(ahash), int(known)) <= NEAR_DUP_HAMMING:
                    self.n_near_dup += 1
                    return "near_duplicate"
        return None

    def add(self, sha1: str, ahash: int | None = None) -> None:
        sha1 = str(sha1 or "")
        if sha1:
            self.sha1s.add(sha1)
        if ahash is not None:
            self.ahashes[int(ahash)] = sha1


def _prepare_image(data: bytes):
    """校验图片字节 -> (info, error)；info 含 format/ext/width/height/ahash。"""
    if not data:
        return None, "empty_body"
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            fmt = (im.format or "").upper()
            width, height = im.size
            ah = average_hash(im)
    except Exception as exc:                                    # noqa: BLE001
        return None, "decode_error: " + type(exc).__name__ + ": " + str(exc)[:160]
    ext = FMT_EXT.get(fmt)
    if ext is None:
        return None, "unsupported_format: " + (fmt or "unknown")
    if min(width, height) < MIN_SIDE:
        return None, "too_small: %dx%d" % (width, height)
    return {"format": fmt, "ext": ext, "width": int(width), "height": int(height),
            "ahash": int(ah)}, None


def safe_class_dir(class_name: str) -> str:
    """类别名 -> Windows 安全目录名（中文保留，非法字符替换为下划线）。"""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(class_name or "").strip())
    s = s.strip(" .")
    return s or "unknown_class"


def save_image_bytes(data: bytes, dest_dir: str | Path, *,
                     deduper: Deduper | None = None, sha1: str | None = None,
                     source_url: str | None = None) -> dict:
    """校验 + 去重 + 落盘；失败返回 {"ok": False, "error": ...}（不抛异常）。"""
    info, err = _prepare_image(data)
    if info is None:
        return {"ok": False, "error": err, "source_url": source_url}
    sha = sha1 or sha1_hex(data)
    if deduper is not None:
        dup = deduper.check(sha, info["ahash"])
        if dup:
            return {"ok": False, "error": dup, "sha1": sha, "ahash": info["ahash"],
                    "source_url": source_url}
    dest = Path(dest_dir)
    try:
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / (sha + info["ext"])
        path.write_bytes(data)
    except Exception as exc:                                    # noqa: BLE001
        return {"ok": False, "error": "write_error: " + type(exc).__name__ + ": "
                + str(exc)[:160], "source_url": source_url}
    if deduper is not None:
        deduper.add(sha, info["ahash"])
    return {"ok": True, "sha1": sha, "image_path": str(path), "ahash": info["ahash"],
            "format": info["format"], "width": info["width"],
            "height": info["height"], "bytes": len(data), "source_url": source_url}


def download_url(url: str, dest_dir: str | Path, *,
                 timeout: float = HTTP_TIMEOUT_S, max_bytes: int = MAX_BYTES,
                 deduper: Deduper | None = None) -> dict:
    """下载单张图并落盘；网络/解码/去重失败都只返回错误（绝不抛）。

    只接受 API 返回的 http(s) URL，拒绝 file:// 等本地 scheme（避免把本地文件当下载）。
    """
    if not str(url or "").lower().startswith(("http://", "https://")):
        return {"ok": False, "error": "unsupported_url_scheme", "source_url": url}
    data, err = _request_bytes(url, timeout=timeout, max_bytes=max_bytes)
    if data is None:
        return {"ok": False, "error": err, "source_url": url}
    return save_image_bytes(data, dest_dir, deduper=deduper, source_url=url)


# ---------------------------------------------------------------- 许可
def normalize_license(text) -> str | None:
    """许可归一：cc0 / by / by-sa；缺失或含 nc/nd 返回 None（拒绝下载）。"""
    if text is None:
        return None
    s = str(text).strip().lower()
    if not s:
        return None
    compact = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    tokens = set(t for t in compact.split("-") if t)
    if tokens & {"nc", "nd"} or "noncommercial" in compact or "noderiv" in compact:
        return None
    if compact.startswith("cc0") or compact in {"pd", "pdm", "pdm-1-0"} \
            or "public-domain" in compact or "publicdomain" in compact:
        return "cc0"
    if "by-sa" in compact or "share-alike" in compact or "sharealike" in compact:
        return "by-sa"
    if compact.startswith("by") or compact.startswith("cc-by"):
        return "by"
    return None


def _strip_html(value) -> str | None:
    if value is None:
        return None
    s = html.unescape(re.sub(r"<[^>]+>", " ", str(value)))
    s = re.sub(r"\s+", " ", s).strip()
    return s[:300] or None


def _meta_value(meta, key) -> str | None:
    if not isinstance(meta, dict):
        return None
    item = meta.get(key)
    if isinstance(item, dict):
        return _strip_html(item.get("value"))
    return _strip_html(item)


# ---------------------------------------------------------------- 通道结果
def _empty_result(channel: str, keywords, *, error: str | None = None) -> dict:
    kws = _clean_keywords(keywords)
    return {"channel": str(channel), "query": " ".join(kws), "keywords": kws,
            "items": [], "n_items": 0, "datasets": [], "n_license_skipped": 0,
            "n_skipped_known": 0, "error": error, "elapsed_s": 0.0}


def _clean_keywords(keywords) -> list:
    if keywords is None:
        return []
    if isinstance(keywords, str):
        keywords = [keywords]
    out = []
    for k in keywords:
        k = str(k or "").strip()
        if k and k not in out:
            out.append(k)
    return out


def _join_error(old: str | None, new: str | None) -> str | None:
    parts = [p for p in (old, new) if p]
    return "; ".join(parts)[:2000] or None


# ---------------------------------------------------------------- 通道：local
def search_local(keywords, *, root: str | Path = DEFAULT_LOCAL_ROOT,
                 limit: int = MAX_PER_CLASS, known_sha1=None) -> dict:
    """data4/raw/** 目录名关键词匹配；已在训练池（file_sha1）的图直接跳过。"""
    t0 = time.perf_counter()
    result = _empty_result("local", keywords)
    kws = [k.casefold() for k in result["keywords"]]
    if not kws:
        result["error"] = "no_keywords"
        return result
    root_path = Path(root)
    if not root_path.is_dir():
        result["error"] = "local_root_missing: " + str(root_path)
        return result
    if int(limit) <= 0:
        return result
    known = set(str(s) for s in (known_sha1 or ()))
    matched = []
    for dirpath, _dirnames, _filenames in os_walk(root_path):
        name = Path(dirpath).name.casefold()
        if any(k in name for k in kws):
            matched.append(Path(dirpath))
    seen = set()
    items = []
    for folder in matched:
        try:
            files = sorted(p for p in folder.rglob("*")
                           if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        except OSError:
            continue
        for path in files:
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            try:
                sha = sha1_file(path)
            except OSError:
                continue
            if known and sha in known:
                result["n_skipped_known"] += 1
                continue
            items.append({
                "channel": "local", "kind": "local_path",
                "image_path": _repo_rel(path), "sha1": sha,
                "source_url": None, "license": None, "license_norm": None,
                "author": None, "query": " ".join(result["keywords"]),
                "title": path.name,
            })
            if len(items) >= max(0, int(limit)):
                break
        if len(items) >= max(0, int(limit)):
            break
    result.update({"items": items, "n_items": len(items),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


def os_walk(root):
    """os.walk 的薄包装（单测可 monkeypatch，避免大目录树扫描）。"""
    import os
    return os.walk(root)


def _repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except Exception:                                           # noqa: BLE001
        return str(path.resolve())


# ---------------------------------------------------------------- 通道：HuggingFace
def search_huggingface(keywords, *, limit: int = MAX_PER_CLASS,
                       rate: RateLimiter | None = None,
                       timeout: float = HTTP_TIMEOUT_S) -> dict:
    """只取数据集元数据（id/下载量/许可），**不下载任何内容**。"""
    t0 = time.perf_counter()
    result = _empty_result("huggingface", keywords)
    kws = result["keywords"]
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(limit)))
    for kw in kws:
        url = HUGGINGFACE_URL + "?" + urllib.parse.urlencode(
            {"search": kw, "limit": page, "full": "false"})
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        if not isinstance(data, list):
            result["error"] = _join_error(result["error"],
                                          kw + ": unexpected_payload")
            continue
        for row in data:
            if not isinstance(row, dict):
                continue
            rid = row.get("id")
            if not rid:
                continue
            result["items"].append({
                "channel": "huggingface", "kind": "dataset",
                "dataset_id": str(rid),
                "url": "https://huggingface.co/datasets/" + str(rid),
                "source_url": "https://huggingface.co/datasets/" + str(rid),
                "license": None if row.get("license") is None else str(row["license"]),
                "license_norm": None, "author": str(rid).split("/")[0]
                if "/" in str(rid) else None,
                "query": kw, "title": str(rid),
                "downloads": row.get("downloads"),
            })
            if len(result["items"]) >= max(0, int(limit)):
                break
        if len(result["items"]) >= max(0, int(limit)):
            break
    result["datasets"] = [i["dataset_id"] for i in result["items"]]
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


# ---------------------------------------------------------------- 通道：Openverse
def search_openverse(keywords, *, limit: int = MAX_PER_CLASS,
                     rate: RateLimiter | None = None,
                     timeout: float = HTTP_TIMEOUT_S) -> dict:
    """Openverse 图片搜索（license_type=commercial），仅保留可商业复用许可的 URL。"""
    t0 = time.perf_counter()
    result = _empty_result("openverse", keywords)
    kws = result["keywords"]
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(limit)))
    for kw in kws:
        url = OPENVERSE_URL + "?" + urllib.parse.urlencode(
            {"q": kw, "license_type": "commercial", "page_size": page})
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        rows = data.get("results") if isinstance(data, dict) else None
        if not isinstance(rows, list):
            result["error"] = _join_error(result["error"], kw + ": unexpected_payload")
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            image_url = row.get("url") or row.get("thumbnail")
            if not image_url:
                continue
            raw_license = " ".join(str(x) for x in (row.get("license"),
                                                    row.get("license_version"))
                                   if x) or None
            norm = normalize_license(raw_license)
            if norm is None:
                result["n_license_skipped"] += 1
                continue
            result["items"].append({
                "channel": "openverse", "kind": "image_url",
                "url": str(image_url), "source_url": str(image_url),
                "license": raw_license, "license_norm": norm,
                "author": _strip_html(row.get("creator")),
                "query": kw, "title": _strip_html(row.get("title")) or "",
            })
            if len(result["items"]) >= max(0, int(limit)):
                break
        if len(result["items"]) >= max(0, int(limit)):
            break
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


# ---------------------------------------------------------------- 通道：Wikimedia
def search_wikimedia(keywords, *, limit: int = MAX_PER_CLASS,
                     rate: RateLimiter | None = None,
                     timeout: float = HTTP_TIMEOUT_S) -> dict:
    """Wikimedia Commons 图片搜索（namespace 6），仅保留可商业复用许可的 URL。"""
    t0 = time.perf_counter()
    result = _empty_result("wikimedia", keywords)
    kws = result["keywords"]
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(limit)))
    for kw in kws:
        params = {
            "action": "query", "generator": "search", "gsrsearch": kw,
            "gsrnamespace": "6", "gsrlimit": str(page),
            "prop": "imageinfo", "iiprop": "url|extmetadata",
            "iiextmetadatafilter": "LicenseShortName|UsageTerms|Artist|LicenseUrl",
            "format": "json", "formatversion": "2",
        }
        url = WIKIMEDIA_URL + "?" + urllib.parse.urlencode(params)
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        pages = None
        if isinstance(data, dict):
            query = data.get("query")
            if isinstance(query, dict):
                pages = query.get("pages")
        if pages is None:
            result["error"] = _join_error(result["error"], kw + ": unexpected_payload")
            continue
        if isinstance(pages, dict):                     # formatversion=1 兼容
            pages = list(pages.values())
        for page_row in pages:
            if not isinstance(page_row, dict):
                continue
            infos = page_row.get("imageinfo") or []
            info = infos[0] if infos and isinstance(infos[0], dict) else {}
            image_url = info.get("url")
            if not image_url:
                continue
            meta = info.get("extmetadata") or {}
            raw_license = _meta_value(meta, "LicenseShortName") \
                or _meta_value(meta, "UsageTerms")
            norm = normalize_license(raw_license)
            if norm is None:
                result["n_license_skipped"] += 1
                continue
            result["items"].append({
                "channel": "wikimedia", "kind": "image_url",
                "url": str(image_url), "source_url": str(image_url),
                "license": raw_license, "license_norm": norm,
                "author": _meta_value(meta, "Artist"),
                "query": kw, "title": _strip_html(page_row.get("title")) or "",
            })
            if len(result["items"]) >= max(0, int(limit)):
                break
        if len(result["items"]) >= max(0, int(limit)):
            break
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


# ---------------------------------------------------------------- 通道调度
_SEARCH_FNS = {
    "huggingface": search_huggingface,
    "openverse": search_openverse,
    "wikimedia": search_wikimedia,
}


def search_channel(channel: str, keywords, *, limit: int = MAX_PER_CLASS,
                   limiter: RateLimiter | None = None,
                   timeout: float = HTTP_TIMEOUT_S) -> dict:
    """按通道名搜索；未知通道/任何异常都转为 error 字段（不抛）。"""
    channel = str(channel or "")
    if channel == "local":
        try:
            return search_local(keywords, limit=limit)
        except Exception as exc:                                # noqa: BLE001
            return _empty_result("local", keywords,
                                 error="crashed: " + type(exc).__name__ + ": "
                                 + str(exc)[:200])
    fn = _SEARCH_FNS.get(channel)
    if fn is None:
        return _empty_result(channel, keywords, error="unknown_channel: " + channel)
    try:
        return fn(keywords, limit=limit, rate=limiter, timeout=timeout)
    except Exception as exc:                                    # noqa: BLE001
        return _empty_result(channel, keywords,
                             error="crashed: " + type(exc).__name__ + ": "
                             + str(exc)[:200])


# ---------------------------------------------------------------- 训练池/去重
def load_known_sha1(csv_path: str | Path = DEFAULT_SPLITS_CSV) -> set:
    """训练池已有的 file_sha1 集合（data4/splits/samples4v3.csv）；缺失返回空集。"""
    path = Path(csv_path)
    if not path.is_file():
        return set()
    try:
        import csv
        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            return {str(row.get("file_sha1")).strip() for row in reader
                    if row.get("file_sha1")}
    except Exception:                                           # noqa: BLE001
        return set()


# ---------------------------------------------------------------- 编排
def collect_class(class_name: str, channels, keywords=None, *,
                  raw_dir: str | Path = DEFAULT_RAW_DIR,
                  max_per_class: int = MAX_PER_CLASS,
                  known_sha1=None,
                  deduper: Deduper | None = None,
                  daily_budget: int | None = None,
                  rate_interval: float = RATE_LIMIT_S,
                  timeout: float = HTTP_TIMEOUT_S,
                  max_bytes: int = MAX_BYTES,
                  sleep=None, download: bool = True) -> dict:
    """一个类别的全通道检索 + 下载。

    返回 {"class", "channels", "images", "datasets", "n_downloaded", "n_local",
    "capped", "errors"}；images 是待标注清单（本地引用 + 已下载文件），每项含
    sha1/image_path/channel/source_url/license/author/query。任何失败只进 errors。
    """
    result = {"class": str(class_name), "keywords": _clean_keywords(keywords)
              or [str(class_name)], "channels": [], "images": [], "datasets": [],
              "n_downloaded": 0, "n_local": 0, "capped": False, "errors": []}
    known = set(str(s) for s in (known_sha1 or ()))
    if deduper is None:
        deduper = Deduper(known_sha1=known)
        try:
            deduper.load_dir(raw_dir)
        except Exception:                                       # noqa: BLE001
            pass
    else:
        deduper.known_sha1 |= known
    dest_dir = Path(raw_dir) / safe_class_dir(class_name)
    cap = max(0, int(max_per_class))
    if daily_budget is not None:
        cap = min(cap, max(0, int(daily_budget)))
        if cap <= 0:
            result["capped"] = True
    downloads_done = 0

    for channel in channels or ():
        channel = str(channel or "")
        ch = {"channel": channel, "query": " ".join(result["keywords"]),
              "keywords": list(result["keywords"]), "n_items": 0,
              "n_downloaded": 0, "n_dup_sha1": 0, "n_dup_near": 0,
              "n_license_skipped": 0, "n_errors": 0, "n_skipped_known": 0,
              "images": [], "error": None}
        try:
            limiter = RateLimiter(0.0 if channel == "local" else float(rate_interval),
                                  sleep=sleep)
            if channel == "local":
                found = search_local(result["keywords"],
                                     limit=max(0, int(max_per_class)),
                                     known_sha1=known)
                ch["n_items"] = found.get("n_items", 0)
                ch["n_skipped_known"] = found.get("n_skipped_known", 0)
                ch["error"] = found.get("error")
                for item in found.get("items", []):
                    image = {"sha1": item.get("sha1"),
                             "image_path": item.get("image_path"),
                             "channel": "local", "kind": "local",
                             "source_url": None, "license": None, "author": None,
                             "query": item.get("query"),
                             "title": item.get("title")}
                    ch["images"].append(image)
                    result["images"].append(image)
                    result["n_local"] += 1
                if ch["error"]:
                    result["errors"].append(channel + ": " + ch["error"])
                result["channels"].append(ch)
                continue
            found = search_channel(channel, result["keywords"], limit=cap,
                                   limiter=limiter, timeout=timeout)
            ch["n_items"] = found.get("n_items", 0)
            ch["error"] = found.get("error")
            ch["n_license_skipped"] = found.get("n_license_skipped", 0)
            for item in found.get("items", []):
                if item.get("kind") == "dataset":
                    result["datasets"].append({
                        "channel": channel, "dataset_id": item.get("dataset_id"),
                        "url": item.get("url"), "query": item.get("query")})
                    continue
                if not download or channel not in DOWNLOAD_CHANNELS:
                    continue
                if downloads_done >= cap:
                    result["capped"] = True
                    break
                limiter.wait()
                dl = download_url(item.get("url"), dest_dir, timeout=timeout,
                                  max_bytes=max_bytes, deduper=deduper)
                if not dl.get("ok"):
                    err = str(dl.get("error") or "")
                    if err == "sha1_duplicate":
                        ch["n_dup_sha1"] += 1
                    elif err == "near_duplicate":
                        ch["n_dup_near"] += 1
                    else:
                        ch["n_errors"] += 1
                    continue
                downloads_done += 1
                result["n_downloaded"] += 1
                ch["n_downloaded"] += 1
                image = {"sha1": dl.get("sha1"), "image_path": dl.get("image_path"),
                         "channel": channel, "kind": "download",
                         "source_url": item.get("source_url") or item.get("url"),
                         "license": item.get("license_norm"),
                         "license_raw": item.get("license"),
                         "author": item.get("author"),
                         "query": item.get("query"),
                         "title": item.get("title")}
                ch["images"].append(image)
                result["images"].append(image)
            if ch["error"]:
                result["errors"].append(channel + ": " + ch["error"])
        except Exception as exc:                                # noqa: BLE001
            ch["error"] = "crashed: " + type(exc).__name__ + ": " + str(exc)[:200]
            result["errors"].append(channel + ": " + ch["error"])
        result["channels"].append(ch)
    return result
