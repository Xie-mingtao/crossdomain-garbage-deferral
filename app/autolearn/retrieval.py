"""app.autolearn.retrieval - D3 多通道检索 + 授权图片下载 + 去重（全部 keyless）。

通道（docs/52 §1；2026-10-30 扩容）
-----------------------------------
- local               data4/raw/** 目录名关键词匹配（已在训练池里的图按 file_sha1 跳过）；
- huggingface         https://huggingface.co/api/datasets?search=<kw> —— **只取数据集元数据**，
                      不下载，dataset id 供审计；
- huggingface_download https://huggingface.co/api/datasets?search=<kw>&full=true 找图像数据集，
                      用 /api/datasets/<id>/tree/main?recursive=true 拿文件清单，
                      再经 https://huggingface.co/datasets/<id>/resolve/main/<path> 下载
                      **只下载 .jpg/.jpeg/.png**；必须数据集许可可再分发（cc0/by/by-sa/mit/apache…）；
- modelscope          https://modelscope.cn/api/v1/datasets?Name=<kw> 元数据优先；只有返回
                      **公开可解析的文件清单** 时才按 /repo?Revision=master&FilePath=... 下载；
- zenodo              https://zenodo.org/api/records?q=<kw>&type=dataset，只下载记录里
                      直接暴露的 .jpg/.jpeg/.png 文件（zip/tif 等一律不碰）；
- github              GitHub 已知数据集仓库的 git tree（https://api.github.com/repos/.../git/trees）
                      推出 raw.githubusercontent.com 图片 URL；仓库许可必须可再分发；
- openverse           https://api.openverse.org/v1/images/?q=<kw>&license_type=commercial
- wikimedia           https://commons.wikimedia.org/w/api.php?action=query&generator=search&...
                      仅下载 API/文件清单返回的图片 URL，**绝不访问返回 URL 之外的域名**，
                      且必须带可再分发许可（cc0/pdm/by/by-sa 或 MIT/Apache 等宽松许可）；
                      许可缺失、含 nc/nd、GPL、openrail、unknown 一律跳过。

约束
----
- 全部 keyless；UA 固定 'wood-thesis-research'；**单请求 timeout 20 s**；请求间有最小间隔
  （尊重各站速率限制）；单通道内部任何失败只进 error/n_errors，绝不中断整轮；
- 失败隔离：单个通道/单张图失败只记录 error，绝不向上抛（每类每轮下载 <= max_per_class，
  默认 60；全库每日 <= daily_download_cap）；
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
    "MAX_BYTES", "MAX_PER_CLASS", "RATE_LIMIT_S", "IMAGE_EXTS", "IMAGE_URL_EXTS",
    "GITHUB_DATASET_REGISTRY", "RateLimiter", "Deduper", "average_hash",
    "normalize_license", "normalize_dataset_license",
    "search_local", "search_huggingface", "search_huggingface_download",
    "search_modelscope", "search_zenodo", "search_github", "search_openverse",
    "search_wikimedia", "search_channel", "download_url", "save_image_bytes",
    "collect_class", "load_known_sha1", "safe_class_dir",
]

CHANNELS = ("local", "huggingface", "huggingface_download", "modelscope",
            "zenodo", "github", "openverse", "wikimedia")
DOWNLOAD_CHANNELS = ("huggingface_download", "modelscope", "zenodo", "github",
                     "openverse", "wikimedia")
DEFAULT_USER_AGENT = "wood-thesis-research"
HTTP_TIMEOUT_S = 20.0
MAX_BYTES = 8 * 1024 * 1024
MAX_JSON_BYTES = 4 * 1024 * 1024
MAX_PER_CLASS = 60              # 2026-10-30 由 20 提升到 60（新通道扩容）
RATE_LIMIT_S = 1.0
MIN_SIDE = 64                   # 小于 64px 的图对训练无价值，直接跳过
NEAR_DUP_HAMMING = 2            # 64-bit 平均哈希汉明距离 <= 2 视为近重复
DEFAULT_LOCAL_ROOT = "data4/raw"
DEFAULT_SPLITS_CSV = "data4/splits/samples4v3.csv"

HUGGINGFACE_URL = "https://huggingface.co/api/datasets"
HUGGINGFACE_API = "https://huggingface.co/api/datasets/%s"
HUGGINGFACE_TREE = "https://huggingface.co/api/datasets/%s/tree/%s?recursive=true"
HUGGINGFACE_RESOLVE = "https://huggingface.co/datasets/%s/resolve/%s/%s"
MODELSCOPE_URL = "https://modelscope.cn/api/v1/datasets"
MODELSCOPE_API = "https://modelscope.cn/api/v1/datasets/%s"
MODELSCOPE_TREE = "https://modelscope.cn/api/v1/datasets/%s/repo/tree"
MODELSCOPE_FILE = "https://modelscope.cn/api/v1/datasets/%s/repo"
ZENODO_URL = "https://zenodo.org/api/records"
GITHUB_API = "https://api.github.com/repos/%s"
GITHUB_TREE = "https://api.github.com/repos/%s/git/trees/%s?recursive=true"
GITHUB_RAW = "https://raw.githubusercontent.com/%s/%s/%s"
OPENVERSE_URL = "https://api.openverse.org/v1/images/"
WIKIMEDIA_URL = "https://commons.wikimedia.org/w/api.php"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGE_URL_EXTS = (".jpg", ".jpeg", ".png")      # 数据集通道只下载这三种
# 已知垃圾/废弃物数据集仓库（仅当 git tree 里能推出 raw 图片 URL 且许可可再分发时才下载）。
GITHUB_DATASET_REGISTRY = (
    {"repo": "Harsh9524/AquaTrash", "path_contains": ("images/",),
     "match_keywords": ("trash", "garbage", "waste", "litter", "rubbish",
                        "recycl", "debris"),
     "note": "AquaTrash 水面垃圾图像（MIT）"},
    {"repo": "garythung/trashnet", "path_contains": ("data/",),
     "match_keywords": ("trash", "garbage", "waste", "litter"),
     "note": "TrashNet 官方仓库（MIT；仓库不含图片时自动跳过）"},
    {"repo": "vasantvohra/TrashNet", "path_contains": ("data/",),
     "match_keywords": ("trash", "garbage", "waste", "litter"),
     "note": "TrashNet 镜像（MIT）"},
)
# 数据集级别可再分发许可白名单（normalize_dataset_license 的返回值）。
DATASET_LICENSE_REJECT = ("noncommercial", "noderiv", "research-only", "openrail",
                          "unknown", "other", "gpl", "agpl", "lgpl")
_FALSE_IMAGE_HINTS = ("confusion", "curve", "matrix", "logo", "plot", "chart",
                      "figure", "preview", "banner", "screenshot", "thumbnail")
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


def normalize_dataset_license(text) -> str | None:
    """数据集/仓库级许可归一：只接受可再分发的许可，返回不透明字符串供审计。

    cc0 / by / by-sa 与 MIT / Apache-2.0 / BSD / ISC / Unlicense 通过；
    nc/nd、GPL 系、openrail、unknown、缺失一律 None（不下载）。列表输入任一项通过即可。
    """
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        for item in text:
            norm = normalize_dataset_license(item)
            if norm:
                return norm
        return None
    s = str(text).strip().lower()
    if not s:
        return None
    compact = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    if not compact:
        return None
    tokens = set(t for t in compact.split("-") if t)
    if tokens & {"nc", "nd"} or any(tag in compact for tag in DATASET_LICENSE_REJECT):
        return None
    if compact.startswith("cc0") or compact in {"pd", "pdm", "pdm-1-0"} \
            or "public-domain" in compact or "publicdomain" in compact:
        return "cc0"
    if "by-sa" in compact or "share-alike" in compact or "sharealike" in compact:
        return "by-sa"
    if compact.startswith("cc-by") or compact.startswith("by"):
        return "by"
    if compact.startswith("apache"):
        return "apache-2.0"
    if compact.startswith("mit"):
        return "mit"
    if compact.startswith("bsd"):
        return "bsd"
    if compact.startswith("isc"):
        return "isc"
    if compact.startswith("unlicense"):
        return "unlicense"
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
            "items": [], "n_items": 0, "datasets": [], "dataset_meta": [],
            "n_datasets": 0, "n_datasets_no_files": 0, "n_license_skipped": 0,
            "n_skipped_known": 0, "n_errors": 0, "error": error, "elapsed_s": 0.0}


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


# ---------------------------------------------------------------- 数据集通道公共
def _image_path_ok(path) -> bool:
    """文件清单中的路径是否是可下载的普通照片（排除图表/logo 等非照片 png）。"""
    p = str(path or "").strip().lower()
    if not p.endswith(IMAGE_URL_EXTS):
        return False
    return not any(hint in p for hint in _FALSE_IMAGE_HINTS)


def _dataset_meta(channel: str, dataset_id, raw_license, norm, query: str,
                  url: str | None = None) -> dict:
    return {"channel": channel, "dataset_id": str(dataset_id),
            "url": url or "", "license": raw_license, "license_norm": norm,
            "query": str(query)}


def _hf_dataset_license(row: dict):
    """HF 搜索结果的许可：cardData.license / license:* tag / 顶层 license。"""
    card = row.get("cardData")
    if isinstance(card, dict) and card.get("license"):
        return card.get("license")
    for tag in row.get("tags") or ():
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return row.get("license")


def _tree_entries(payload):
    """兼容 HF / GitHub / ModelScope 的文件清单载荷。

    list；{"tree": [...]} / {"entries": [...]}；{"Data": {"Files": [...]}}。
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("tree", "entries", "files", "Files"):
            if isinstance(payload.get(key), list):
                return payload[key]
        for key in ("Data", "data"):
            if isinstance(payload.get(key), dict):
                return _tree_entries(payload[key])
    return None


def search_huggingface_download(keywords, *, limit: int = MAX_PER_CLASS,
                                rate: RateLimiter | None = None,
                                timeout: float = HTTP_TIMEOUT_S,
                                max_datasets: int = 6) -> dict:
    """HF 数据集**下载通道**：搜索 -> tree 文件清单 -> resolve/main 下载图片 URL。

    只接受可再分发许可（normalize_dataset_license）且非 gated 的数据集；
    只挑 .jpg/.jpeg/.png；每个数据集失败只记 n_errors/error，不中断通道。
    """
    t0 = time.perf_counter()
    result = _empty_result("huggingface_download", keywords)
    kws = result["keywords"]
    limit = max(0, int(limit))
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(max_datasets)))
    for kw in kws:
        if len(result["items"]) >= limit:
            break
        url = HUGGINGFACE_URL + "?" + urllib.parse.urlencode(
            {"search": kw, "limit": page, "full": "true"})
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        if not isinstance(data, list):
            result["error"] = _join_error(result["error"], kw + ": unexpected_payload")
            continue
        for row in data:
            if len(result["items"]) >= limit:
                break
            if not isinstance(row, dict) or not row.get("id"):
                continue
            if row.get("gated") not in (None, False, "false", ""):
                result["n_license_skipped"] += 1          # gated 不可公开下载
                continue
            rid = str(row["id"])
            raw_license = _hf_dataset_license(row)
            norm = normalize_dataset_license(raw_license)
            if norm is None:
                result["n_license_skipped"] += 1
                continue
            if rate is not None:
                rate.wait()
            tree_url = HUGGINGFACE_TREE % (urllib.parse.quote(rid, safe="/"), "main")
            tree, terr = _request_json(tree_url, timeout=timeout)
            entries = None if terr else _tree_entries(tree)
            if entries is None:
                result["n_errors"] += 1
                result["error"] = _join_error(result["error"],
                                              rid + ": " + (terr or "unexpected_payload"))
                continue
            result["n_datasets"] += 1
            result["datasets"].append(rid)
            ds_url = "https://huggingface.co/datasets/" + rid
            result["dataset_meta"].append(
                _dataset_meta("huggingface_download", rid, raw_license, norm, kw, ds_url))
            paths = [e.get("path") for e in entries
                     if isinstance(e, dict) and e.get("type") == "file"
                     and _image_path_ok(e.get("path"))]
            if not paths:
                result["n_datasets_no_files"] += 1
                continue
            for path in paths:
                if len(result["items"]) >= limit:
                    break
                image_url = HUGGINGFACE_RESOLVE % (
                    urllib.parse.quote(rid, safe="/"), "main",
                    urllib.parse.quote(str(path), safe="/"))
                result["items"].append({
                    "channel": "huggingface_download", "kind": "image_url",
                    "url": image_url, "source_url": image_url,
                    "license": raw_license, "license_norm": norm,
                    "author": rid.split("/")[0] if "/" in rid else None,
                    "dataset_id": rid, "query": kw, "title": str(path)})
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


def _modelscope_rows(payload):
    """ModelScope 列表载荷的若干已知形状 -> list[dict]（不认识返回 None）。"""
    if not isinstance(payload, dict):
        return None
    data = payload.get("Data") if isinstance(payload.get("Data"), dict) else payload
    if not isinstance(data, dict):
        return None
    for key in ("DatasetList", "Datasets", "datasets", "Items", "List"):
        if isinstance(data.get(key), list):
            return data[key]
    return None


def _modelscope_rid(row: dict) -> str | None:
    path = row.get("Path") or row.get("path")
    if path:
        return str(path).strip("/")
    name = row.get("Name") or row.get("name")
    namespace = row.get("Namespace") or row.get("namespace") or ""
    if not name:
        return None
    return (str(namespace).strip("/") + "/" + str(name)) if namespace else str(name)


def _modelscope_license(row: dict):
    for key in ("License", "license", "LicenseName", "LicenseType"):
        value = row.get(key)
        if value:
            return value
    return None


def search_modelscope(keywords, *, limit: int = MAX_PER_CLASS,
                      rate: RateLimiter | None = None,
                      timeout: float = HTTP_TIMEOUT_S,
                      max_datasets: int = 6) -> dict:
    """ModelScope 镜像通道：元数据优先；只有拿到公开文件清单时才下载图片 URL。"""
    t0 = time.perf_counter()
    result = _empty_result("modelscope", keywords)
    kws = result["keywords"]
    limit = max(0, int(limit))
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(max_datasets)))
    for kw in kws:
        if len(result["items"]) >= limit:
            break
        url = MODELSCOPE_URL + "?" + urllib.parse.urlencode(
            {"Name": kw, "PageNumber": 1, "PageSize": page})
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        rows = _modelscope_rows(data)
        if rows is None:
            result["error"] = _join_error(result["error"], kw + ": unexpected_payload")
            continue
        for row in rows:
            if len(result["items"]) >= limit:
                break
            if not isinstance(row, dict):
                continue
            rid = _modelscope_rid(row)
            if not rid:
                continue
            raw_license = _modelscope_license(row)
            norm = normalize_dataset_license(raw_license)
            if norm is None:
                result["n_license_skipped"] += 1
                continue
            if rate is not None:
                rate.wait()
            tree_url = MODELSCOPE_TREE % urllib.parse.quote(rid, safe="/") \
                + "?" + urllib.parse.urlencode({"Revision": "master"})
            tree, terr = _request_json(tree_url, timeout=timeout)
            entries = None if terr else _tree_entries(tree)
            if entries is None:
                result["n_errors"] += 1
                result["error"] = _join_error(result["error"],
                                              rid + ": " + (terr or "unexpected_payload"))
                continue
            result["n_datasets"] += 1
            result["datasets"].append(rid)
            ds_url = "https://modelscope.cn/datasets/" + rid
            result["dataset_meta"].append(
                _dataset_meta("modelscope", rid, raw_license, norm, kw, ds_url))
            paths = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("Type") or entry.get("type") or "blob").lower() \
                        not in ("blob", "file"):
                    continue
                path = entry.get("Path") or entry.get("path") or entry.get("Name") \
                    or entry.get("name")
                if _image_path_ok(path):
                    paths.append(str(path))
            if not paths:
                result["n_datasets_no_files"] += 1
                continue
            for path in paths:
                if len(result["items"]) >= limit:
                    break
                file_url = MODELSCOPE_FILE % urllib.parse.quote(rid, safe="/") \
                    + "?" + urllib.parse.urlencode({"Revision": "master",
                                                    "FilePath": path})
                result["items"].append({
                    "channel": "modelscope", "kind": "image_url",
                    "url": file_url, "source_url": file_url,
                    "license": raw_license, "license_norm": norm,
                    "author": rid.split("/")[0] if "/" in rid else None,
                    "dataset_id": rid, "query": kw, "title": path})
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


def search_zenodo(keywords, *, limit: int = MAX_PER_CLASS,
                  rate: RateLimiter | None = None,
                  timeout: float = HTTP_TIMEOUT_S,
                  max_datasets: int = 6) -> dict:
    """Zenodo 数据集通道：只下载记录里直接暴露的 .jpg/.jpeg/.png（zip 等不碰）。"""
    t0 = time.perf_counter()
    result = _empty_result("zenodo", keywords)
    kws = result["keywords"]
    limit = max(0, int(limit))
    if not kws:
        result["error"] = "no_keywords"
        return result
    page = max(1, min(20, int(max_datasets)))
    for kw in kws:
        if len(result["items"]) >= limit:
            break
        url = ZENODO_URL + "?" + urllib.parse.urlencode(
            {"q": kw, "type": "dataset", "size": page})
        if rate is not None:
            rate.wait()
        data, err = _request_json(url, timeout=timeout)
        if err:
            result["error"] = _join_error(result["error"], kw + ": " + err)
            continue
        hits = None
        if isinstance(data, dict) and isinstance(data.get("hits"), dict):
            hits = data["hits"].get("hits")
        if not isinstance(hits, list):
            result["error"] = _join_error(result["error"], kw + ": unexpected_payload")
            continue
        for rec in hits:
            if len(result["items"]) >= limit:
                break
            if not isinstance(rec, dict):
                continue
            rid = rec.get("id") or rec.get("conceptrecid")
            md = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
            lic = md.get("license")
            raw_license = lic.get("id") if isinstance(lic, dict) else lic
            norm = normalize_dataset_license(raw_license)
            if norm is None:
                result["n_license_skipped"] += 1
                continue
            result["n_datasets"] += 1
            result["datasets"].append(str(rid))
            ds_url = "https://zenodo.org/records/" + str(rid)
            result["dataset_meta"].append(
                _dataset_meta("zenodo", rid, raw_license, norm, kw, ds_url))
            paths = []
            for item in rec.get("files") or ():
                if not isinstance(item, dict):
                    continue
                key = item.get("key") or item.get("filename")
                if _image_path_ok(key):
                    paths.append((str(key), item.get("links")))
            if not paths:
                result["n_datasets_no_files"] += 1
                continue
            for key, links in paths:
                if len(result["items"]) >= limit:
                    break
                link = (links or {}).get("self") if isinstance(links, dict) else None
                if not link:
                    link = "https://zenodo.org/records/%s/files/%s?download=1" % (
                        rid, urllib.parse.quote(key))
                result["items"].append({
                    "channel": "zenodo", "kind": "image_url",
                    "url": str(link), "source_url": str(link),
                    "license": raw_license, "license_norm": norm,
                    "author": None, "dataset_id": str(rid), "query": kw,
                    "title": key})
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


def _github_relevant(entry: dict, keywords) -> bool:
    """仓库是否与检索关键词沾边（英文主题词 / 仓库名 / 中文子串），避免跨类污染。"""
    text = (str(entry.get("repo") or "") + " "
            + " ".join(str(k) for k in entry.get("match_keywords") or ())).casefold()
    for kw in keywords or ():
        k = str(kw or "").strip().casefold()
        if k and k in text:
            return True
    return False


def search_github(keywords, *, limit: int = MAX_PER_CLASS,
                  rate: RateLimiter | None = None,
                  timeout: float = HTTP_TIMEOUT_S,
                  registry=None) -> dict:
    """GitHub 已知数据集仓库：git tree 推出 raw 图片 URL（许可必须可再分发）。"""
    t0 = time.perf_counter()
    result = _empty_result("github", keywords)
    kws = result["keywords"]
    limit = max(0, int(limit))
    if not kws:
        result["error"] = "no_keywords"
        return result
    entries = list(GITHUB_DATASET_REGISTRY if registry is None else registry)
    for entry in entries:
        if len(result["items"]) >= limit:
            break
        if not isinstance(entry, dict) or not entry.get("repo"):
            continue
        if not _github_relevant(entry, kws):
            continue
        repo = str(entry["repo"])
        if rate is not None:
            rate.wait()
        info, ierr = _request_json(GITHUB_API % repo, timeout=timeout)
        if ierr or not isinstance(info, dict):
            result["n_errors"] += 1
            result["error"] = _join_error(result["error"],
                                          repo + ": " + (ierr or "unexpected_payload"))
            continue
        raw_license = (info.get("license") or {}).get("spdx_id") \
            if isinstance(info.get("license"), dict) else None
        norm = normalize_dataset_license(raw_license)
        if norm is None:
            result["n_license_skipped"] += 1
            continue
        branch = str(info.get("default_branch") or entry.get("branch") or "main")
        if rate is not None:
            rate.wait()
        tree_url = GITHUB_TREE % (repo, urllib.parse.quote(branch, safe=""))
        tree, terr = _request_json(tree_url, timeout=timeout)
        tree_entries = None if terr else _tree_entries(tree)
        if tree_entries is None:
            result["n_errors"] += 1
            result["error"] = _join_error(result["error"],
                                          repo + ": " + (terr or "unexpected_payload"))
            continue
        contains = tuple(str(x).casefold() for x in entry.get("path_contains") or ())
        paths = []
        for item in tree_entries:
            if not isinstance(item, dict) or item.get("type") != "blob":
                continue
            path = str(item.get("path") or "")
            if not _image_path_ok(path):
                continue
            low = path.casefold()
            if contains and not any(c in low for c in contains):
                continue
            paths.append(path)
        result["n_datasets"] += 1
        result["datasets"].append(repo)
        result["dataset_meta"].append(
            _dataset_meta("github", repo, raw_license, norm, " ".join(kws),
                          "https://github.com/" + repo))
        if not paths:
            result["n_datasets_no_files"] += 1
            continue
        for path in sorted(paths):
            if len(result["items"]) >= limit:
                break
            raw_url = GITHUB_RAW % (repo, urllib.parse.quote(branch, safe=""),
                                    urllib.parse.quote(path, safe="/"))
            result["items"].append({
                "channel": "github", "kind": "image_url", "url": raw_url,
                "source_url": raw_url, "license": raw_license,
                "license_norm": norm, "author": repo.split("/")[0],
                "dataset_id": repo, "query": " ".join(kws), "title": path})
    result.update({"n_items": len(result["items"]),
                   "elapsed_s": round(time.perf_counter() - t0, 3)})
    return result


# ---------------------------------------------------------------- 通道调度
_SEARCH_FNS = {
    "huggingface": search_huggingface,
    "huggingface_download": search_huggingface_download,
    "modelscope": search_modelscope,
    "zenodo": search_zenodo,
    "github": search_github,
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
              "n_datasets": 0, "n_datasets_no_files": 0,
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
            ch["n_errors"] += int(found.get("n_errors", 0) or 0)
            ch["n_datasets"] = int(found.get("n_datasets", 0) or 0)
            ch["n_datasets_no_files"] = int(found.get("n_datasets_no_files", 0) or 0)
            # 数据集通道的元数据（dataset id + 许可）也进 result["datasets"] 供审计落库
            for meta in found.get("dataset_meta") or ():
                result["datasets"].append({
                    "channel": channel, "dataset_id": meta.get("dataset_id"),
                    "url": meta.get("url"), "license": meta.get("license"),
                    "license_norm": meta.get("license_norm"),
                    "query": meta.get("query")})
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
