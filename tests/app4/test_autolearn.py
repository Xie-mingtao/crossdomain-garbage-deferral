"""tests/app4/test_autolearn - D1 候选池 + D3 检索/自动标注的单测（全部离线）。

覆盖：触发信号分类（含「slow 不是标签」）、滚动 p50 边界、人工纠错直采、
SQLite 往返/粘滞/统计、许可过滤、通道失败隔离、sha1+平均哈希去重、
HuggingFace metadata-only、taxonomy 映射与共识门边界、fetch_datasets 落库；
2026-10-30 扩容：数据集级许可白名单、HF 下载/ModelScope/Zenodo/GitHub 通道解析、
Path B 新类接受（模型互相一致 + 嵌入簇纯度）、new_classes 共识大类映射、
A/B 统计拆分、每类 60 上限与失败隔离。
HTTP 与 ONNX 全部 monkeypatch，不触网、不加载真实模型。
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path

import pytest
from PIL import Image

from app.autolearn import labeling, retrieval
from app.autolearn.config import DEFAULTS, class_keywords, load_config
from app.autolearn.store import AutoLearnStore
from tools import autolearn_collect as C
from tools import fetch_datasets as F


# ---------------------------------------------------------------- 辅助
def jpg_bytes(color=(200, 60, 60), size=(96, 96), fmt="JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def write_image(path: Path, color=(200, 60, 60), size=(96, 96)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpg_bytes(color, size))
    return path


def pattern_bytes(flip: bool = False, size=(96, 96)) -> bytes:
    """左白右黑（或左右反转）的图案图：平均哈希有区分度，避免纯色图哈希恒为 0。"""
    import numpy as np
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    half = size[0] // 2
    if flip:
        arr[:, half:] = 255
    else:
        arr[:, :half] = 255
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class FakeRunner:
    """替代 labeling.OnnxRunner：返回固定 coarse/fine/embedding 预测。"""

    def __init__(self, coarse="hazardous", conf=0.9, fine="battery", fine_conf=0.9,
                 embedding=None):
        self.coarse = coarse
        self.conf = float(conf)
        self.fine = fine
        self.fine_conf = None if fine_conf is None else float(fine_conf)
        self.embedding = embedding

    def predict(self, image_bytes):                              # noqa: ARG002
        if self.coarse == "__raise__":
            raise RuntimeError("fake onnx failure")
        return {"coarse": self.coarse, "coarse_conf": self.conf,
                "fine": self.fine, "fine_conf": self.fine_conf,
                "embedding": self.embedding}


@pytest.fixture
def fake_models(monkeypatch):
    def install(t1, t2):
        table = {"t1.onnx": t1, "t2.onnx": t2}

        def loader(path, size=224):                             # noqa: ARG001
            return table[Path(str(path)).name]

        monkeypatch.setattr(labeling, "_load_runner", loader)
    return install


@pytest.fixture
def store(tmp_path):
    return AutoLearnStore(tmp_path / "autolearn.db", raw_dir=tmp_path / "raw")


# ================================================================ store
def test_store_roundtrip_and_stats(store, tmp_path):
    r1 = store.add_candidate("a" * 16, "x/1.jpg", triggers=["unknown"],
                             source="classify_event", status="pending")
    assert r1["inserted"] is True and r1["action"] == "inserted"
    store.add_candidate("b" * 16, "x/2.jpg", triggers=["slow"],
                        auto_label=None, source="classify_event", status="pending")
    store.add_candidate("c" * 16, "x/3.jpg", triggers=["human_corrected"],
                        auto_label="battery", label_source="human",
                        source="classify_event", status="accepted")
    store.add_candidate("d" * 16, "x/4.jpg", triggers=["new_class"],
                        auto_label="light", label_source="rejected:low_conf",
                        source="openverse", consensus=0.5, status="rejected")
    assert store.get_candidate("a" * 16)["status"] == "pending"
    assert [c["sha1"] for c in store.list_candidates("accepted")] == ["c" * 16]
    assert store.count_candidates("pending") == 2
    stats = store.stats()
    assert stats["db_path"].endswith("autolearn.db")
    assert stats["total"] == 4
    assert stats["by_status"] == {"pending": 2, "accepted": 1, "rejected": 1}
    assert stats["by_trigger"]["slow"] == 1
    assert stats["accepted_rate"] == pytest.approx(0.25)
    assert stats["by_source"]["classify_event"] == 3
    assert stats["by_label"] == {"human": 1, "consensus": 0, "unlabeled": 2}
    # candidates 的 triggers 以列表形式返回，便于审计
    gaps = store.list_candidates("pending")
    assert gaps[0]["triggers"]
    assert "triggers" in store.get_candidate("b" * 16)


def test_store_merges_triggers_and_accepted_is_sticky(store):
    store.add_candidate("a" * 16, "1.jpg", triggers=["unknown"], status="pending")
    merged = store.add_candidate("a" * 16, "1.jpg", triggers=["slow", "unknown"],
                                 status="pending")
    assert merged["triggers"] == ["unknown", "slow"]
    assert merged["action"] == "updated"
    store.add_candidate("a" * 16, "1.jpg", triggers=["human_corrected"],
                        auto_label="battery", label_source="human",
                        status="accepted")
    # accepted 之后再来 pending/rejected 不得降级
    again = store.add_candidate("a" * 16, "1.jpg", triggers=["escalated"],
                                status="rejected", auto_label="paper",
                                label_source="rejected:models_disagree")
    assert again["status"] == "accepted"
    row = store.get_candidate("a" * 16)
    assert row["auto_label"] == "battery" and row["label_source"] == "human"
    assert "escalated" in row["triggers"]
    # 人工纠错可以把 rejected 升级为 accepted
    store.add_candidate("b" * 16, "2.jpg", triggers=["human_corrected"],
                        status="rejected")
    up = store.add_candidate("b" * 16, "2.jpg", triggers=["human_corrected"],
                             auto_label="metal", label_source="human",
                             status="accepted")
    assert up["status"] == "accepted"


def test_store_validates_input(store):
    with pytest.raises(ValueError):
        store.add_candidate("a" * 16, "x.jpg", triggers=["vibes"])
    with pytest.raises(ValueError):
        store.add_candidate("a" * 16, "x.jpg", status="maybe")
    with pytest.raises(ValueError):
        store.list_candidates(status="maybe")


def test_store_new_classes_fetch_log_and_assets(store):
    nc = store.upsert_new_class("灯管", keywords=["灯管", "fluorescent tube"], n_delta=2)
    assert nc["n"] == 2
    nc = store.upsert_new_class("灯管", keywords=["灯管"], n_delta=3)
    assert nc["n"] == 5
    got = store.get_new_class("灯管")
    assert got["keywords"] == ["灯管"] and got["first_seen"] <= got["last_fetch"]
    fid = store.log_fetch("openverse", "灯管", n_new=2, n_rejected=1)
    assert isinstance(fid, int) and fid > 0
    store.log_fetch("wikimedia", "灯管", error="URLError: blocked")
    assert store.count_fetch_log() == 2
    assert store.count_fetch_log(errors_only=True) == 1
    assert store.list_fetch_log(channel="openverse")[0]["n_rejected"] == 1
    store.record_asset("b" * 16, "raw/灯管/b.jpg", "openverse",
                       source_url="https://example.com/b.jpg", license="cc0",
                       author="Bob", query="灯管")
    store.record_asset("b" * 16, "raw/灯管/b.jpg", "openverse", license="cc0")
    assert store.count_assets() == 1
    asset = store.get_asset("b" * 16)
    assert asset["license"] == "cc0" and asset["author"] == "Bob"
    assert store.list_assets(channel="openverse")[0]["source_url"].endswith("b.jpg")
    assert store.downloads_today() == 1
    stats = store.stats()
    assert stats["new_classes"]["count"] == 1
    assert stats["assets"]["count"] == 1
    assert stats["assets"]["by_license"] == {"cc0": 1}
    assert stats["fetch_log"]["errors"] == 1


# ================================================================ config
def test_config_defaults_merge_and_class_keywords(tmp_path):
    missing = load_config(tmp_path / "nope.yaml")
    assert missing["thresholds"]["conf"] == DEFAULTS["thresholds"]["conf"]
    assert missing["store"]["db_path"] == DEFAULTS["store"]["db_path"]
    p = tmp_path / "al.yaml"
    p.write_text("thresholds:\n  conf: 0.9\nclasses:\n  灯管: [灯管, tube]\n",
                 encoding="utf-8")
    cfg = load_config(p)
    assert cfg["thresholds"]["conf"] == 0.9
    assert cfg["thresholds"]["max_per_class"] == DEFAULTS["thresholds"]["max_per_class"]
    assert class_keywords(cfg, "灯管") == ["灯管", "tube"]
    assert class_keywords(cfg, "陶瓷") == ["陶瓷"]
    p.write_text(":: bad yaml : [\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(p)


# ================================================================ D1 触发
def test_trigger_detection_all_signals():
    det = C.TriggerDetector(window=50, slow_factor=3.0, min_history=3)
    for _ in range(6):
        det._push(100.0)                                    # p50 = 100ms
    assert det.triggers({"decision_state": "unknown"}) == ["unknown"]
    assert det.triggers({"escalated": True}) == ["escalated"]
    assert det.triggers({"tta_agreement": False}) == ["tta_inconsistent"]
    assert det.triggers({"tta_agreement": "false"}) == ["tta_inconsistent"]
    assert det.triggers({"tta_agreement": True}) == []
    assert det.triggers({"elapsed_ms": 301}) == ["slow"]
    assert det.triggers({"human_label": "battery"}) == ["human_corrected"]
    assert det.triggers({"human_label": "  "}) == []
    both = det.triggers({"decision_state": "unknown", "escalated": True,
                         "tta_agreement": 0, "elapsed_ms": 900,
                         "human_label": "metal"})
    assert both == ["unknown", "escalated", "tta_inconsistent", "slow",
                    "human_corrected"]


def test_slow_boundary_uses_rolling_p50():
    det = C.TriggerDetector(window=10, slow_factor=3.0, min_history=4)
    for _ in range(4):
        det._push(100.0)
    assert det.p50 == pytest.approx(100.0)
    assert det.triggers({"elapsed_ms": 300}) == []        # 刚好 3x 不算慢
    assert det.triggers({"elapsed_ms": 300.1}) == ["slow"]
    # 预热不足时不做判定
    cold = C.TriggerDetector(window=10, slow_factor=3.0, min_history=10)
    cold._push(50.0)
    assert cold.triggers({"elapsed_ms": 10_000}) != ["slow"]


def test_slow_event_is_collected_but_never_labelled(store):
    events = []
    for i in range(20):
        events.append({"sha1": "%016x" % i, "image_path": "x/%d.jpg" % i,
                       "decision_state": "accept", "elapsed_ms": 100})
    events.append({"sha1": "f" * 16, "image_path": "x/slow.jpg",
                   "decision_state": "accept", "elapsed_ms": 900})
    summary = C.collect_events(events, store, window=30, slow_factor=3.0,
                               min_history=10)
    assert summary["slow_events"] == 1
    row = store.get_candidate("f" * 16)
    assert row["status"] == "pending"
    assert row["triggers"] == ["slow"]
    assert row["auto_label"] is None and row["label_source"] is None
    # 非慢事件的普通 accept 不入池
    assert summary["inserted"] == 1


def test_human_correction_is_the_only_direct_label(store):
    events = [
        {"sha1": "a" * 16, "image_path": "x/a.jpg", "decision_state": "unknown",
         "human_label": "battery"},
        {"sha1": "b" * 16, "image_path": "x/b.jpg", "decision_state": "unknown",
         "human_label": None},
    ]
    summary = C.collect_events(events, store)
    assert summary["accepted"] == 1 and summary["pending"] == 1
    human = store.get_candidate("a" * 16)
    assert human["status"] == "accepted"
    assert human["auto_label"] == "battery" and human["label_source"] == "human"
    pending = store.get_candidate("b" * 16)
    assert pending["status"] == "pending" and pending["auto_label"] is None


def test_collect_jsonl_file_and_bad_lines(tmp_path, store):
    p = tmp_path / "events.jsonl"
    p.write_text("\n".join([
        json.dumps({"sha1": "a" * 16, "image_path": "x/a.jpg",
                    "decision_state": "unknown"}),
        "not json",
        json.dumps({"image_path": "missing.jpg", "decision_state": "unknown"}),
    ]) + "\n", encoding="utf-8")
    summary = C.collect_events(p, store)
    assert summary["events"] == 2 and summary["bad_lines"] == 1
    assert summary["inserted"] == 1 and summary["missing_sha1"] == 1
    assert store.get_candidate("a" * 16) is not None


# ================================================================ D3 标注
def test_labeling_accepts_at_consensus_boundary(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    fake_models(FakeRunner("hazardous", 0.80, "battery", 0.90),
                FakeRunner("hazardous", 0.80, "battery", 0.90))
    out = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx")
    assert out["accepted"] is True
    assert out["label"] == "battery" and out["label_level"] == "fine"
    assert out["source"] == "consensus:t1+t2:fine"
    assert out["consensus"] == pytest.approx(0.80)


def test_labeling_rejects_below_threshold(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    fake_models(FakeRunner("hazardous", 0.7999, "battery", 0.95),
                FakeRunner("hazardous", 0.95, "battery", 0.95))
    out = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx")
    assert out["accepted"] is False
    assert out["reason"] == "low_conf"
    assert out["source"].startswith("rejected:")
    assert out["label"] == "hazardous"                 # 仅审计用，不会入库为 accepted


def test_labeling_rejects_disagreement_and_query_mismatch(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    fake_models(FakeRunner("hazardous", 0.9), FakeRunner("residual", 0.9))
    assert labeling.auto_label(img, None, "t1.onnx", "t2.onnx")["reason"] == "models_disagree"
    fake_models(FakeRunner("recyclable", 0.9, "paper"), FakeRunner("recyclable", 0.9, "paper"))
    out = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx")
    assert out["accepted"] is False and out["reason"] == "query_mismatch"


def test_labeling_coarse_taxonomy_mapping_for_new_classes(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    fake_models(FakeRunner("hazardous", 0.9, "battery"),
                FakeRunner("hazardous", 0.9, "battery"))
    out = labeling.auto_label(img, "灯管", "t1.onnx", "t2.onnx")
    assert out["accepted"] is True
    assert out["label"] == "hazardous"                 # 只到大类级别（未验证的细类不冒充）
    assert out["label_level"] == "coarse"
    assert out["source"] == "consensus:t1+t2:coarse"
    # 陶瓷 / 大骨头 / 尿不湿 都映射到其他垃圾
    for name in ("陶瓷", "大骨头", "尿不湿"):
        q = labeling.resolve_query(name)
        assert q["coarse"] == "residual", name
    # 泛化词「骨头」同时命中 小骨头(厨余) 与大骨头(其他) -> ambiguous 拒绝
    fake_models(FakeRunner("residual", 0.9), FakeRunner("residual", 0.9))
    amb = labeling.auto_label(img, "骨头", "t1.onnx", "t2.onnx")
    assert amb["accepted"] is False and amb["reason"] == "query_ambiguous"
    assert labeling.resolve_query("不存在的类别")["unmapped"] is True


def test_labeling_fine_mismatch_and_failures(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    fake_models(FakeRunner("hazardous", 0.9, "battery"),
                FakeRunner("hazardous", 0.9, "plastic"))
    out = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx")
    assert out["reason"] == "fine_mismatch" and out["accepted"] is False
    fake_models(FakeRunner("__raise__"), FakeRunner("hazardous", 0.9))
    out = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx")
    assert out["reason"] == "t1_failed" and out["accepted"] is False
    missing = labeling.auto_label(tmp_path / "missing.jpg", "battery",
                                 "t1.onnx", "t2.onnx")
    assert missing["reason"] == "missing_image" and missing["accepted"] is False


def test_resolve_query_normalisation():
    assert labeling.resolve_query("battery")["fine"] == "battery"
    assert labeling.resolve_query("废电池")["fine"] == "battery"
    assert labeling.resolve_query("hazardous")["coarse"] == "hazardous"
    assert labeling.resolve_query("other")["coarse"] == "residual"
    assert labeling.resolve_query("fluorescent tube")["coarse"] == "hazardous"
    assert labeling.resolve_query(None)["unmapped"] is True
    assert labeling.resolve_query("")["unmapped"] is True


# ================================================================ 许可 + 去重
def test_license_normalisation():
    assert retrieval.normalize_license("cc0 1.0") == "cc0"
    assert retrieval.normalize_license("Public domain") == "cc0"
    assert retrieval.normalize_license("CC BY 4.0") == "by"
    assert retrieval.normalize_license("CC BY-SA 4.0") == "by-sa"
    assert retrieval.normalize_license("by-sa") == "by-sa"
    for bad in (None, "", "CC BY-NC 4.0", "by-nd", "GFDL", "unknown"):
        assert retrieval.normalize_license(bad) is None


def test_sha1_and_average_hash_dedupe(tmp_path):
    data = pattern_bytes()
    dest = tmp_path / "raw"
    ded = retrieval.Deduper()
    first = retrieval.save_image_bytes(data, dest, deduper=ded)
    assert first["ok"] is True and Path(first["image_path"]).is_file()
    dup = retrieval.save_image_bytes(data, dest, deduper=ded)
    assert dup["ok"] is False and dup["error"] == "sha1_duplicate"
    with Image.open(io.BytesIO(data)) as im:
        ah = retrieval.average_hash(im)
    with Image.open(io.BytesIO(pattern_bytes(flip=True))) as im:
        other = retrieval.average_hash(im)
    assert ah != other
    ded2 = retrieval.Deduper()
    ded2.add("a" * 16, ah)
    assert ded2.check("b" * 16, ah) == "near_duplicate"
    assert ded2.check("a" * 16, None) == "sha1_duplicate"
    assert ded2.check("c" * 16, other) is None
    assert retrieval._hamming(0b1010, 0b1011) == 1
    # 纯色图平均哈希恒为 0：不做近重复判定（否则所有纯色图都会被判成一张）
    solid = retrieval.Deduper()
    solid.add("a" * 16, 0)
    assert solid.check("b" * 16, 0) is None
    assert solid.check("b" * 16, (1 << 64) - 1) is None


# ================================================================ 通道解析
def test_search_openverse_parses_and_filters_license(monkeypatch):
    payload = {"results": [
        {"url": "https://example.com/a.jpg", "license": "cc0", "creator": "Ann",
         "title": "tube a"},
        {"url": "https://example.com/b.jpg", "license": "by-nc", "creator": "Bob"},
        {"url": "https://example.com/c.jpg"},
    ]}
    monkeypatch.setattr(retrieval, "_urlopen",
                        lambda url, timeout=None: json.dumps(payload).encode())
    res = retrieval.search_openverse(["灯管"], limit=5, rate=None)
    assert res["error"] is None
    assert res["n_items"] == 1
    assert res["n_license_skipped"] == 2
    item = res["items"][0]
    assert item["license_norm"] == "cc0" and item["author"] == "Ann"
    assert item["source_url"] == "https://example.com/a.jpg"


def test_search_wikimedia_parses_extmetadata(monkeypatch):
    def page(title, url, license_name=None, artist=None):
        info = {"url": url}
        if license_name or artist:
            meta = {}
            if license_name:
                meta["LicenseShortName"] = {"value": license_name}
            if artist:
                meta["Artist"] = {"value": artist}
            info["extmetadata"] = meta
        return {"title": title, "imageinfo": [info]}
    payload = {"query": {"pages": [
        page("File:Tube.jpg", "https://upload.wikimedia.org/tube.jpg",
             "CC BY-SA 4.0", "<a href='x'>Alice</a>"),
        page("File:Locked.jpg", "https://upload.wikimedia.org/locked.jpg", "GFDL"),
        page("File:NoLic.jpg", "https://upload.wikimedia.org/nolic.jpg"),
    ]}}
    monkeypatch.setattr(retrieval, "_urlopen",
                        lambda url, timeout=None: json.dumps(payload).encode())
    res = retrieval.search_wikimedia(["fluorescent tube"], limit=5, rate=None)
    assert res["n_items"] == 1 and res["n_license_skipped"] == 2
    item = res["items"][0]
    assert item["license_norm"] == "by-sa"
    assert item["author"] == "Alice"
    assert item["url"] == "https://upload.wikimedia.org/tube.jpg"


def test_search_huggingface_is_metadata_only(monkeypatch):
    calls = []

    def fake(url, timeout=None):
        calls.append(url)
        return json.dumps([{"id": "user/lamp-dataset", "downloads": 12},
                           {"id": "user/waste"}, {"nope": 1}]).encode()

    monkeypatch.setattr(retrieval, "_urlopen", fake)
    res = retrieval.search_huggingface(["灯管"], limit=5, rate=None)
    assert res["error"] is None
    assert res["n_items"] == 2
    assert res["items"][0]["kind"] == "dataset"
    assert res["items"][0]["dataset_id"] == "user/lamp-dataset"
    assert res["datasets"] == ["user/lamp-dataset", "user/waste"]
    assert all("huggingface.co/api/datasets" in u for u in calls)
    # 没有下载动作：只发了 1 次 metadata 请求
    assert len(calls) == 1


def test_retrieval_failure_isolation(monkeypatch):
    def boom(url, timeout=None):
        raise urllib.error.URLError("network blocked")

    monkeypatch.setattr(retrieval, "_urlopen", boom)
    for fn, kw in ((retrieval.search_openverse, "灯管"),
                   (retrieval.search_wikimedia, "灯管"),
                   (retrieval.search_huggingface, "灯管")):
        res = fn([kw], limit=3, rate=None)
        assert res["n_items"] == 0
        assert res["error"] and "URLError" in res["error"]
    # search_channel 不抛；未知通道给出 error
    assert retrieval.search_channel("openverse", ["灯管"])["error"]
    assert "unknown_channel" in retrieval.search_channel("mystery", ["灯管"])["error"]


def test_local_search_matches_folder_and_skips_known(tmp_path, monkeypatch):
    root = tmp_path / "data4raw"
    write_image(root / "battery" / "img1.jpg", (200, 60, 60))
    write_image(root / "battery" / "img2.jpg", (60, 200, 60))
    write_image(root / "paper" / "img3.jpg", (60, 60, 200))
    monkeypatch.setattr(retrieval, "os_walk", lambda r: __import__("os").walk(r))
    known = {retrieval.sha1_file(root / "battery" / "img1.jpg")}
    res = retrieval.search_local(["battery"], root=root, limit=10,
                                 known_sha1=known)
    assert res["error"] is None
    assert res["n_items"] == 1
    assert res["n_skipped_known"] == 1
    assert res["items"][0]["kind"] == "local_path"
    assert retrieval.search_local(["battery"], root=tmp_path / "missing")["error"]


# ================================================================ collect_class
def test_collect_class_downloads_dedupes_and_never_raises(tmp_path, monkeypatch):
    img = jpg_bytes((30, 120, 200))
    payload = {"results": [
        {"url": "https://example.com/a.jpg", "license": "cc0", "creator": "Ann"},
        {"url": "https://example.com/b.jpg", "license": "cc0", "creator": "Bob"},
    ]}

    def fake(url, timeout=None):
        if "api.openverse.org" in url:
            return json.dumps(payload).encode()
        if "example.com" in url:
            return img
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "_urlopen", fake)
    raw = tmp_path / "raw"
    res = retrieval.collect_class("灯管", ["openverse"], ["灯管"], raw_dir=raw,
                                  max_per_class=5, known_sha1=set(),
                                  rate_interval=0.0)
    assert res["n_downloaded"] == 1
    ch = res["channels"][0]
    assert ch["channel"] == "openverse"
    assert ch["n_dup_sha1"] == 1                       # 第二张同字节 -> sha1 去重
    assert len(res["images"]) == 1
    image = res["images"][0]
    assert image["kind"] == "download" and image["license"] == "cc0"
    assert Path(image["image_path"]).is_file()
    assert Path(image["image_path"]).parent.name == "灯管"
    # 第二轮：raw 目录已被预载 -> 不重复下载
    res2 = retrieval.collect_class("灯管", ["openverse"], ["灯管"], raw_dir=raw,
                                   max_per_class=5, known_sha1=set(),
                                   rate_interval=0.0)
    assert res2["n_downloaded"] == 0
    assert res2["channels"][0]["n_dup_sha1"] >= 1


def test_collect_class_channel_crash_is_isolated(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("channel exploded")

    monkeypatch.setattr(retrieval, "search_channel", boom)
    res = retrieval.collect_class("灯管", ["openverse"], ["灯管"],
                                  raw_dir=tmp_path / "raw", rate_interval=0.0)
    assert res["images"] == []
    assert any("crashed" in e for e in res["errors"])


# ================================================================ fetch_datasets
def _fake_collect(local_img, dl_img):
    return {
        "class": "灯管", "keywords": ["灯管"],
        "channels": [
            {"channel": "local", "query": "灯管", "n_items": 1, "n_downloaded": 0,
             "n_dup_sha1": 0, "n_dup_near": 0, "n_license_skipped": 0,
             "n_skipped_known": 0, "n_errors": 0, "error": None,
             "images": [{"sha1": "a" * 16, "image_path": str(local_img),
                         "channel": "local", "kind": "local", "source_url": None,
                         "license": None, "author": None, "query": "灯管",
                         "title": "local.jpg"}]},
            {"channel": "openverse", "query": "灯管", "n_items": 2,
             "n_downloaded": 1, "n_dup_sha1": 1, "n_dup_near": 0,
             "n_license_skipped": 0, "n_skipped_known": 0, "n_errors": 0,
             "error": None,
             "images": [{"sha1": "b" * 16, "image_path": str(dl_img),
                         "channel": "openverse", "kind": "download",
                         "source_url": "https://example.com/b.jpg",
                         "license": "cc0", "author": "Bob", "query": "灯管",
                         "title": "dl.jpg"}]},
        ],
        "images": [], "n_downloaded": 1, "n_local": 1, "capped": False,
        "errors": [],
        "datasets": [{"channel": "huggingface", "dataset_id": "user/waste-ds",
                      "url": "https://huggingface.co/datasets/user/waste-ds",
                      "query": "灯管"}],
    }


def test_fetch_datasets_run_writes_rows(tmp_path, monkeypatch):
    local_img = write_image(tmp_path / "local.jpg", (10, 200, 10))
    dl_img = write_image(tmp_path / "dl.jpg", (200, 10, 10))
    monkeypatch.setattr(F.retrieval, "collect_class",
                        lambda *a, **k: _fake_collect(local_img, dl_img))

    def fake_auto_label(image_path, query_class=None, **kwargs):  # noqa: ARG001
        if str(image_path).endswith("local.jpg"):
            return {"accepted": True, "label": "hazardous",
                    "label_level": "coarse", "source": "consensus:t1+t2:coarse",
                    "consensus": 0.9}
        return {"accepted": False, "label": None, "label_level": None,
                "source": "rejected:low_conf", "consensus": 0.4}

    monkeypatch.setattr(F.labeling, "auto_label", fake_auto_label)
    cfg = load_config(tmp_path / "no-config.yaml")
    db = tmp_path / "al.db"
    raw = tmp_path / "raw"
    summary = F.run(["灯管"], channels=["local", "openverse"], cfg=cfg,
                    db_path=db, raw_dir=raw, splits_csv=tmp_path / "none.csv")
    assert summary["totals"]["inserted"] == 2
    assert summary["totals"]["accepted"] == 1
    assert summary["totals"]["rejected"] == 1
    assert summary["totals"]["downloaded"] == 1
    assert summary["db_rows"]["candidates"] == 2
    assert summary["db_rows"]["assets"] == 1
    assert summary["db_rows"]["fetch_log"] == 2
    assert summary["db_rows"]["new_classes"] == 1
    hf_log = Path(summary["hf_datasets_log"])
    assert hf_log.is_file()
    rows = [json.loads(line) for line in hf_log.read_text(encoding="utf-8").splitlines()]
    assert rows and rows[0]["dataset_id"] == "user/waste-ds"
    st = AutoLearnStore(db)
    accepted = st.list_candidates("accepted")
    assert [c["sha1"] for c in accepted] == ["a" * 16]
    assert accepted[0]["triggers"] == ["new_class"]
    rejected = st.get_candidate("b" * 16)
    assert rejected["status"] == "rejected" and rejected["label_source"] == "rejected:low_conf"
    asset = st.list_assets(channel="openverse")[0]
    assert asset["license"] == "cc0" and asset["author"] == "Bob"
    assert asset["query"] == "灯管" and asset["source_url"].endswith("b.jpg")
    nc = st.get_new_class("灯管")
    assert nc["n"] == 1


def test_fetch_datasets_is_crash_safe_when_channels_fail(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setattr(F.retrieval, "collect_class", boom)
    cfg = load_config(tmp_path / "none.yaml")
    db = tmp_path / "al.db"
    summary = F.run(["灯管"], channels=["openverse", "wikimedia"], cfg=cfg,
                    db_path=db, raw_dir=tmp_path / "raw",
                    splits_csv=tmp_path / "none.csv")
    assert summary["totals"]["inserted"] == 0
    st = AutoLearnStore(db)
    logs = st.list_fetch_log()
    assert len(logs) == 2
    assert all(row["error"] and "collect_crashed" in row["error"] for row in logs)
    assert st.stats()["fetch_log"]["errors"] == 2
    # CLI 入口同样不崩：返回 0
    assert F.main(["--classes", "灯管", "--channels", "openverse",
                   "--db", str(db), "--raw-dir", str(tmp_path / "raw")]) == 0




# ================================================================ 2026-10-30 扩容
def test_dataset_license_normaliser_whitelist():
    """数据集/仓库级许可过滤：只放行可再分发许可。"""
    assert retrieval.normalize_dataset_license("cc0-1.0") == "cc0"
    assert retrieval.normalize_dataset_license("cc-by-4.0") == "by"
    assert retrieval.normalize_dataset_license("cc-by-sa-4.0") == "by-sa"
    assert retrieval.normalize_dataset_license("MIT") == "mit"
    assert retrieval.normalize_dataset_license("Apache-2.0") == "apache-2.0"
    assert retrieval.normalize_dataset_license(["cc-by-nc-4.0", "cc-by-4.0"]) == "by"
    for bad in (None, "", "cc-by-nc-4.0", "cc-by-nd-4.0", "gpl-3.0", "openrail",
                "unknown", "other", "agpl-3.0"):
        assert retrieval.normalize_dataset_license(bad) is None, bad


def test_config_has_english_synonyms_and_new_channels():
    """配置里必须有英文同义词与新通道开关（否则英文语料检索不到新类）。"""
    from pathlib import Path as _P
    cfg = load_config(_P("configs/autolearn.yaml"))
    for name, must in (("灯管", "fluorescent tube"), ("陶瓷", "porcelain shard"),
                       ("大骨头", "animal bone"), ("尿不湿", "disposable diaper")):
        kws = [k.lower() for k in class_keywords(cfg, name)]
        assert must in kws, (name, kws)
    for channel in ("huggingface_download", "modelscope", "zenodo", "github"):
        assert cfg["channels"][channel] is True
    assert cfg["thresholds"]["max_per_class"] == 120
    assert cfg["thresholds"]["daily_download_cap"] == 600
    assert float(cfg["thresholds"]["purity_min"]) > 0


def test_search_huggingface_download_parses_tree_and_licence(monkeypatch):
    """HF 下载通道：搜索 -> tree 清单 -> resolve/main；nc/gated 跳过，非 jpg 跳过。"""
    calls = []

    def fake(url, timeout=None):                                 # noqa: ARG001
        calls.append(url)
        if "/api/datasets?" in url:
            return json.dumps([
                {"id": "org/lamp-ds", "cardData": {"license": "cc-by-4.0"},
                 "gated": False},
                {"id": "org/nc-ds", "cardData": {"license": "cc-by-nc-4.0"}},
                {"id": "org/gated-ds", "cardData": {"license": "mit"},
                 "gated": "manual"},
            ]).encode()
        if "/api/datasets/org/lamp-ds/tree/main" in url:
            return json.dumps([
                {"type": "file", "path": "data/a.jpg"},
                {"type": "file", "path": "data/b.jpeg"},
                {"type": "file", "path": "data/confusion_matrix.png"},
                {"type": "file", "path": "data/notes.txt"},
            ]).encode()
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "_urlopen", fake)
    res = retrieval.search_huggingface_download(["lamp"], limit=5)
    assert res["error"] is None
    assert res["n_items"] == 2
    assert res["n_license_skipped"] == 2          # nc + gated
    assert res["n_datasets"] == 1
    urls = [i["url"] for i in res["items"]]
    assert urls[0] == ("https://huggingface.co/datasets/org/lamp-ds/resolve/main/"
                       "data/a.jpg")
    assert res["items"][0]["license_norm"] == "by"
    assert res["items"][0]["dataset_id"] == "org/lamp-ds"
    assert res["dataset_meta"][0]["dataset_id"] == "org/lamp-ds"
    # 每个 kw 只发 1 次搜索 + 1 次 tree
    assert len([u for u in calls if "/tree/" in u]) == 1


def test_search_zenodo_parses_images_and_licence_filter(monkeypatch):
    payload = {"hits": {"hits": [
        {"id": 11, "metadata": {"license": {"id": "cc-by-4.0"}},
         "files": [{"key": "raw/a.jpg",
                    "links": {"self": "https://zenodo.org/api/records/11/files/a.jpg/content"}},
                   {"key": "data.zip"}]},
        {"id": 12, "metadata": {"license": {"id": "cc-by-nc-4.0"}},
         "files": [{"key": "raw/b.jpg", "links": {"self": "https://x/b.jpg"}}]},
    ]}}
    monkeypatch.setattr(retrieval, "_urlopen",
                        lambda url, timeout=None: json.dumps(payload).encode())
    res = retrieval.search_zenodo(["trash"], limit=5)
    assert res["error"] is None
    assert res["n_items"] == 1 and res["n_license_skipped"] == 1
    assert res["items"][0]["license_norm"] == "by"
    assert res["items"][0]["url"].endswith("/11/files/a.jpg/content")
    assert res["items"][0]["dataset_id"] == "11"


def test_search_modelscope_metadata_then_optional_file_list(monkeypatch):
    """ModelScope：元数据优先；有公开文件清单才产出下载 URL；许可过滤。"""

    def fake(url, timeout=None):                                 # noqa: ARG001
        if "/api/v1/datasets?" in url:
            return json.dumps({"Data": {"DatasetList": [
                {"Name": "garbage-ds", "Namespace": "org",
                 "License": "Apache License 2.0", "Path": "org/garbage-ds"},
                {"Name": "nc-ds", "Namespace": "org",
                 "License": "CC-BY-NC-4.0", "Path": "org/nc-ds"},
            ]}}).encode()
        if "/api/v1/datasets/org/garbage-ds/repo/tree" in url:
            return json.dumps({"Data": {"Files": [
                {"Path": "img/1.jpg", "Type": "blob"},
                {"Path": "img/2.png", "Type": "blob"},
                {"Path": "readme.md", "Type": "blob"},
            ]}}).encode()
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "_urlopen", fake)
    res = retrieval.search_modelscope(["garbage"], limit=5)
    assert res["error"] is None
    assert res["n_items"] == 2
    assert res["n_license_skipped"] == 1
    item = res["items"][0]
    assert item["license_norm"] == "apache-2.0"
    assert "/api/v1/datasets/org/garbage-ds/repo?" in item["url"]
    assert "FilePath=img%2F1.jpg" in item["url"]
    assert item["dataset_id"] == "org/garbage-ds"


def test_search_modelscope_no_public_file_list_yields_nothing(monkeypatch):
    """元数据认得、但文件清单不可解析（或接口报错）时只记错误，不产生下载。"""

    def fake(url, timeout=None):                                 # noqa: ARG001
        if "/api/v1/datasets?" in url:
            return json.dumps({"Data": {"DatasetList": [
                {"Name": "garbage-ds", "Namespace": "org",
                 "License": "Apache License 2.0", "Path": "org/garbage-ds"}]}}).encode()
        if "/repo/tree" in url:
            return b"<html>500</html>"                          # 非 JSON -> json_error
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "_urlopen", fake)
    res = retrieval.search_modelscope(["garbage"], limit=5)
    assert res["n_items"] == 0
    assert res["n_datasets"] == 0 and res["n_datasets_no_files"] == 0
    assert res["n_errors"] == 1 and "json_error" in (res["error"] or "")


def test_search_github_derives_raw_urls_and_licence_gate(monkeypatch):
    registry = (
        {"repo": "demo/aquatrash", "path_contains": ("images/",),
         "match_keywords": ("trash", "garbage")},
        {"repo": "demo/no-licence", "path_contains": (), "match_keywords": ("trash",)},
    )

    def fake(url, timeout=None):                                 # noqa: ARG001
        if "/git/trees/" in url:
            return json.dumps({"tree": [
                {"type": "blob", "path": "images/1.jpg"},
                {"type": "blob", "path": "images/2.JPG"},
                {"type": "blob", "path": "images/confusion_matrix.png"},
                {"type": "blob", "path": "README.md"},
            ]}).encode()
        if url.endswith("/demo/aquatrash"):
            return json.dumps({"license": {"spdx_id": "MIT"},
                               "default_branch": "main"}).encode()
        if url.endswith("/demo/no-licence"):
            return json.dumps({"license": None, "default_branch": "main"}).encode()
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "GITHUB_DATASET_REGISTRY", registry)
    monkeypatch.setattr(retrieval, "_urlopen", fake)
    res = retrieval.search_github(["trash"], limit=5)
    assert res["error"] is None
    assert res["n_items"] == 2                      # confusion_matrix.png 被排除
    assert res["n_license_skipped"] == 1            # 无许可仓库被跳过
    assert res["items"][0]["url"] == ("https://raw.githubusercontent.com/demo/"
                                      "aquatrash/main/images/1.jpg")
    assert res["items"][0]["license_norm"] == "mit"
    # 与关键词无关（如 lamp）时不应下载任何仓库图片（避免跨类污染）
    monkeypatch.setattr(retrieval, "_urlopen",
                        lambda url, timeout=None: (_ for _ in ()).throw(
                            AssertionError("should not call " + url)))
    assert retrieval.search_github(["lamp"], limit=5)["n_items"] == 0


def test_new_dataset_channels_failure_isolation(monkeypatch):
    def boom(url, timeout=None):                                 # noqa: ARG001
        raise urllib.error.URLError("network blocked")

    monkeypatch.setattr(retrieval, "_urlopen", boom)
    for fn in (retrieval.search_huggingface_download, retrieval.search_modelscope,
               retrieval.search_zenodo):
        res = fn(["灯管"], limit=3)
        assert res["n_items"] == 0
        assert res["error"] and "URLError" in res["error"]
    # GitHub 通道没有网络时同样只记 error
    res = retrieval.search_github(["trash"], limit=3)
    assert res["n_items"] == 0 and res["error"] and "URLError" in res["error"]


def test_path_b_accepts_new_class_with_embedding_purity(tmp_path, fake_models):
    img = write_image(tmp_path / "a.jpg")
    emb = [1.0, 0.0, 0.0, 0.0]
    # 陶瓷 在开放词表里映射 residual；两个模型都判 recyclable -> Path A 不成立，
    # 但模型彼此一致 -> 走 Path B（新类只要求模型互相一致，不强制 query 映射）
    fake_models(FakeRunner("recyclable", 0.9, embedding=emb),
                FakeRunner("recyclable", 0.9, embedding=emb))

    def purity(value, n_refs):
        return lambda q, e: {"purity": value, "n_refs": n_refs}   # noqa: ARG005

    # bootstrap：该新类还没有参考嵌入 -> 接受并标记 B
    out = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                              purity_fn=purity(None, 0))
    assert out["accepted"] is True and out["accept_path"] == "B"
    assert out["label"] == "recyclable" and out["label_level"] == "coarse"
    assert out["source"] == "consensus:path_b:t1+t2"
    assert out["reason"] == "consensus_path_b_bootstrap"
    assert out["query_taxonomy"] is False and out["n_refs"] == 0
    assert out["embedding"] and abs(sum(v * v for v in out["embedding"]) - 1.0) < 1e-6

    # 有参考且纯度达标 -> 接受
    ok = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                             purity_fn=purity(0.55, 3))
    assert ok["accepted"] is True and ok["purity"] == pytest.approx(0.55)
    assert ok["n_refs"] == 3

    # 纯度不足 -> 拒绝（安全阀）
    low = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                              purity_fn=purity(0.01, 3))
    assert low["accepted"] is True and low["reason"] == "consensus_path_b_bootstrap"

    # 没有纯度函数 -> 绝不盲收
    miss = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx")
    assert miss["accepted"] is False and miss["reason"] == "purity_unavailable"

    # 模型彼此不一致 / 置信不足 -> 拒绝
    fake_models(FakeRunner("recyclable", 0.9, embedding=emb),
                FakeRunner("kitchen", 0.9, embedding=emb))
    bad = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                              purity_fn=purity(0.9, 2))
    assert bad["reason"] == "models_disagree"
    fake_models(FakeRunner("recyclable", 0.50, embedding=emb),
                FakeRunner("recyclable", 0.90, embedding=emb))
    weak = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                               purity_fn=purity(0.9, 2))
    assert weak["reason"] == "low_conf_b"
    # 模型没有 embedding -> Path B 拒绝
    fake_models(FakeRunner("recyclable", 0.9), FakeRunner("recyclable", 0.9))
    no_emb = labeling.auto_label(img, "陶瓷", "t1.onnx", "t2.onnx",
                                 purity_fn=purity(0.9, 2))
    assert no_emb["reason"] == "embedding_unavailable"

    # taxonomy 类别不走 Path B（battery 与模型一致的 recyclable -> query_mismatch）
    fake_models(FakeRunner("recyclable", 0.9, embedding=emb),
                FakeRunner("recyclable", 0.9, embedding=emb))
    tax = labeling.auto_label(img, "battery", "t1.onnx", "t2.onnx",
                              purity_fn=purity(0.9, 2))
    assert tax["accepted"] is False and tax["reason"] == "query_mismatch"
    assert tax["query_taxonomy"] is True


def test_store_consensus_coarse_mapping_and_embeddings(store):
    nc = store.upsert_new_class("灯管", keywords=["灯管", "fluorescent tube"],
                                n_delta=2, coarse="hazardous")
    assert nc["coarse"] == "hazardous"
    nc = store.upsert_new_class("灯管", n_delta=1)          # 不给 coarse -> 保留旧映射
    assert int(nc["n"]) == 3 and nc["coarse"] == "hazardous"
    got = store.get_new_class("灯管")
    assert got["coarse"] == "hazardous"
    assert got["keywords"] == ["灯管", "fluorescent tube"]

    rec = store.add_class_embedding("a" * 16, "灯管", [0.6, 0.8, 0.0])
    assert rec["recorded"] is True and rec["dim"] == 3
    again = store.add_class_embedding("a" * 16, "灯管", [1.0, 0.0, 0.0])
    assert again["recorded"] is False                      # sha1 幂等
    assert store.count_class_embeddings("灯管") == 1
    vec = store.list_class_embeddings("灯管")[0]
    assert vec == pytest.approx([0.6, 0.8, 0.0], abs=1e-5)
    assert store.list_class_embeddings("陶瓷") == []

    store.add_candidate("c" * 16, "x/1.jpg", triggers=["new_class"],
                        auto_label="hazardous",
                        label_source="consensus:t1+t2:coarse", status="accepted")
    store.add_candidate("d" * 16, "x/2.jpg", triggers=["new_class"],
                        auto_label="residual",
                        label_source="consensus:path_b:t1+t2", status="accepted")
    store.add_candidate("e" * 16, "x/3.jpg", triggers=["new_class"],
                        auto_label="residual",
                        label_source="rejected:low_conf", status="rejected")
    stats = store.stats()
    assert stats["by_accept_path"] == {"A": 1, "B": 1, "rejected": 1, "other": 0}
    assert stats["class_embeddings"]["count"] == 1


def test_fetch_datasets_reports_a_b_paths_and_coarse_mapping(tmp_path, monkeypatch):
    img_a = write_image(tmp_path / "a.jpg", (10, 200, 10))
    img_b = write_image(tmp_path / "b.jpg", (200, 10, 10))

    def fake_collect(*args, **kwargs):                          # noqa: ARG001
        return {
            "class": "灯管", "keywords": ["灯管"],
            "channels": [
                {"channel": "openverse", "query": "灯管", "n_items": 1,
                 "n_downloaded": 1, "n_dup_sha1": 0, "n_dup_near": 0,
                 "n_license_skipped": 0, "n_skipped_known": 0, "n_errors": 0,
                 "n_datasets": 0, "n_datasets_no_files": 0, "error": None,
                 "images": [{"sha1": "a" * 16, "image_path": str(img_a),
                             "channel": "openverse", "kind": "download",
                             "source_url": "https://example.com/a.jpg",
                             "license": "cc0", "author": "Ann", "query": "灯管"}]},
                {"channel": "huggingface_download", "query": "灯管", "n_items": 1,
                 "n_downloaded": 1, "n_dup_sha1": 0, "n_dup_near": 0,
                 "n_license_skipped": 0, "n_skipped_known": 0, "n_errors": 0,
                 "n_datasets": 1, "n_datasets_no_files": 0, "error": None,
                 "images": [{"sha1": "b" * 16, "image_path": str(img_b),
                             "channel": "huggingface_download", "kind": "download",
                             "source_url": "https://huggingface.co/x/b.jpg",
                             "license": "by", "author": "org", "query": "灯管"}]},
            ],
            "images": [], "n_downloaded": 2, "n_local": 0, "capped": False,
            "errors": [], "datasets": [],
        }

    def fake_auto_label(image_path, query_class=None, **kwargs):  # noqa: ARG001
        if str(image_path).endswith("a.jpg"):
            return {"accepted": True, "label": "hazardous",
                    "label_level": "coarse", "source": "consensus:t1+t2:coarse",
                    "accept_path": "A", "query_taxonomy": False,
                    "consensus": 0.9, "embedding": None}
        return {"accepted": True, "label": "hazardous", "label_level": "coarse",
                "source": "consensus:path_b:t1+t2", "accept_path": "B",
                "query_taxonomy": False, "consensus": 0.85,
                "embedding": [1.0, 0.0, 0.0]}

    monkeypatch.setattr(F.retrieval, "collect_class", fake_collect)
    monkeypatch.setattr(F.labeling, "auto_label", fake_auto_label)
    cfg = load_config(tmp_path / "no-config.yaml")
    db = tmp_path / "al.db"
    summary = F.run(["灯管"], channels=["openverse", "huggingface_download"],
                    cfg=cfg, db_path=db, raw_dir=tmp_path / "raw",
                    splits_csv=tmp_path / "none.csv")
    assert summary["totals"]["accepted"] == 2
    assert summary["totals"]["accepted_a"] == 1
    assert summary["totals"]["accepted_b"] == 1
    assert summary["classes"]["灯管"]["accepted_a"] == 1
    assert summary["classes"]["灯管"]["accepted_b"] == 1
    assert summary["classes"]["灯管"]["channels"]["openverse"]["accepted_a"] == 1
    assert summary["classes"]["灯管"]["channels"][
        "huggingface_download"]["accepted_b"] == 1
    assert summary["db_rows"]["accepted_a"] == 1
    assert summary["db_rows"]["accepted_b"] == 1
    assert summary["accept_paths"] == {"A": 1, "B": 1, "rejected": 0, "other": 0}
    st = AutoLearnStore(db)
    nc = st.get_new_class("灯管")
    assert int(nc["n"]) == 2 and nc["coarse"] == "hazardous"
    assert st.count_class_embeddings("灯管") == 1        # 仅 B 路径带 embedding


def test_collect_class_enforces_per_class_cap(tmp_path, monkeypatch):
    def fake_urlopen(url, timeout=None):                        # noqa: ARG001
        if "api.openverse.org" in url:
            rows = [{"url": "https://example.com/%d.jpg" % i, "license": "cc0"}
                    for i in range(10)]
            return json.dumps({"results": rows}).encode()
        if "example.com" in url:
            idx = int(url.rsplit("/", 1)[1].split(".")[0])
            return jpg_bytes(((idx * 25) % 255, (idx * 50) % 255, 90),
                             size=(96, 96))
        raise AssertionError("unexpected url " + url)

    monkeypatch.setattr(retrieval, "_urlopen", fake_urlopen)
    raw = tmp_path / "raw"
    res = retrieval.collect_class("灯管", ["openverse"], ["灯管"], raw_dir=raw,
                                  max_per_class=3, known_sha1=set(),
                                  rate_interval=0.0)
    assert res["n_downloaded"] == 3
    assert res["channels"][0]["n_items"] == 3          # 检索阶段就按上限截断
    assert len(list((raw / "灯管").iterdir())) == 3

    # 通道无视 limit 返回更多 URL 时，下载阶段必须截断并标记 capped
    def fake_search_channel(channel, keywords, *, limit=20, limiter=None,
                            timeout=20.0):                 # noqa: ARG001
        items = [{"channel": channel, "kind": "image_url",
                  "url": "https://example.com/%d.jpg" % i, "source_url": None,
                  "license": "cc0", "license_norm": "cc0", "author": None,
                  "query": "灯管", "title": "x"} for i in range(10)]
        return {"channel": channel, "query": "x", "keywords": list(keywords),
                "items": items, "n_items": len(items), "datasets": [],
                "dataset_meta": [], "n_datasets": 0, "n_datasets_no_files": 0,
                "n_license_skipped": 0, "n_skipped_known": 0, "n_errors": 0,
                "error": None, "elapsed_s": 0.0}

    monkeypatch.setattr(retrieval, "search_channel", fake_search_channel)
    res2 = retrieval.collect_class("灯管", ["openverse"], ["灯管"],
                                   raw_dir=tmp_path / "raw2", max_per_class=3,
                                   known_sha1=set(), rate_interval=0.0)
    assert res2["n_downloaded"] == 3 and res2["capped"] is True
    # 日预算更小时取更小值
    res3 = retrieval.collect_class("陶瓷", ["openverse"], ["陶瓷"],
                                   raw_dir=tmp_path / "raw3", max_per_class=10,
                                   daily_budget=2, known_sha1=set(),
                                   rate_interval=0.0)
    assert res3["n_downloaded"] == 2 and res3["capped"] is True


def test_fetch_datasets_parses_channels():
    cfg = load_config(None)
    assert F._parse_channels(cfg, "all") == list(retrieval.CHANNELS)
    assert F._parse_channels(cfg, "local, huggingface") == ["local", "huggingface"]
    with pytest.raises(ValueError):
        F._parse_channels(cfg, "local,telepathy")
