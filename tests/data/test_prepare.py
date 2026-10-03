"""M01 单测：data.prepare 的类别对齐、划分、产物与异常检测。

用合成目录树（tmp_path）跑通，不依赖真实数据集下载。
"""

from __future__ import annotations

import csv
import json
import zlib

import numpy as np
import pytest

from data.prepare import (
    CLASS_ID,
    CLASS_NAMES,
    EXCLUDED_CLASSES,
    SPLIT_NAMES,
    prepare,
    resolve_class,
    normalize_class,
)

# 与 docs\16 基准一致的迷你规模（按比例缩放到每类 4 张）
TRASHNET_DIRS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
REALWASTE_DIRS = ["Cardboard", "Glass", "Metal", "Paper", "Plastic",
                  "Miscellaneous Trash", "Food Organics", "Vegetation", "Textile Trash"]
PER_CLASS = 4


def _make_png(path, w=8, h=6, color=None):
    """写一张 PNG。

    颜色默认由**文件名**派生：若所有夹具图字节相同，`detect_duplicate_content()`
    会把整个夹具报成"内容重复"（假阳性），掩盖真实的重复检测行为。
    """
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    if color is None:
        c = zlib.crc32(path.name.encode("utf-8"))
        color = (c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF)
    Image.new("RGB", (w, h), color).save(path)


@pytest.fixture()
def tree(tmp_path):
    """搭一个符合契约 §1.1 的合成 data/raw 目录树。"""
    raw = tmp_path / "raw"
    for cls in TRASHNET_DIRS:
        for i in range(PER_CLASS):
            _make_png(raw / "trashnet" / cls / f"t_{cls}_{i}.png")
    for cls in REALWASTE_DIRS:
        for i in range(PER_CLASS):
            _make_png(raw / "realwaste" / cls / f"r_{cls}_{i}.png")
    return raw


class TestClassMapping:
    def test_normalize(self):
        assert normalize_class("  Miscellaneous_Trash ") == "miscellaneous trash"
        assert normalize_class("Food-Organics") == "food organics"

    def test_trashnet_resolution(self):
        for name in TRASHNET_DIRS:
            assert resolve_class("trashnet", name) == CLASS_ID[name]

    def test_realwaste_case_insensitive_and_alias(self):
        assert resolve_class("realwaste", "Cardboard") == CLASS_ID["cardboard"]
        assert resolve_class("realwaste", "Miscellaneous Trash") == CLASS_ID["trash"]
        # OOD 三类必须解析为 None
        for cls in ("Food Organics", "Vegetation", "Textile Trash"):
            assert resolve_class("realwaste", cls) is None

    def test_unknown_class_returns_none(self):
        assert resolve_class("realwaste", "Batteries") is None
        assert resolve_class("trashnet", "Batteries") is None


class TestPrepare:
    def test_counts_and_splits(self, tree, tmp_path):
        out = tmp_path / "splits"
        res = prepare(tree, out, split_seed=0, created_at="2026-10-02T00:00:00Z")

        assert res.counts_by_dataset["trashnet"] == len(TRASHNET_DIRS) * PER_CLASS
        assert res.counts_by_dataset["realwaste"] == (6 + 3) * PER_CLASS   # 含 OOD 三类
        # 被排除的三类各 4 张（它们仍作为 OOD 样本进入 samples.csv）
        ex = res.excluded["realwaste"]
        assert sum(ex.values()) == 3 * PER_CLASS
        assert all(any(normalize_class(k) == c for c in EXCLUDED_CLASSES) for k in ex)

        # 六个 split 齐备且非空（OOD 必须有样本，否则样例级 OOD 评测无数据）
        for name in SPLIT_NAMES:
            assert res.counts_by_split.get(name, 0) > 0, f"{name} 为空"

        # 计入 split 的样本 + 目标域未使用样本 == 全部样本（含 OOD）
        assert (sum(res.counts_by_split.values()) + res.unused_realwaste
                == sum(res.counts_by_dataset.values()))

        assert res.counts_by_split.get("src_train", 0) > 0

        # OOD 样本数 == 被排除类总数
        assert res.counts_by_split["ood_test"] == sum(res.excluded["realwaste"].values())

    def test_split_ratios_approximate_declared(self, tree, tmp_path):
        """划分比例必须接近声明值（小 n 下允许各段 ±1 个样本的舍入偏差）。

        这条是回归保护：曾出现过"round(val)+round(test) 取余"导致
        24 个源域样本里训练集只剩 3 个的缺陷。
        """
        res = prepare(tree, tmp_path / "out", dry_run=True)
        n_src = res.counts_by_dataset["trashnet"]
        assert res.counts_by_split["src_train"] == pytest.approx(0.70 * n_src, abs=2)
        assert res.counts_by_split["src_val"] == pytest.approx(0.15 * n_src, abs=2)
        assert res.counts_by_split["src_test"] == pytest.approx(0.15 * n_src, abs=2)

        # 目标域：val = 20%，test = 20%，其余 60% 未使用（目标域不训练）
        n_tgt = (res.counts_by_dataset["realwaste"]
                 - sum(res.excluded["realwaste"].values()))
        assert res.counts_by_split["tgt_val"] == pytest.approx(0.20 * n_tgt, abs=2)
        assert res.counts_by_split["tgt_test"] == pytest.approx(0.20 * n_tgt, abs=2)
        assert res.unused_realwaste == pytest.approx(0.60 * n_tgt, abs=2)

    def test_target_domain_never_enters_train(self, tree, tmp_path):
        """目标域样本绝不能落在 src_train（本课题主实验是 TrashNet -> RealWaste 定向迁移）。"""
        res = prepare(tree, tmp_path / "out", dry_run=True)
        bad = [s.sample_id for s in res.samples
               if s.dataset_tag == "realwaste" and s.split_name == "src_train"]
        assert bad == [], f"目标域样本进了训练集: {bad[:5]}"

    def test_trashnet_never_enters_target_splits(self, tree, tmp_path):
        res = prepare(tree, tmp_path / "out", dry_run=True)
        bad = [s.sample_id for s in res.samples
               if s.dataset_tag == "trashnet" and s.split_name in ("tgt_val", "tgt_test", "ood_test")]
        assert bad == [], f"源域样本进了目标域划分: {bad[:5]}"

    def test_unused_realwaste_is_reported(self, tree, tmp_path):
        """目标域按 0.60/0.20 划分后必有剩余样本，且必须如实报告。"""
        res = prepare(tree, tmp_path / "out", created_at="X")
        n_real = res.counts_by_dataset["realwaste"] - sum(res.excluded["realwaste"].values())
        assert res.unused_realwaste == n_real - res.counts_by_split["tgt_val"] - res.counts_by_split["tgt_test"]
        assert res.unused_realwaste > 0

    def test_artifacts_written(self, tree, tmp_path):
        out = tmp_path / "splits"
        prepare(tree, out, created_at="2026-10-02T00:00:00Z")
        for name in ("samples.csv", "split_manifest.json", "mapping_report.md"):
            assert (out / name).exists(), f"缺少产物 {name}"

    def test_samples_csv_columns_and_order(self, tree, tmp_path):
        out = tmp_path / "splits"
        prepare(tree, out, created_at="2026-10-02T00:00:00Z")
        with open(out / "samples.csv", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
            fh.seek(0)
            header = next(csv.reader(fh))
        assert header == ["sample_id", "dataset_tag", "rel_path", "class_id", "orig_class",
                          "split_name", "file_sha1", "width", "height"]
        # 6 类 × 4（trashnet）+ 6 类 × 4 中划入 val/test 的部分 + 3 个 OOD 类 × 4
        # 目标域有 20% 样本不写入 CSV，故总数介于两者之间
        n_trash = len(TRASHNET_DIRS) * PER_CLASS
        n_ood = 3 * PER_CLASS
        assert n_trash + n_ood < len(rows) <= n_trash + 6 * PER_CLASS + n_ood

        # 契约 §1.2 的等价规则：class_id == -1 ⟺ split_name == "ood_test"
        for r in rows:
            assert (int(r["class_id"]) == -1) == (r["split_name"] == "ood_test"), r
        assert all(r["split_name"] in SPLIT_NAMES for r in rows)
        # 划分名按 SPLIT_NAMES 顺序分块（便于人工核对）
        order = [SPLIT_NAMES.index(r["split_name"]) for r in rows]
        assert order == sorted(order)
        # 尺寸信息被真实读出；OOD 类同样读取
        assert all(int(r["width"]) == 8 and int(r["height"]) == 6 for r in rows)
        # sample_id 全局唯一
        ids = [r["sample_id"] for r in rows]
        assert len(ids) == len(set(ids))

    def test_manifest_fields(self, tree, tmp_path):
        out = tmp_path / "splits"
        prepare(tree, out, created_at="2026-10-02T00:00:00Z")
        m = json.loads((out / "split_manifest.json").read_text(encoding="utf-8"))
        assert m["schema_version"] == "1.0.0"
        assert m["split_seed"] == 0
        assert m["split_ratios"]["trashnet"]["train"] == 0.70
        assert m["split_ratios"]["realwaste"]["train"] == 0.0
        assert len(m["samples_csv_sha1"]) == 40
        assert set(m["counts"]["by_split"]) <= set(SPLIT_NAMES)
        assert "excluded_classes" in m["counts"]

    def test_determinism_same_seed(self, tree, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        prepare(tree, a, split_seed=0, created_at="2026-10-02T00:00:00Z")
        prepare(tree, b, split_seed=0, created_at="2026-10-02T00:00:00Z")
        assert (a / "samples.csv").read_bytes() == (b / "samples.csv").read_bytes()

    def test_different_seed_changes_partition(self, tree, tmp_path):
        """换种子后：trashnet 的划分改变；realwaste 因有 20% 未使用，成员集合也会变化。"""
        a, b = tmp_path / "a", tmp_path / "b"
        prepare(tree, a, split_seed=0, created_at="X")
        prepare(tree, b, split_seed=1, created_at="X")
        ra = {r["sample_id"]: r["split_name"] for r in
              csv.DictReader(open(a / "samples.csv", encoding="utf-8"))}
        rb = {r["sample_id"]: r["split_name"] for r in
              csv.DictReader(open(b / "samples.csv", encoding="utf-8"))}

        # trashnet 成员固定，只有归属变化
        ta = {k: v for k, v in ra.items() if k.startswith("trashnet/")}
        tb = {k: v for k, v in rb.items() if k.startswith("trashnet/")}
        assert set(ta) == set(tb)
        assert ta != tb

        # realwaste：进入 val/test 的成员集合本身会变化（20% 未使用）
        wa = {k: v for k, v in ra.items() if k.startswith("realwaste/")}
        wb = {k: v for k, v in rb.items() if k.startswith("realwaste/")}
        assert wa != wb
        # 但每个数据集每个 split 的规模应当一致（比例固定）
        from collections import Counter
        assert sorted(Counter(ta.values()).values()) == sorted(Counter(tb.values()).values())

    def test_raw_tree_is_read_only(self, tree, tmp_path):
        before = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*"))
        prepare(tree, tmp_path / "splits", created_at="X")
        after = sorted(p.relative_to(tree).as_posix() for p in tree.rglob("*"))
        assert before == after, "prepare 不得修改 data/raw"

    def test_dry_run_writes_nothing(self, tree, tmp_path):
        out = tmp_path / "splits"
        res = prepare(tree, out, dry_run=True)
        assert res.counts_by_split
        assert not out.exists()

    def test_ood_only_dataset_still_produces_ood_split(self, tmp_path):
        """RealWaste 只有 OOD 三类时：不得崩，且 ood_test 必须有样本。

        这是"目标域完全没有可用 6 类样本"的退化情形；正常数据下不会出现，
        但必须保证行为可预期（不静默产出空 OOD）。
        """
        raw = tmp_path / "raw"
        for cls in TRASHNET_DIRS:
            _make_png(raw / "trashnet" / cls / "a.png")
        for cls in EXCLUDED_CLASSES:
            _make_png(raw / "realwaste" / cls.title() / "a.png")
        res = prepare(raw, tmp_path / "out", dry_run=True)
        assert res.counts_by_split.get("ood_test", 0) == 3
        assert res.counts_by_split.get("tgt_val", 0) == 0
        # 退化情形必须留痕：目标域无可用类
        assert any("realwaste" in a for a in res.anomalies), res.anomalies

    def test_missing_dataset_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            prepare(tmp_path / "nope", tmp_path / "out")

    def test_empty_tree_raises(self, tmp_path):
        (tmp_path / "raw" / "trashnet").mkdir(parents=True)
        (tmp_path / "raw" / "realwaste").mkdir(parents=True)
        with pytest.raises(ValueError):
            prepare(tmp_path / "raw", tmp_path / "out")


class TestSampleIdUniqueness:
    def test_duplicate_stem_across_classdirs_is_flagged(self, tmp_path):
        """不同目录下同名文件不应产生 sample_id 冲突（因 sample_id 含类目录名）。"""
        raw = tmp_path / "raw"
        for cls in TRASHNET_DIRS:
            _make_png(raw / "trashnet" / cls / "same.png")
        for cls in ("Cardboard", "Glass", "Metal", "Paper", "Plastic", "Miscellaneous Trash"):
            _make_png(raw / "realwaste" / cls / "same.png")
        res = prepare(raw, tmp_path / "out", dry_run=True)
        ids = [s.sample_id for s in res.samples]
        assert len(ids) == len(set(ids)), "sample_id 必须全局唯一"

    def test_width_height_negative_on_broken_image(self, tmp_path):
        raw = tmp_path / "raw"
        (raw / "trashnet" / "glass").mkdir(parents=True)
        (raw / "trashnet" / "glass" / "broken.png").write_bytes(b"not a png")
        for cls in ("Cardboard", "Glass", "Metal", "Paper", "Plastic", "Miscellaneous Trash"):
            _make_png(raw / "realwaste" / cls / "a.png")
        res = prepare(raw, tmp_path / "out", dry_run=True)
        broken = [s for s in res.samples if s.sample_id.endswith("broken")]
        assert broken and broken[0].width == -1 and broken[0].height == -1


class TestMappingReportStructure:
    """docs\\18 §7.4 缺陷 1 回归：§3 交叉表必须带 OOD(−1) 列且数值正确。"""

    @staticmethod
    def _section3_rows(report: str) -> list[list[str]]:
        sec = report.split("## 3. 各划分 × 统一类别的样本数", 1)[1].split("## 4.", 1)[0]
        rows: list[list[str]] = []
        for line in sec.splitlines():
            line = line.strip()
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(c.replace("-", "").strip() == "" for c in cells):
                continue
            rows.append(cells)
        return rows

    def test_section3_has_ood_column_with_correct_values(self, tree, tmp_path):
        out = tmp_path / "splits"
        res = prepare(tree, out, split_seed=0, created_at="2026-10-03T00:00:00Z")
        report = (out / "mapping_report.md").read_text(encoding="utf-8")
        rows = self._section3_rows(report)
        header, data = rows[0], rows[1:]

        assert header[0] == "划分"
        assert header[-1] == "OOD(\u22121)", header
        assert len(header) == 2 + len(CLASS_NAMES)      # 划分 + 6 类 + OOD

        cells = {r[0]: r[1:] for r in data}
        for name in SPLIT_NAMES:
            assert name in cells, name
            assert len(cells[name]) == len(CLASS_NAMES) + 1

        ood = str(res.counts_by_split["ood_test"])
        assert ood != "0"                                # 回归：曾整行为 0
        assert cells["ood_test"][-1] == ood
        assert cells["ood_test"][-1] == str(sum(res.excluded["realwaste"].values()))
        for name in SPLIT_NAMES:
            if name != "ood_test":
                assert cells[name][-1] == "0", f"{name} 不应有 OOD 样本"


class TestMappingReportDataSources:
    """docs\\18 §7.4 缺陷 2 回归：来源信息读 data_sources.json；缺失时显式告警。"""

    SRC = {
        "realwaste": {"display_name": "RealWaste", "source_url": "https://example.org/rw",
                      "doi": "10.1/rw", "license": "CC BY 4.0", "downloaded_at": "2026-10-03",
                      "measured_count": "4752", "citation": "RW citation"},
        "trashnet": {"display_name": "TrashNet", "source_url": "https://example.org/tn",
                     "doi": "—", "license": "MIT", "downloaded_at": "2026-10-01",
                     "measured_count": "2527", "citation": "TN citation"},
    }

    def test_missing_file_warns_instead_of_silent_blank(self, tree, tmp_path):
        out = tmp_path / "splits"
        prepare(tree, out, split_seed=0, created_at="2026-10-03T00:00:00Z")
        assert not (out / "data_sources.json").exists()
        sec4 = (out / "mapping_report.md").read_text(encoding="utf-8") \
            .split("## 4. 数据来源与许可", 1)[1].split("## 5.", 1)[0]
        assert "未提供 `data_sources.json`" in sec4
        assert "⚠️" in sec4
        assert "（未填：缺 data_sources.json）" in sec4

    def test_present_file_is_rendered_and_survives_rerun(self, tree, tmp_path):
        out = tmp_path / "splits"
        out.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.SRC, ensure_ascii=False, indent=2)
        (out / "data_sources.json").write_text(payload, encoding="utf-8")

        prepare(tree, out, split_seed=0, created_at="2026-10-03T00:00:00Z")
        first = (out / "mapping_report.md").read_text(encoding="utf-8")
        assert "https://example.org/rw" in first
        assert "2026-10-03" in first
        assert "RW citation" in first
        assert "未提供 `data_sources.json`" not in first

        # 重跑：人工维护的来源信息不得被覆盖（缺陷 2 的原始症状）
        prepare(tree, out, split_seed=0, created_at="2026-10-03T01:00:00Z")
        second = (out / "mapping_report.md").read_text(encoding="utf-8")
        assert "https://example.org/rw" in second and "RW citation" in second
        assert (out / "data_sources.json").read_text(encoding="utf-8") == payload


class TestDuplicateContentDetection:
    """docs\\18 §7.4 缺陷 3 回归：重复入异常栏，比例分母用"涉及数据集可用样本数"。"""

    def test_duplicate_group_reported_with_dataset_denominator(self, tmp_path):
        from PIL import Image
        raw = tmp_path / "raw"

        def img(path, rgb):
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 6), rgb).save(path)

        for i, cls in enumerate(TRASHNET_DIRS):
            img(raw / "trashnet" / cls / f"t_{cls}.png", (i * 10 + 1, 20, 30))
        for i, cls in enumerate(REALWASTE_DIRS):
            img(raw / "realwaste" / cls / f"r_{cls.replace(' ', '_')}.png", (40, i * 6 + 1, 60))
        # 造一组跨类重复：把 metal 的图按字节复制到 paper
        (raw / "trashnet" / "paper" / "t_paper_dup.png").write_bytes(
            (raw / "trashnet" / "metal" / "t_metal.png").read_bytes())

        res = prepare(raw, tmp_path / "out", split_seed=0, created_at="2026-10-03T00:00:00Z")
        assert len(res.duplicate_groups) == 1, res.duplicate_groups
        group = res.duplicate_groups[0]
        assert len(group) == 2 and group[0].split("/")[0] == "trashnet"

        report = (tmp_path / "out" / "mapping_report.md").read_text(encoding="utf-8")
        sec5 = report.split("## 5. 异常与待处理", 1)[1].split("## 6.", 1)[0]
        assert "检测到 1 组内容重复" in sec5

        trashnet_n = res.counts_by_dataset["trashnet"]
        total_n = sum(res.counts_by_dataset.values())
        assert total_n != trashnet_n, "夹具必须让两种分母可区分"
        assert f"占涉及数据集（trashnet）可用样本的 {1 / trashnet_n:.2%}" in sec5
        assert f"{1 / total_n:.2%}）" not in sec5          # 不得用全部扫描样本当分母

        sec6 = report.split("## 6. 内容重复明细", 1)[1]
        assert "**是**" in sec6                            # 跨类标记
