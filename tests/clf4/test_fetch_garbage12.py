"""`tools.fetch_garbage12` 的解压/校验单测：全部用合成 zip，不触网。"""

from __future__ import annotations

import shutil
import zipfile

import pytest

from clf4.mapping import FINE_CLASSES
from tools import fetch_garbage12 as F


def build_zip(path, *, nested: bool = True, per_class: int = 1, extra=()):
    prefix = "garbage_classification/" if nested else ""
    with zipfile.ZipFile(path, "w") as zf:
        for fine in FINE_CLASSES:
            for i in range(per_class):
                zf.writestr(f"{prefix}{fine}/img_{i:03d}.jpg",
                            b"\xff\xd8\xff" + fine.encode("utf-8"))
        for name, blob in extra:
            zf.writestr(name, blob)
    return path


def full_tree(root):
    for fine in FINE_CLASSES:
        (root / fine).mkdir(parents=True, exist_ok=True)
        (root / fine / "a.jpg").write_bytes(b"\xff\xd8\xff")
    return root


# ---------------------------------------------------------------- 辅助函数
def test_is_junk_covers_macos_and_windows_junk():
    for name in ("__MACOSX/x.jpg", "garbage_classification/__MACOSX/._a.jpg",
                 "a/b/._img.jpg", "x/.DS_Store", "x/Thumbs.db", "x/desktop.ini"):
        assert F.is_junk(name) is True
    assert F.is_junk("garbage_classification/paper/img_1.jpg") is False


def test_common_prefix_only_strips_when_single_top_dir():
    assert F._common_prefix(["garbage_classification/a/1.jpg",
                             "garbage_classification/b/2.jpg"]) == "garbage_classification/"
    assert F._common_prefix(["a/1.jpg", "b/2.jpg"]) == ""
    assert F._common_prefix(["1.jpg"]) == ""


# ---------------------------------------------------------------- 解压
def test_extract_flattens_nested_top_dir_and_skips_junk(tmp_path):
    zip_path = build_zip(tmp_path / "d.zip", extra=[
        ("garbage_classification/__MACOSX/._x.jpg", b"junk"),
        ("__MACOSX/._img.jpg", b"junk"),
        ("garbage_classification/README.txt", b"not an image"),
    ])
    dest = tmp_path / "garbage12"
    stats = F.extract_zip(zip_path, dest)
    assert stats["written"] == len(FINE_CLASSES)
    assert stats["junk"] == 2
    assert stats["non_image"] == 1
    assert stats["unknown"] == 0
    for fine in FINE_CLASSES:
        files = list((dest / fine).glob("*"))
        assert len(files) == 1 and files[0].suffix == ".jpg"
    assert not (dest / "__MACOSX").exists()
    assert not list(dest.rglob("*.txt"))


def test_extract_handles_zip_without_top_dir(tmp_path):
    zip_path = build_zip(tmp_path / "flat.zip", nested=False)
    dest = tmp_path / "garbage12"
    F.extract_zip(zip_path, dest)
    counts, problems = F.verify(dest)
    assert problems == [] and sum(counts.values()) == len(FINE_CLASSES)


def test_extract_reports_unknown_class_dir_and_keeps_known(tmp_path):
    zip_path = build_zip(tmp_path / "u.zip", extra=[("garbage_classification/mystery/x.jpg", b"\xff\xd8\xff")])
    dest = tmp_path / "garbage12"
    stats = F.extract_zip(zip_path, dest)
    assert stats["unknown"] == 1
    assert stats["written"] == len(FINE_CLASSES)
    assert not (dest / "mystery").exists()


def test_extract_is_idempotent_on_second_run(tmp_path):
    zip_path = build_zip(tmp_path / "d.zip")
    dest = tmp_path / "garbage12"
    F.extract_zip(zip_path, dest)
    again = F.extract_zip(zip_path, dest)
    assert again["written"] == 0 and again["skipped"] == len(FINE_CLASSES)


# ---------------------------------------------------------------- 校验
def test_verify_passes_on_complete_tree(tmp_path):
    dest = full_tree(tmp_path / "garbage12")
    counts, problems = F.verify(dest)
    assert problems == []
    assert counts == {f: 1 for f in FINE_CLASSES}
    assert sum(counts.values()) == 12


def test_verify_flags_missing_empty_and_extra(tmp_path):
    dest = full_tree(tmp_path / "garbage12")
    for f in sorted((dest / "battery").glob("*")):
        f.unlink()                     # battery：目录还在，但变空
    shutil.rmtree(dest / "paper")      # paper：目录整体缺失
    (dest / "leftover").mkdir()
    counts, problems = F.verify(dest)
    joined = "\n".join(problems)
    assert "类目录为空" in joined and "battery" in joined
    assert "缺少类目录" in joined and "paper" in joined
    assert "多余的目录" in joined and "leftover" in joined
    assert counts["battery"] == 0 and counts["paper"] == 0


def test_verify_missing_root_reports_problem(tmp_path):
    counts, problems = F.verify(tmp_path / "nope")
    assert counts == {} and len(problems) == 1


# ---------------------------------------------------------------- CLI
def test_main_zip_end_to_end_then_check_returns_zero(tmp_path, capsys):
    zip_path = build_zip(tmp_path / "d.zip", per_class=2)
    dest = tmp_path / "garbage12"
    assert F.main(["--zip", str(zip_path), "--dest", str(dest)]) == 0
    out = capsys.readouterr().out
    assert "counts_total" in out and '"battery": 2' in out
    assert F.main(["--check", "--dest", str(dest)]) == 0


def test_main_check_returns_two_when_incomplete(tmp_path, capsys):
    dest = full_tree(tmp_path / "garbage12")
    (dest / "trash" / "a.jpg").unlink()
    assert F.main(["--check", "--dest", str(dest)]) == 2
    assert "[FAIL]" in capsys.readouterr().out


def test_main_missing_zip_exits_with_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        F.main(["--zip", str(tmp_path / "nope.zip"), "--dest", str(tmp_path / "d")])
    assert "找不到 zip" in str(exc.value)


def test_load_credentials_prefers_env(monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    assert F.load_credentials() == ("u", "k")


def test_download_api_without_credentials_exits(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(F.Path, "is_file", lambda self: False, raising=True)
    with pytest.raises(SystemExit) as exc:
        F.download_api(tmp_path / "x.zip")
    assert "找不到 Kaggle 凭据" in str(exc.value)
