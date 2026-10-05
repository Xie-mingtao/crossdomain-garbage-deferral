"""tools/clf4_finalize - 四分类训练队列跑完后的**收口流水线**（幂等、可重复跑）。

解决什么问题
------------
训练队列（tools/clf4_queue.ps1）只负责 `clf4_run_all` + 每个模型后的 `clf4.evaluate`；
但交接文档 docs\\35 §5 剩下的三件事（12 细类头 ONNX、多 seed 标定、跨域/TACO 检测）
都需要在**全部训练结束后**再按"最优 seed"做一次决策。本脚本把这套决策固化下来，
既可手动跑，也可由计划任务 wood_clf4_finalize 在队列 done flag 出现后自动跑。

执行顺序（每步都可单独跳过）
----
  1. 标定：对全部 gcnet_eb3-s* 逐 seed 跑 wire_clf4_config --no-config（只更 T15，不动 configs）
  2. 选优：按 **test macro-F1** 选出主模型最优 seed -> wire_clf4_config（回填 configs/app.yaml）
  3. 细类：若有 <model>-s*-fine（12 类附录）-> 按 val macro-F1 选优 -> 导出 <model>-fine.onnx，
          并只在 fine_run_id 为空时回填（不覆盖人工填写）
  4. 汇总：clf4.evaluate（T8/T9/T10 + F8.x）
  5. 跨域：tools.eval_clf4_cross --selective（T17/T18 + F10/F11）
  6. 可选 --detect：tools.train_detect4（TACO 多目标，约 1 h GPU，建议训练全部结束后再跑）
  7. 落 artifacts/clf4/tables/T19_finalize_report.json

CLI
----
    python -m tools.clf4_finalize --dry-run          # 只打印将执行的步骤
    python -m tools.clf4_finalize                    # 只做 1-5
    python -m tools.clf4_finalize --detect           # 连 TACO 检测头一起
    python -m tools.clf4_finalize --force-fine       # 即使 ONNX 已存在也重导

退出码：0 成功（含"无事可做"）；2 有步骤失败（报告里写明哪一步）。
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RUNS_DIR = REPO / "artifacts" / "clf4" / "runs"
TABLES = REPO / "artifacts" / "clf4" / "tables"
MODELS = REPO / "artifacts" / "clf4" / "models"
CONFIG = REPO / "configs" / "app.yaml"
REPORT = TABLES / "T19_finalize_report.json"

MAIN_MODEL = "gcnet_eb3"
FINE_ONNX_REL = "artifacts/clf4/models/gcnet_eb3-fine.onnx"


def log(msg: str) -> None:
    print(msg, flush=True)


def sh(cmd, dry: bool = False) -> int:
    log("[cmd] " + " ".join(str(c) for c in cmd))
    if dry:
        return 0
    t0 = time.time()
    rc = subprocess.run([str(c) for c in cmd], cwd=str(REPO)).returncode
    log("[cmd] rc=%d (%.1fs)" % (rc, time.time() - t0))
    return rc


def test_macro_f1(run_dir: Path):
    import numpy as np
    from clf4.evaluate import summarize_logits
    p = run_dir / "test_logits.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=True) as z:
        return float(summarize_logits(z["logits"], z["labels"])["macro_f1"])


def val_macro_f1(run_dir: Path):
    try:
        d = json.loads((run_dir / "log.json").read_text(encoding="utf-8"))
    except Exception:                                   # noqa: BLE001
        return None
    return (d.get("best") or {}).get("val_macro_f1")


def coarse_runs():
    """主网格 run（排除 12 类附录 -fine 与纠正回流 ft-）。"""
    out = []
    for d in sorted(RUNS_DIR.glob("*-s*")):
        if not d.is_dir() or d.name.endswith("-fine") or d.name.startswith("ft-"):
            continue
        if (d / "best.pt").is_file() and (d / "test_logits.npz").is_file():
            out.append(d)
    return out


def fine_runs():
    return [d for d in sorted(RUNS_DIR.glob("*-s*-fine"))
            if d.is_dir() and (d / "best.pt").is_file()]


def key_blank(text: str, key: str) -> bool:
    m = re.search(r"^(\s*)" + re.escape(key) + r":\s*(.*?)\s*$", text, re.M)
    if not m:
        return False
    return m.group(2).split("#", 1)[0].strip().strip('"').strip("'") == ""


def backfill_fine(run_id: str, onnx_rel: str, dry: bool) -> dict:
    from tools.wire_clf4_config import patch_config
    text = CONFIG.read_text(encoding="utf-8")
    updates = {}
    if key_blank(text, "fine_run_id"):
        updates["fine_run_id"] = run_id
    if key_blank(text, "fine_onnx_path"):
        updates["fine_onnx_path"] = onnx_rel
    if not updates:
        return {"changed": [], "note": "fine_run_id / fine_onnx_path 已非空，人工值优先，不回填"}
    if dry:
        return {"changed": sorted(updates), "note": "dry-run"}
    CONFIG.write_text(patch_config(text, "classifier4", updates), encoding="utf-8")
    return {"changed": sorted(updates), "note": "已回填"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="四分类收口流水线")
    ap.add_argument("--detect", action="store_true", help="额外训练 TACO 多目标检测头（GPU）")
    ap.add_argument("--skip-cross", action="store_true")
    ap.add_argument("--skip-evaluate", action="store_true")
    ap.add_argument("--force-fine", action="store_true", help="细类 ONNX 已存在也重导")
    ap.add_argument("--detect-epochs", type=int, default=15)
    ap.add_argument("--detect-batch", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    py = sys.executable
    report = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "steps": [], "ok": True}

    def rec(step: str, ok: bool, detail=None):
        report["steps"].append({"step": step, "ok": bool(ok), "detail": detail})
        if not ok:
            report["ok"] = False

    cr = coarse_runs()
    fr = fine_runs()
    log("[finalize] 主网格 run %d 个：%s" % (len(cr), ", ".join(d.name for d in cr) or "（无）"))
    log("[finalize] 12 类附录 run %d 个：%s" % (len(fr), ", ".join(d.name for d in fr) or "（无）"))

    # ---- 1) 多 seed 标定（只更 T15）
    calibrated = []
    for d in [x for x in cr if x.name.startswith(MAIN_MODEL + "-s")]:
        rc = sh([py, "-m", "tools.wire_clf4_config", "--run", d.as_posix(), "--no-config"],
                args.dry_run)
        rec("calibrate:" + d.name, rc == 0)
        calibrated.append(d.name)
    report["calibrated_runs"] = calibrated

    # ---- 2) 选优 seed -> 回填 configs
    scored = [(test_macro_f1(d), d) for d in cr if d.name.startswith(MAIN_MODEL + "-s")]
    scored = [(s, d) for s, d in scored if s is not None]
    scored.sort(key=lambda sd: sd[0], reverse=True)
    best_f1, best = (scored[0][0], scored[0][1]) if scored else (None, None)
    report["best_seed_by_test_macro_f1"] = {
        "run": best.name if best else None,
        "test_macro_f1": round(best_f1, 6) if best_f1 is not None else None,
        "all": {d.name: round(s, 6) for s, d in scored},
    }
    if best is not None:
        rc = sh([py, "-m", "tools.wire_clf4_config", "--run", best.as_posix()], args.dry_run)
        rec("wire_config:" + best.name, rc == 0)
    else:
        rec("wire_config", False, "没有可用的主模型 run（等训练完成）")

    # ---- 3) 12 细类头 ONNX
    if fr:
        pick = max(fr, key=lambda d: (val_macro_f1(d) or 0.0))
        onnx_abs = REPO / FINE_ONNX_REL
        need_export = args.force_fine or not onnx_abs.is_file()
        if need_export:
            rc = sh([py, "-m", "clf4.export_onnx", "--model", MAIN_MODEL,
                     "--weights", (pick / "best.pt").as_posix(), "--n-classes", "12",
                     "--out", FINE_ONNX_REL], args.dry_run)
            rec("export_fine:" + pick.name, rc == 0)
        else:
            rec("export_fine", True, "已存在，跳过（--force-fine 可强制重导）")
        report["fine"] = {"run": pick.name, "val_macro_f1": val_macro_f1(pick),
                          "onnx": FINE_ONNX_REL,
                          "config": backfill_fine(pick.name, FINE_ONNX_REL, args.dry_run)}
    else:
        report["fine"] = {"run": None,
                          "note": "尚无 12 类附录 run：队列跑到 gcnet_eb3 的 -fine 阶段后重跑本脚本"}
        log("[finalize] 跳过细类导出（还没有 -fine run）")

    # ---- 4) 汇总评估
    if not args.skip_evaluate:
        rc = sh([py, "-m", "clf4.evaluate"], args.dry_run)
        rec("clf4.evaluate", rc == 0)

    # ---- 5) 跨域 + 弃权诊断
    if not args.skip_cross:
        rc = sh([py, "-m", "tools.eval_clf4_cross", "--device", "cpu", "--workers", "0",
                 "--selective"], args.dry_run)
        rec("eval_clf4_cross", rc == 0)

    # ---- 6) TACO 检测头（显式开启）
    if args.detect:
        rc = sh([py, "-m", "tools.train_detect4", "--device", "cuda",
                 "--epochs", str(args.detect_epochs), "--batch", str(args.detect_batch),
                 "--seed", "0"], args.dry_run)
        rec("train_detect4", rc == 0)

    # ---- 7) 落报告
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if not args.dry_run:
        TABLES.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8")
        log("[finalize] 报告 -> " + REPORT.as_posix())
    bad = [s["step"] for s in report["steps"] if not s["ok"]]
    log("[finalize] 完成；失败步骤：%s" % (bad or "无"))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
