"""tools/clf4_run_all - 一键跑 5 模型 × 3 seeds（两阶段微调）+ 汇总评估 + 导出最优 ONNX。

用法::

    python -m tools.clf4_run_all --seeds 0,1,2                 # 全量（RTX 4060 约 6-10 h）
    python -m tools.clf4_run_all --models gcnet_eb3 --seeds 0 --smoke   # 冒烟
    python -m tools.clf4_run_all --dry-run                      # 只打印计划

产出
----
- ``artifacts/clf4/runs/<model>-s<seed>/``（每次 run 的权重/日志/测试 logits+画像）
- ``artifacts/clf4/tables/T8..T10``、``figures/F8_1..F8_5``
- ``artifacts/clf4/models/<best_model>.onnx``（+ 同名 .json 自检报告）
- ``artifacts/clf4/run_all_summary.json``

若 GPU 预算超期：先保 ``gcnet_eb3`` 的 3 seeds，其余基线降为 1 seed（论文中声明）。
退出码：0 全部成功；1 有失败 run；2 输入非法。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from clf4.evaluate import DEFAULT_OUT, DEFAULT_RUNS, MODEL_ORDER, evaluate
from clf4.models import MODEL_NAMES
from clf4.train import build_argparser, train_one


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="clf4 全量训练 + 评估 + 导出")
    ap.add_argument("--models", default=",".join(MODEL_ORDER))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--samples", default="data4/splits/samples4.csv")
    ap.add_argument("--raw", default="data4/raw/garbage12")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--epochs1", type=int, default=5)
    ap.add_argument("--epochs2", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--fine-main", action="store_true",
                    help="额外跑主模型的 12 类附录实验（+3 runs）")
    ap.add_argument("--skip-existing", action="store_true", help="已有 best.pt 的 run 跳过")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="不下载 ImageNet 预训练权重（离线/冒烟用；真实实验不要加）")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    bad = [m for m in models if m not in MODEL_NAMES]
    if bad:
        print(f"ERROR: 未知模型 {bad}；可选 {MODEL_NAMES}", file=sys.stderr)
        return 2
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out = Path(args.out)
    if not Path(args.samples).is_file():
        print(f"ERROR: {args.samples} 不存在；先跑 python -m clf4.prepare（见 data4/README.md）",
              file=sys.stderr)
        return 2

    plan = [(m, s) for m in models for s in seeds]
    print(f"[clf4.run_all] 计划 {len(plan)} 个 run：{models} × seeds={seeds}；"
          f"device={args.device}；out={out}")
    if args.dry_run:
        for m, s in plan:
            print(f"  - {m}-s{s}")
        if args.fine_main:
            print(f"  附加：{models[0]}-s{seeds[0]} 起的 {len(seeds)} 个 12 类附录 run")
        return 0

    t0 = time.time()
    results, failures = [], []
    for i, (model, seed) in enumerate(plan, 1):
        run_dir = out / "runs" / f"{model}-s{seed}"
        if args.skip_existing and (run_dir / "best.pt").is_file():
            print(f"[{i}/{len(plan)}] 跳过已存在：{run_dir.name}")
            continue
        targs = build_argparser().parse_args([
            "--model", model, "--seed", str(seed), "--samples", args.samples, "--raw", args.raw,
            "--out", args.out, "--epochs1", str(args.epochs1), "--epochs2", str(args.epochs2),
            "--batch", str(args.batch), "--num-workers", str(args.num_workers),
            "--device", args.device]
            + (["--smoke"] if args.smoke else [])
            + (["--no-pretrained"] if args.no_pretrained else []))
        print(f"[{i}/{len(plan)}] 开始 {model}-s{seed} …", flush=True)
        try:
            log = train_one(targs)
            results.append({"run_id": log["run_id"], "model": model, "seed": seed,
                            "best_val_macro_f1": log["best"]["val_macro_f1"],
                            "seconds": log["seconds"]})
        except Exception as exc:                                # noqa: BLE001
            failures.append({"model": model, "seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{i}/{len(plan)}] 失败：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    if args.fine_main:
        for seed in seeds:
            targs = build_argparser().parse_args([
                "--model", models[0], "--seed", str(seed), "--samples", args.samples,
                "--raw", args.raw, "--out", args.out, "--epochs1", str(args.epochs1),
                "--epochs2", str(args.epochs2), "--batch", str(args.batch),
                "--num-workers", str(args.num_workers), "--device", args.device, "--fine"]
                + (["--smoke"] if args.smoke else [])
                + (["--no-pretrained"] if args.no_pretrained else []))
            print(f"[附录] 12 类 {models[0]}-s{seed} …", flush=True)
            try:
                train_one(targs)
            except Exception as exc:                            # noqa: BLE001
                failures.append({"model": f"{models[0]}-fine", "seed": seed,
                                 "error": f"{type(exc).__name__}: {exc}"})

    summary = evaluate(DEFAULT_RUNS if args.out == DEFAULT_OUT else str(out / "runs"),
                       args.out, figures=True)
    best_model = summary.get("best_model")
    export_report = None
    best_run = _best_seed(out, best_model)
    if best_run is not None:
        from clf4.export_onnx import export
        try:
            export_report = export(best_model, str(best_run / "best.pt"),
                                   str(out / "models" / f"{best_model}.onnx"),
                                   image_size=224)
        except Exception as exc:                                # noqa: BLE001
            failures.append({"model": best_model, "seed": "-", "error": f"导出：{exc}"})

    payload = {"n_planned": len(plan), "n_ok": len(results), "failures": failures,
               "runs": results, "evaluation": summary,
               "best_model": best_model, "best_run": (str(best_run) if best_run else None),
               "export": export_report, "seconds_total": round(time.time() - t0, 1)}
    (out / "run_all_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[clf4.run_all] 完成 {len(results)}/{len(plan)}；失败 {len(failures)}；"
          f"最优 {best_model}；总耗时 {payload['seconds_total']}s")
    return 1 if failures else 0


def _best_seed(out: Path, model: str | None):
    if not model:
        return None
    runs = sorted((out / "runs").glob(f"{model}-s*"))
    runs = [r for r in runs if r.is_dir() and not r.name.endswith("-fine")]
    best, best_f1 = None, -1.0
    for r in runs:
        lf = r / "log.json"
        if not lf.is_file():
            continue
        try:
            f1 = float(json.loads(lf.read_text(encoding="utf-8"))["best"]["val_macro_f1"])
        except Exception:                                       # noqa: BLE001
            continue
        if f1 > best_f1:
            best, best_f1 = r, f1
    return best


if __name__ == "__main__":
    sys.exit(main())
