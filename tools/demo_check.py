"""tools/demo_check - 任意本地图片的现场自检（不改任何产物，只打印判读表）。

用途
----
演示前/演示后想确认"这张没见过的照片系统会怎么判"。与线上服务**同一套**预处理、
同一套通道与阈值口径，因此结果可直接代表线上表现；在进程内跑，不占用服务端口，
也不会写 `artifacts/review/`（绝不留痕）。

用法
----
    python -m tools.demo_check img1.jpg img2.jpg --dir some/folder
    python -m tools.demo_check --dir D:\\pics --labels recyclable,kinen,residual
    python -m tools.demo_check --dir D:\\pics --no-bank     # 只看头部结论

输出列：文件 | 四分类(置信) | 细类(置信) | kNN(相似度) | 融合(置信/熵) | 判定状态
退出码：0 正常；2 无可用图片。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.eval_open_set import (  # noqa: E402
    entropy, fine_to_coarse, fuse_weighted, preprocess, run_onnx, softmax,
)

CATEGORY_KEYS = ("recyclable", "hazardous", "kitchen", "residual")
CATEGORY_ZH = {"recyclable": "可回收物", "hazardous": "有害垃圾", "kitchen": "厨余垃圾",
               "residual": "其他垃圾"}
SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def gather(paths, dirs) -> list:
    out = []
    for d in dirs or []:
        p = Path(d)
        if p.is_dir():
            out += [str(f) for f in sorted(p.iterdir()) if f.suffix.lower() in SUFFIXES]
    out += [str(Path(x)) for x in (paths or [])]
    return [p for p in out if Path(p).is_file()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="任意图片现场自检")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--dir", action="append", default=[],
                    help="目录（可重复）；只取图片后缀")
    ap.add_argument("--onnx", default="artifacts/clf4/models/gcnet_eb3r.onnx")
    ap.add_argument("--fine-onnx", default="artifacts/clf4/models/gcnet_eb3r-fine.onnx")
    ap.add_argument("--bank", default="artifacts/clf4/knn/bank_r.npz")
    ap.add_argument("--no-bank", action="store_true")
    ap.add_argument("--labels", default="",
                    help="逗号分隔的期望四大类 key，给出时额外算准确率")
    ap.add_argument("--knn-k", type=int, default=15)
    ap.add_argument("--knn-mode", default="balanced", choices=["vote", "balanced", "centroid"])
    ap.add_argument("--tau-conf", type=float, default=None)
    ap.add_argument("--tau-entropy", type=float, default=None)
    ap.add_argument("--w-coarse", type=float, default=0.35)
    ap.add_argument("--w-fine", type=float, default=0.35)
    ap.add_argument("--w-knn", type=float, default=1.0)
    args = ap.parse_args(argv)

    files = gather(args.images, args.dir)
    if not files:
        print("[X] 没有可用图片", file=sys.stderr)
        return 2

    # 阈值默认读 configs/app.yaml
    tau_conf, tau_ent = 0.559178, 1.15263
    try:
        import yaml
        cfg = yaml.safe_load((REPO / "configs" / "app.yaml").read_text(encoding="utf-8")) or {}
        c4 = cfg.get("classifier4") or {}
        tau_conf = float(c4.get("tau_conf", tau_conf))
        tau_ent = float(c4.get("tau_entropy", tau_ent))
    except Exception:                                               # noqa: BLE001
        pass
    if args.tau_conf is not None:
        tau_conf = args.tau_conf
    if args.tau_entropy is not None:
        tau_ent = args.tau_entropy

    rows = [{"path": f} for f in files]
    if not (REPO / args.onnx).is_file():
        print(f"[X] ONNX 不存在：{args.onnx}", file=sys.stderr)
        return 2
    p4, emb = run_onnx(str(REPO / args.onnx), rows, progress=False)

    fine_map = None
    if (REPO / args.fine_onnx).is_file():
        p12, _ = run_onnx(str(REPO / args.fine_onnx), rows, progress=False)
        fine_map = fine_to_coarse(p12)

    knn_out = None
    if not args.no_bank and (REPO / args.bank).is_file() and emb is not None:
        from clf4.knn import EmbeddingBank
        bank = EmbeddingBank.load(REPO / args.bank)
        knn_out = bank.query(emb, k=args.knn_k, mode=args.knn_mode)

    # 融合按整批算（与 app/classify4.py::_evidence 同一实现、同一权重）
    parts2 = [(p4.astype(np.float64), args.w_coarse)]
    if fine_map is not None:
        parts2.append((fine_map.astype(np.float64), args.w_fine))
    if knn_out is not None:
        parts2.append((np.array([k["probs"] for k in knn_out], dtype=np.float64), args.w_knn))
    fused_all = p4.astype(np.float64) if len(parts2) < 2 else fuse_weighted(parts2)
    if len(parts2) < 2:
        print("[!] 可用通道 < 2，未融合，结论等同四分类头", file=sys.stderr)

    labels = [x.strip() for x in args.labels.split(",") if x.strip()] if args.labels else []
    if labels and len(labels) != len(files):
        print(f"[!] --labels 个数({len(labels)})与图片个数({len(files)})不一致，忽略准确率统计",
              file=sys.stderr)
        labels = []

    print(f"{'文件':<34} {'四分类':<20} {'细类':<18} {'kNN':<16} {'融合':<20} 判定")
    print("-" * 132)
    hit = 0
    for i, f in enumerate(files):
        fused = fused_all[i]
        pred = int(np.argmax(fused))
        conf = float(fused[pred])
        ent = float(entropy(fused[None, :])[0])
        c_pred = int(np.argmax(p4[i]))
        c_conf = float(p4[i][c_pred])
        state = "accept" if (conf >= tau_conf and ent <= tau_ent) else "review(转人工)"
        fine_txt = "-"
        if fine_map is not None:
            fine_txt = f"{CATEGORY_ZH[CATEGORY_KEYS[int(np.argmax(fine_map[i]))]]} " \
                       f"{float(fine_map[i].max()):.3f}"
        knn_txt = "-"
        if knn_out is not None:
            k = knn_out[i]
            knn_txt = f"{CATEGORY_ZH[CATEGORY_KEYS[int(k['label'])]]} cos{k['cos1']:.3f}"
        name = Path(f).name
        name = name if len(name) <= 32 else name[:29] + "..."
        print(f"{name:<34} {CATEGORY_ZH[CATEGORY_KEYS[c_pred]]} {c_conf:.3f}        "
              f"{fine_txt:<18} {knn_txt:<16} "
              f"{CATEGORY_ZH[CATEGORY_KEYS[pred]]} {conf:.3f} H{ent:.2f}   {state}")
        if labels:
            ok = CATEGORY_KEYS[pred] == labels[i]
            hit += int(ok)
            if not ok:
                print(f"{'':<34}  ^ 期望 {CATEGORY_ZH.get(labels[i], labels[i])}")
    if labels:
        print(f"\n[i] 准确率 {hit}/{len(files)} = {hit / len(files):.4f}"
              f"（注意：样本少时该数字无统计意义）")
    else:
        print("\n[i] 未提供 --labels，未统计准确率。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
