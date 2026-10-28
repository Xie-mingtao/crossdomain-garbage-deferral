"""tools/export_mt - 多任务模型导出三输出 ONNX（logits_coarse / logits_fine / embedding）。"""

from __future__ import annotations

import argparse
import json
import sys

from clf4.mt import DEFAULT_OUT, export_mt_onnx
from clf4.models import MODEL_NAMES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="导出多任务 ONNX（三输出）")
    ap.add_argument("--model", default="mobilenet_v3_large", choices=list(MODEL_NAMES))
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args(argv)
    out = args.out or (DEFAULT_OUT.replace("runs", "models") + "/" + args.model + "-mt.onnx")
    try:
        rep = export_mt_onnx(args.model, args.weights, out, image_size=args.image_size, opset=args.opset)
    except FileNotFoundError as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
    print("[export_mt] " + json.dumps(rep, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
