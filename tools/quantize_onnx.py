"""tools/quantize_onnx.py - ONNX quantization (dynamic / static / fp16) + CPU self-check.

Modes
-----
dynamic : onnxruntime.quantization.quantize_dynamic(weight_type=QuantType.QInt8).
static  : onnxruntime.quantization.quantize_static with a hand-written
          CalibrationDataReader fed from --calib-dir images.  Preprocessing is
          byte-for-byte the eval pipeline of clf4.data.build_transforms(train=False):
          short-edge Resize to int(224 * 1.14) -> CenterCrop(224) -> ToTensor ->
          Normalize(ImageNet mean/std).
fp16    : onnxconverter_common.float16 when installed, otherwise a pure-onnx
          fallback (weights -> float16, Cast nodes keep float32 I/O).  If neither
          path yields a loadable model the tool exits 2 with a clear message.

Self-check
----------
The fp32 input model and the produced model are both loaded on
CPUExecutionProvider and fed the same random (1, 3, 224, 224) tensor; the max
absolute output difference is recorded.  delta > 0.05 prints a WARN but still
exits 0: whether that accuracy loss is acceptable is decided upstream.

Report
------
JSON: {"input", "out", "mode", "size_mb_fp32", "size_mb_out", "delta_max", "status"}

Usage
-----
    python tools/quantize_onnx.py --input fp32.onnx --out int8.onnx --mode dynamic \
        --report int8.json
    python tools/quantize_onnx.py --input fp32.onnx --out static.onnx --mode static \
        --calib-dir data4/raw/garbage12 --calib-n 200 --report static.json
    python tools/quantize_onnx.py --input fp32.onnx --out fp16.onnx --mode fp16

Exit codes: 0 = ok; 2 = invalid input / failed quantization / failed self-check.
Deliberately no torch import: this tool must run outside the training environment.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224
# torchvision.transforms.Resize(int(224 * 1.14)) -> short edge 255
RESIZE_SHORT_EDGE = int(IMAGE_SIZE * 1.14)
DELTA_WARN = 0.05
EXIT_OK = 0
EXIT_FAIL = 2
# ONNX ops whose float inputs must stay float32 (schema-mandated): Resize roi/scales
FP32_ONLY_INPUT_OPS = {"Resize": (1, 2)}


class QuantError(RuntimeError):
    """Invalid input, failed quantization, or failed self-check (CLI exit code 2)."""


# --------------------------------------------------------------------- image IO
def load_rgb(path):
    """Open an image as RGB (same as Garbage4Dataset: Image.open(...).convert("RGB"))."""
    from PIL import Image

    with Image.open(path) as im:
        return im.convert("RGB")


def _resize_short_edge(img, size):
    """torchvision.transforms.Resize(int) semantics: shorter edge -> size, bilinear."""
    from PIL import Image

    w, h = img.size
    if w <= h:
        new_w, new_h = size, int(size * h / w)
    else:
        new_w, new_h = int(size * w / h), size
    return img.resize((new_w, new_h), Image.BILINEAR)


def _center_crop(img, size):
    """torchvision.transforms.CenterCrop semantics (centered crop, zero padding)."""
    from PIL import Image

    w, h = img.size
    if w < size or h < size:
        pad_l = (size - w) // 2 if size > w else 0
        pad_r = (size - w + 1) // 2 if size > w else 0
        pad_t = (size - h) // 2 if size > h else 0
        pad_b = (size - h + 1) // 2 if size > h else 0
        padded = Image.new(img.mode, (w + pad_l + pad_r, h + pad_t + pad_b), 0)
        padded.paste(img, (pad_l, pad_t))
        img = padded
        w, h = img.size
    crop_top = int(round((h - size) / 2.0))
    crop_left = int(round((w - size) / 2.0))
    return img.crop((crop_left, crop_top, crop_left + size, crop_top + size))


def preprocess_image(img, image_size=IMAGE_SIZE):
    """PIL RGB -> (1, 3, size, size) float32, identical to clf4 eval transforms."""
    resized = _resize_short_edge(img, int(image_size * 1.14))
    cropped = _center_crop(resized, image_size)
    arr = np.asarray(cropped, dtype=np.float32) / 255.0        # HWC, ToTensor
    arr = np.transpose(arr, (2, 0, 1))                          # CHW
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return ((arr - mean) / std)[None, ...]


def collect_image_paths(root):
    """Sorted image files under a directory (recursive); QuantError if none."""
    p = Path(root).expanduser()
    if not p.is_dir():
        raise QuantError("--calib-dir is not a directory: %s" % p)
    paths = sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise QuantError("no image files (%s) under %s"
                         % (", ".join(sorted(IMAGE_EXTS)), p))
    return paths


def model_image_size(sess):
    """Input spatial size from a fixed-shape ONNX session; 224 for dynamic shapes."""
    try:
        shape = sess.get_inputs()[0].shape
    except (AttributeError, IndexError, TypeError):
        return IMAGE_SIZE
    if isinstance(shape, (list, tuple)) and len(shape) >= 4:
        h, w = shape[-2], shape[-1]
        if isinstance(h, int) and isinstance(w, int) and h == w and h > 0:
            return int(h)
    return IMAGE_SIZE


# ------------------------------------------------------------------- quantizers
def _ort():
    import onnxruntime as ort

    return ort


def _quantize_dynamic(src, dst):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def _make_calibration_reader(paths, input_name, image_size, limit):
    from onnxruntime.quantization import CalibrationDataReader

    class _ImageReader(CalibrationDataReader):
        def __init__(self):
            self._paths = list(paths)[:limit]
            self._index = 0

        def get_next(self):
            if self._index >= len(self._paths):
                return None
            path = self._paths[self._index]
            self._index += 1
            return {input_name: preprocess_image(load_rgb(path), image_size)}

        def rewind(self):
            self._index = 0

    return _ImageReader()


def _quantize_static(src, dst, calib_dir, calib_n):
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

    if calib_n <= 0:
        raise QuantError("--calib-n must be >= 1 (got %r)" % (calib_n,))
    paths = collect_image_paths(calib_dir)
    if len(paths) < calib_n:
        print("[quantize] NOTE: only %d calibration images available (requested %d)"
              % (len(paths), calib_n), file=sys.stderr)
    limit = min(int(calib_n), len(paths))
    sess = _ort().InferenceSession(str(src), providers=["CPUExecutionProvider"])
    reader = _make_calibration_reader(paths, sess.get_inputs()[0].name,
                                      model_image_size(sess), limit)
    quantize_static(
        str(src),
        str(dst),
        reader,
        quant_format=QuantFormat.QDQ,
        per_channel=False,
        reduce_range=False,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
    )


def _tensor_names(graph):
    names = set()
    for node in graph.node:
        names.update(node.input)
        names.update(node.output)
    for init in graph.initializer:
        names.add(init.name)
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        names.add(vi.name)
    return names


def _unique_name(names, base):
    name = base
    suffix = 1
    while name in names:
        name = "%s_%d" % (base, suffix)
        suffix += 1
    names.add(name)
    return name


def _fp32_pinned_names(graph):
    """Tensor names that ONNX requires to stay float32 (Resize roi/scales)."""
    pinned = set()
    for node in graph.node:
        positions = FP32_ONLY_INPUT_OPS.get(node.op_type)
        if not positions:
            continue
        for idx in positions:
            if idx < len(node.input) and node.input[idx]:
                pinned.add(node.input[idx])
    return pinned


def _onnx_only_float16(model):
    """Pure-onnx float16 conversion; float32 Cast nodes preserve model I/O."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    names = _tensor_names(graph)
    pinned = _fp32_pinned_names(graph)
    float_inputs = [vi.name for vi in graph.input
                    if vi.type.tensor_type.elem_type == TensorProto.FLOAT]
    float_outputs = [vi.name for vi in graph.output
                     if vi.type.tensor_type.elem_type == TensorProto.FLOAT]

    input_cast_nodes = []
    input_casts = {}
    for name in float_inputs:
        if name in pinned:
            continue
        cast_out = _unique_name(names, name + "__fp16")
        input_casts[name] = cast_out
        input_cast_nodes.append(helper.make_node("Cast", [name], [cast_out],
                                                 name=name + "__cast_fp16",
                                                 to=TensorProto.FLOAT16))
    if input_casts:
        for node in graph.node:
            for idx, value in enumerate(node.input):
                if value in input_casts:
                    node.input[idx] = input_casts[value]

    output_cast_nodes = []
    output_casts = {}
    for name in float_outputs:
        if name in pinned:
            continue
        fp16_name = _unique_name(names, name + "__fp16")
        output_casts[name] = fp16_name
    if output_casts:
        for node in graph.node:
            for idx, value in enumerate(node.input):
                if value in output_casts:
                    node.input[idx] = output_casts[value]
            for idx, value in enumerate(node.output):
                if value in output_casts:
                    node.output[idx] = output_casts[value]
        for name, fp16_name in output_casts.items():
            output_cast_nodes.append(helper.make_node("Cast", [fp16_name], [name],
                                                      name=name + "__cast_fp32",
                                                      to=TensorProto.FLOAT))

    for init in graph.initializer:
        if init.name in pinned or init.name in input_casts:
            continue
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init).astype(np.float16)
            init.CopyFrom(numpy_helper.from_array(arr, init.name))

    for node in graph.node:
        if node.op_type != "Constant":
            continue
        if any(out in pinned for out in node.output):
            continue
        for attr in node.attribute:
            if attr.name == "value" and attr.t.data_type == TensorProto.FLOAT:
                arr = numpy_helper.to_array(attr.t).astype(np.float16)
                attr.t.CopyFrom(numpy_helper.from_array(arr))

    keep_float = set(float_inputs) | set(float_outputs) | pinned
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT and vi.name not in keep_float:
            vi.type.tensor_type.elem_type = TensorProto.FLOAT16

    # input casts must precede their consumers; output casts must follow producers
    all_nodes = input_cast_nodes + list(graph.node) + output_cast_nodes
    graph.ClearField("node")
    graph.node.extend(all_nodes)
    return model


def _convert_fp16(src, dst):
    import onnx

    model = onnx.load(str(src))
    try:
        from onnxconverter_common import float16 as occ_float16
    except ImportError:
        occ_float16 = None
    if occ_float16 is not None:
        model = occ_float16.convert_float_to_float16(model, keep_io_types=True)
    else:
        model = _onnx_only_float16(model)
    try:
        onnx.checker.check_model(model, full_check=True)
    except Exception as exc:  # noqa: BLE001 - any schema failure -> exit 2
        raise QuantError(
            "fp16 conversion produced an invalid ONNX model: %s "
            "(try installing onnxconverter-common)" % exc) from exc
    onnx.save(model, str(dst))


# ------------------------------------------------------------------ self-check
def _float_feed_dtype(input_type):
    return np.float16 if "float16" in str(input_type) else np.float32


def _input_shape(sess):
    shape = sess.get_inputs()[0].shape
    out = []
    for idx, dim in enumerate(shape):
        if isinstance(dim, int) and dim > 0:
            out.append(dim)
        elif idx == 0:
            out.append(1)
        elif idx == 1:
            out.append(3)
        else:
            out.append(IMAGE_SIZE)
    return out


def _run(sess, x):
    input_type = sess.get_inputs()[0].type
    feed = x.astype(_float_feed_dtype(input_type))
    return [np.asarray(v) for v in sess.run(None, {sess.get_inputs()[0].name: feed})]


def self_check(ref_path, out_path):
    """Return max abs output delta between fp32 reference and the produced model."""
    ort = _ort()
    ref_sess = ort.InferenceSession(str(ref_path), providers=["CPUExecutionProvider"])
    out_sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    shape = _input_shape(ref_sess)
    x = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    ref_out = _run(ref_sess, x)
    got_out = _run(out_sess, x)
    if len(ref_out) != len(got_out):
        raise QuantError("output count changed: fp32=%d quantized=%d"
                         % (len(ref_out), len(got_out)))
    delta = 0.0
    compared = 0
    for ref, got in zip(ref_out, got_out):
        if ref.shape != got.shape:
            raise QuantError("output shape changed: fp32=%s quantized=%s"
                             % (ref.shape, got.shape))
        if ref.dtype.kind != "f":
            continue
        compared += 1
        if ref.size:
            diff = np.max(np.abs(ref.astype(np.float32) - got.astype(np.float32)))
            delta = max(delta, float(diff))
    if compared == 0:
        raise QuantError("model has no floating-point output to compare")
    return delta


# ------------------------------------------------------------------------ core
def quantize(input_path, out_path, mode, calib_dir=None, calib_n=200, report_path=None):
    src = Path(input_path).expanduser()
    dst = Path(out_path).expanduser()
    if not src.is_file():
        raise QuantError("--input not found: %s" % src)
    if not src.suffix.lower() == ".onnx":
        raise QuantError("--input must be a .onnx file: %s" % src)
    if src.resolve() == dst.resolve():
        raise QuantError("--out must differ from --input")
    dst.parent.mkdir(parents=True, exist_ok=True)

    if mode == "dynamic":
        print("[quantize] dynamic int8: %s -> %s" % (src, dst))
        _quantize_dynamic(src, dst)
    elif mode == "static":
        if not calib_dir:
            raise QuantError("--mode static requires --calib-dir")
        print("[quantize] static int8: %s -> %s (calib=%s, n=%d)"
              % (src, dst, calib_dir, calib_n))
        _quantize_static(src, dst, calib_dir, calib_n)
    elif mode == "fp16":
        print("[quantize] fp16: %s -> %s" % (src, dst))
        _convert_fp16(src, dst)
    else:
        raise QuantError("unknown mode: %r (choose dynamic/static/fp16)" % (mode,))

    if not dst.is_file():
        raise QuantError("quantizer did not produce %s" % dst)

    delta = self_check(src, dst)
    report = {
        "input": str(input_path),
        "out": str(out_path),
        "mode": mode,
        "size_mb_fp32": round(src.stat().st_size / (1024.0 * 1024.0), 4),
        "size_mb_out": round(dst.stat().st_size / (1024.0 * 1024.0), 4),
        "delta_max": round(delta, 8),
        "status": "ok" if delta <= DELTA_WARN else "warn",
    }
    if report_path:
        rp = Path(report_path).expanduser()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n",
                      encoding="utf-8")
    print("[quantize] mode=%s size %.4f -> %.4f MB (%.1f%%), delta_max=%.3e -> %s"
          % (mode, report["size_mb_fp32"], report["size_mb_out"],
             100.0 * report["size_mb_out"] / max(report["size_mb_fp32"], 1e-9),
             delta, report["status"].upper()))
    if delta > DELTA_WARN:
        print("[quantize] WARN: delta_max %.3e > %.2f; accuracy policy is decided upstream"
              % (delta, DELTA_WARN), file=sys.stderr)
    return EXIT_OK


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Quantize an ONNX classifier (dynamic/static/fp16) and self-check on CPU.")
    ap.add_argument("--input", required=True, help="fp32 ONNX model")
    ap.add_argument("--out", required=True, help="output ONNX model path")
    ap.add_argument("--mode", required=True, choices=["dynamic", "static", "fp16"])
    ap.add_argument("--calib-dir", default=None,
                    help="image directory for --mode static (recursive)")
    ap.add_argument("--calib-n", type=int, default=200,
                    help="number of calibration images (default 200)")
    ap.add_argument("--report", default=None, help="JSON report path")
    args = ap.parse_args(argv)
    try:
        return quantize(args.input, args.out, args.mode, args.calib_dir,
                        args.calib_n, args.report)
    except QuantError as exc:
        print("[quantize] ERROR: %s" % exc, file=sys.stderr)
        return EXIT_FAIL
    except Exception as exc:  # noqa: BLE001 - contract: any failure -> exit 2
        print("[quantize] ERROR: unexpected failure: %s: %s"
              % (type(exc).__name__, exc), file=sys.stderr)
        traceback.print_exc()
        return EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
