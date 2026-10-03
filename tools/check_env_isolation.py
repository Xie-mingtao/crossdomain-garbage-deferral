"""Verify conda env 'wood' isolation (ASCII-only output, conda-run safe)."""
import importlib
import site
import sys

ok = True
print("executable     :", sys.executable)
print("prefix         :", sys.prefix)
print("ENABLE_USER_SITE:", site.ENABLE_USER_SITE)
print("USER_SITE      :", site.USER_SITE)
print()

for m in ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "torch", "torchvision",
          "onnx", "onnxruntime", "onnxscript", "uncertainty_toolbox", "flask", "PIL", "yaml"]:
    try:
        mod = importlib.import_module(m)
        path = str(getattr(mod, "__file__", "?"))
        leaked = ("Roaming" in path) or ("AppData" in path)
        if leaked:
            ok = False
        print(f"  {m:20s} {'LEAK' if leaked else 'ok  '}  {path}")
    except Exception as exc:                                     # noqa: BLE001
        ok = False
        print(f"  {m:20s} FAIL  {type(exc).__name__}: {exc}")

print()
print("ISOLATION:", "PASS" if ok else "FAIL")
