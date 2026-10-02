"""环境校验：确认 D1 安装结果与来源，检查 user-site 双环境隐患。"""
import importlib
import sys

print("python:", sys.version.split()[0])
print("prefix:", sys.prefix)
print()
mods = ["numpy", "scipy", "sklearn", "matplotlib", "pandas", "torch",
        "torchvision", "onnx", "onnxruntime", "uncertainty_toolbox", "pytest"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        ver = str(getattr(mod, "__version__", "?"))
        path = str(getattr(mod, "__file__", "?"))
        if "Roaming" in path:
            loc = "USER-SITE"
        elif "anaconda3" in path.lower():
            loc = "anaconda"
        else:
            loc = "other"
        print(f"  {m:22s} {ver:16s} [{loc}]")
    except Exception as e:
        print(f"  {m:22s} IMPORT FAIL: {type(e).__name__}: {e}")

print()
import numpy as np
print("numpy ABI check (np.float64 is float):", np.float64 is float)
try:
    print("numpy deprecated alias np.float:", hasattr(np, "float"))
except Exception as e:
    print("alias check error:", e)
