"""以登录保护模式启动服务：读取 configs/share.local.json 并设置环境变量。

用法::
    python tools/start_shared.py
    python tools/start_shared.py --cookie-secure 1   # 在 HTTPS 反向代理/隧道后
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "share.local.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CFG))
    ap.add_argument("--app-config", default="configs/app_lite.yaml")
    ap.add_argument("--cookie-secure", default=os.environ.get("WOOD_COOKIE_SECURE", "0"))
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        print("缺少 configs/share.local.json，请先运行 python tools/share_setup.py", file=sys.stderr)
        return 2
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    os.environ["WOOD_ACCESS_PASSWORD"] = str(cfg.get("password") or "")
    os.environ["WOOD_SESSION_DAYS"] = str(cfg.get("session_days") or 30)
    os.environ["WOOD_SESSION_SECRET"] = str(cfg.get("session_secret") or "")
    os.environ["WOOD_COOKIE_SECURE"] = "1" if str(args.cookie_secure) in ("1", "true", "yes") else "0"
    if not os.environ["WOOD_ACCESS_PASSWORD"]:
        print("分享配置里的 password 为空，请重新运行 share_setup.py", file=sys.stderr)
        return 2
    os.chdir(ROOT)
    sys.argv = ["app.serve", "--config", args.app_config,
                "--host", str(cfg.get("host") or "127.0.0.1"), "--port", str(cfg.get("port") or 5195)]
    from app.serve import main as serve_main
    return int(serve_main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
