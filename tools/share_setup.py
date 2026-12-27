"""生成/查看分享配置：访问口令、会话密钥、启动方式与分享文案。

用法::
    python tools/share_setup.py            # 首次生成或读取已有配置
    python tools/share_setup.py --reset    # 轮换口令（旧会话仍有效直至过期/密钥不变）
    python tools/share_setup.py --host 0.0.0.0 --days 90
"""
from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "share.local.json"
ACCESS = ROOT / "artifacts" / "share" / "access.txt"
ALPHA = "abcdefghjkmnpqrstuvwxyz23456789"


def _token(n: int = 4) -> str:
    return "".join(secrets.choice(ALPHA) for _ in range(n))


def _password() -> str:
    return f"wood-{_token()}-{_token()}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="轮换访问口令")
    ap.add_argument("--days", type=int, default=30, help="登录会话有效天数（滑动续期）")
    ap.add_argument("--port", type=int, default=5195)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 配合隧道；0.0.0.0 用于局域网直连")
    args = ap.parse_args(argv)
    cfg = {}
    if CFG.is_file():
        try:
            cfg = json.loads(CFG.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    if args.reset or not cfg.get("password"):
        cfg["password"] = _password()
    if not cfg.get("session_secret"):
        cfg["session_secret"] = secrets.token_urlsafe(48)
    cfg["session_days"] = max(1, min(int(args.days), 365))
    cfg["port"] = int(args.port)
    cfg["host"] = args.host
    CFG.parent.mkdir(parents=True, exist_ok=True)
    CFG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ACCESS.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "轻量化垃圾投放引导系统 · 分享访问\n"
        "====================================\n"
        f"访问口令：{cfg['password']}\n"
        f"登录有效期：{cfg['session_days']} 天（每次使用自动续期）\n"
        f"本机地址：http://127.0.0.1:{cfg['port']}/login\n"
        "启动（本机）：在 D:\\wood 下运行\n"
        "  D:\\wood\\_venv\\gpu313\\Scripts\\python.exe tools\\start_shared.py\n"
        "\n"
        "公网长期入口：需要在 Cloudflare Named Tunnel / 自建服务器上把 https 域名转发到本端口，\n"
        "再使用 deploy 目录中的配置（详见 docs/62_长期访问与分享方案.md）。\n"
        "\n"
        "分享给导师/同学的话术：\n"
        "  老师/同学你好，这是我的毕设系统访问入口（请勿公开转发口令）：\n"
        "  地址：<https://你的域名>/login\n"
        f"  访问口令：{cfg['password']}\n"
        "  进去后可以试用「识别」「审核台（可按类别筛选队列）」「统计」「模型」，\n"
        "  页面右上角「提建议」可直接反馈，感谢！\n"
    )
    ACCESS.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
