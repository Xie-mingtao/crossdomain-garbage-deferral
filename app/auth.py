"""长期访问登录：访问口令 + 30 天滑动会话 + 受保护路由门禁。

启用方式（见 tools/start_shared.py）::

    WOOD_ACCESS_PASSWORD=...  python tools/start_shared.py
    WOOD_SESSION_DAYS=30      # 可选，默认 30 天
    WOOD_COOKIE_SECURE=1      # 走 HTTPS 时设为 1
    WOOD_SESSION_SECRET=...   # 可选；否则持久化到 artifacts/auth/session_secret.txt

未设置 WOOD_ACCESS_PASSWORD 时认证关闭，保证既有测试/离线演示不受影响。
"""
from __future__ import annotations

import hmac
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path
from urllib.parse import quote

from flask import Flask, jsonify, redirect, render_template_string, request, session

ROOT = Path(__file__).resolve().parents[1]
WEB2 = Path(__file__).resolve().parent / "web2"
SECRET_FILE = ROOT / "artifacts" / "auth" / "session_secret.txt"

# 这些路由需要登录；/community、/classify、/feedback、/healthz 保持公开。
PROTECTED_EXACT = {"/dashboard", "/", "/legacy", "/classifier_card", "/model_card", "/feedback/list"}
PROTECTED_PREFIXES = ("/review/",)
_API_PATHS = {"/classifier_card", "/model_card", "/feedback/list"}

_LOGIN_FAILS: dict[str, list[float]] = {}


def auth_enabled() -> bool:
    return bool((os.environ.get("WOOD_ACCESS_PASSWORD") or "").strip())


def session_days() -> int:
    try:
        return max(1, min(int(os.environ.get("WOOD_SESSION_DAYS") or 30), 365))
    except ValueError:
        return 30


def _password() -> str:
    return (os.environ.get("WOOD_ACCESS_PASSWORD") or "").strip()


def _session_secret() -> str:
    env = (os.environ.get("WOOD_SESSION_SECRET") or "").strip()
    if env:
        return env
    SECRET_FILE.parent.mkdir(parents=True, exist_ok=True)
    if SECRET_FILE.is_file():
        s = SECRET_FILE.read_text(encoding="utf-8").strip()
        if s:
            return s
    s = secrets.token_urlsafe(48)
    SECRET_FILE.write_text(s, encoding="utf-8")
    return s


def _safe_next(raw: str | None) -> str:
    if not raw or not raw.startswith("/") or raw.startswith("//") or "\\" in raw:
        return "/dashboard"
    return raw


def install_auth(app: Flask) -> bool:
    """安装登录页、退出与门禁；返回是否启用。未设置口令时只注册占位路由。"""
    enabled = auth_enabled()
    app.extensions["wood_auth_enabled"] = enabled
    if not enabled:
        @app.get("/login")
        def _login_off():
            return redirect("/dashboard")

        @app.get("/logout")
        def _logout_off():
            return redirect("/dashboard")

        @app.get("/auth/status")
        def _auth_status_off():
            return jsonify({"enabled": False, "session_days": 0})

        return False

    days = session_days()
    app.secret_key = _session_secret()
    app.config.update(
        SESSION_COOKIE_NAME="wood_session",
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=(os.environ.get("WOOD_COOKIE_SECURE", "0") == "1"),
        PERMANENT_SESSION_LIFETIME=timedelta(days=days),
        SESSION_REFRESH_EACH_REQUEST=True,
    )

    def _login_html(error: str = "", nxt: str = "/dashboard", status: int = 200):
        tpl = (WEB2 / "login.html").read_text(encoding="utf-8")
        return render_template_string(tpl, error=error, next=_safe_next(nxt), days=days), status

    @app.before_request
    def _auth_gate():
        if session.get("wood_auth") is True:
            return None
        path = request.path
        protected = (path in PROTECTED_EXACT) or any(path.startswith(p) for p in PROTECTED_PREFIXES)
        if not protected:
            return None
        if path.startswith("/review/") or path in _API_PATHS:
            return jsonify({"error": {"code": "auth_required",
                                      "message": "请先登录后再访问此数据。", "login_url": "/login"}}), 401
        nxt = request.full_path if request.query_string else request.path
        return redirect("/login?next=" + quote(nxt, safe="/"))

    @app.get("/login")
    def login_page():
        if session.get("wood_auth") is True:
            return redirect(_safe_next(request.args.get("next")))
        return _login_html("", request.args.get("next") or "/dashboard")

    @app.post("/login")
    def login_submit():
        nxt = request.form.get("next") or "/dashboard"
        ip = ((request.headers.get("X-Forwarded-For") or request.remote_addr or "?")
              .split(",")[0].strip())
        now = time.time()
        fails = [t for t in _LOGIN_FAILS.get(ip, []) if now - t < 600]
        if len(fails) >= 8:
            _LOGIN_FAILS[ip] = fails
            return _login_html("尝试次数过多，请 10 分钟后再试。", nxt, 429)
        pwd = (request.form.get("password") or "").strip()
        if pwd and hmac.compare_digest(pwd.encode("utf-8"), _password().encode("utf-8")):
            _LOGIN_FAILS.pop(ip, None)
            session.clear()
            session["wood_auth"] = True
            session.permanent = True
            return redirect(_safe_next(nxt))
        fails.append(now)
        _LOGIN_FAILS[ip] = fails
        return _login_html("口令不正确，请重新输入。", nxt, 401)

    @app.get("/logout")
    def logout():
        session.clear()
        return redirect("/login")

    @app.get("/auth/status")
    def auth_status():
        return jsonify({"enabled": True, "session_days": days})

    return True
