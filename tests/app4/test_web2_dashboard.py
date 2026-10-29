"""tests/app4：M12 Dashboard v3（app/web2/index.html）静态验收。

覆盖任务硬约束：
  1. 零 CDN —— 无任何 http(s) 外链、无 script/link/@import/@font-face、SVG 不带 xmlns；
  2. 浅色极简瑞士风 token：浅底 + 深翡翠单强调 + 轻玻璃（仅顶栏与结果卡）；
  3. 四类语义色冻结（可回收物 #2563EB / 有害垃圾 #DC2626 / 厨余垃圾 #16A34A / 其他垃圾 #6E7A93）；
  4. 字号层级 12/13/15/17/22/34、tabular-nums、圆角 20/999/14 与间距 4/8/12/16/24/32；
  5. 12 列栅格 + 1120 / 760 断点；五面板与关键元素 id；
  6. 面板③ 由六类研究面板替换为「模型与性能」（run_id / 骨干 / 体积 / P95 / 标定 / 级联）；
  7. 未知态主标签「无法识别 · 待人工补充」且模型猜测降级为次要 chip；
  8. 多目标检测框与逐项列表；
  9. ?demo=1 离线演示模式（四个样例覆盖 accept / accept_memory / 多目标 / unknown）；
 10. 平直按钮（无渐变）与极轻阴影。

全部为静态检查：不启动 Flask、不依赖浏览器、不发起网络请求。
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = ROOT / "app" / "web2" / "index.html"

Q = chr(34)          # 引号常量：避免在源码里堆叠转义


def q(text: str) -> str:
    return Q + text + Q


def attr(name: str, value: str) -> str:
    return name + "=" + q(value)


def rule_body(text: str, selector: str) -> str:
    """取 CSS 规则体（从 selector 到其后第一个右花括号）。"""
    start = text.index(selector)
    end = text.index("}", start)
    return text[start:end]


@pytest.fixture(scope="module")
def html() -> str:
    assert HTML_PATH.is_file(), "Dashboard 未部署：" + str(HTML_PATH)
    return HTML_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def script(html: str) -> str:
    parts = html.split("<script>", 1)
    assert len(parts) == 2, "缺少内联 <script>"
    return parts[1].split("</script>", 1)[0]


# ------------------------------------------------------------------ 零 CDN
def test_no_external_resource_references(html: str) -> None:
    assert "http://" not in html, "页面不得出现任何 http:// URL（含注释）"
    assert "https://" not in html, "页面不得出现任何 https:// URL（含注释）"
    assert not re.search(r"<script[^>]+src\s*=", html, re.I), "不得外链脚本"
    assert not re.search(r"<link\b", html, re.I), "不得外链样式/字体"
    assert not re.search(r"<img[^>]+src\s*=\s*" + q("http"), html, re.I)
    assert "@import" not in html
    assert "@font-face" not in html
    assert "xmlns" not in html, "内联 SVG 无需 xmlns（那会引入 http URL）"
    assert not re.search(r"url\(\s*[^)]*//", html, re.I), "CSS 不得引用远程资源"


def test_single_self_contained_style_and_script(html: str) -> None:
    assert html.count("<style>") == 1 and html.count("</style>") == 1
    assert html.count("<script>") == 1 and html.count("</script>") == 1
    assert html.count("<body>") == 1 and html.count("</body>") == 1
    assert html.count("</html>") == 1


# --------------------------------------------------------------- 设计 token
def test_light_glass_tokens(html: str) -> None:
    assert "--glass:rgba(255,255,255,.62)" in html, "轻玻璃底色 token 缺失"
    assert "backdrop-filter:blur(18px) saturate(140%)" in html, "玻璃模糊 token 缺失"
    assert "-webkit-backdrop-filter:blur(18px) saturate(140%)" in html, "需要 Safari 前缀"
    assert "rgba(255,255,255,.85)" in html, "玻璃 1px 亮边 token 缺失"


def test_background_and_glow_spots(html: str) -> None:
    assert "--bg:#F6F7F5" in html
    assert "#EAF3EE" in html, "浅绿光斑缺失"
    assert "#EEF2FA" in html, "浅蓝光斑缺失"
    assert "radial-gradient" in html


def test_light_surface_and_ink_tokens(html: str) -> None:
    for token in ("--surface:#FFFFFF", "--ink:#101614", "--ink-2:#3F4A45",
                  "--muted:#6B7671", "--line:#E4E8E5"):
        assert token in html, "浅色基础 token 缺失：" + token


def test_brand_and_info_tokens(html: str) -> None:
    for token in ("--brand:#0E7C66", "--brand-soft:#D9F2EA", "--info:#2563EB"):
        assert token in html, "品牌 / 信息色 token 缺失：" + token
    for ink in ("--c-recyclable-ink:", "--c-hazardous-ink:", "--c-kitchen-ink:", "--c-residual-ink:"):
        assert ink in html, "语义色正文变体缺失：" + ink


SEMANTIC_COLORS = {
    "recyclable": "#2563EB",
    "hazardous": "#DC2626",
    "kitchen": "#16A34A",
    "residual": "#6E7A93",
}


@pytest.mark.parametrize("key,color", sorted(SEMANTIC_COLORS.items()))
def test_four_semantic_colors_are_frozen(html: str, key: str, color: str) -> None:
    assert color in html, "缺少语义色 " + color
    assert ("--c-" + key + ":" + color) in html, "语义色变量未冻结：" + key


def test_coarse_labels_are_exact(html: str) -> None:
    for label in ("可回收物", "有害垃圾", "厨余垃圾", "其他垃圾"):
        assert label in html
    for en in ("Recyclable", "Hazardous", "Kitchen", "Residual"):
        assert en in html


def test_type_scale_tokens(html: str) -> None:
    for size in (12, 13, 15, 17, 22, 34):
        assert ("--fs-" + str(size) + ":" + str(size) + "px") in html, "字号层级缺失 " + str(size)
    for weight in (400, 500, 600, 700):
        assert ("--fw-" + str(weight // 100)) in html, "字重 token 缺失 " + str(weight)
    assert "'Segoe UI'" in html and "'PingFang SC'" in html and "'Microsoft YaHei'" in html


def test_numbers_use_tabular_numerals(html: str) -> None:
    assert "tabular-nums" in html
    assert ".mono{" in html and "font-variant-numeric:tabular-nums" in html


def test_radii_and_spacing_scale(html: str) -> None:
    assert "--r-card:20px" in html, "卡片圆角必须 20px"
    assert "--r-chip:999px" in html, "chip 圆角必须 999px"
    assert "--r-btn:14px" in html, "按钮圆角必须 14px"
    for step in (4, 8, 12, 16, 24, 32):
        assert ("--s" + str(step) + ":" + str(step) + "px") in html, "间距尺度缺失 " + str(step)


def test_flat_buttons_soft_shadow_focus(html: str) -> None:
    """极简瑞士风：按钮不得使用渐变，阴影只有一档 0 1px 2px，聚焦环统一 2px 品牌色。"""
    btn = rule_body(html, ".btn{")
    assert "linear-gradient" not in btn, "按钮不得使用渐变"
    assert "0 1px 2px rgba(16,22,20,.04)" in html, "唯一允许的极轻阴影 token 缺失"
    assert "0 16px 34px" not in html, "不得使用重阴影"
    assert "outline:2px solid var(--brand)" in html, "聚焦环必须 2px 品牌色"
    assert "outline-offset:2px" in html
    assert "cursor:pointer" in html, "可点击元素需要 pointer"


# ------------------------------------------------------------------- 布局
def test_twelve_column_grid_and_breakpoints(html: str) -> None:
    assert "grid-template-columns:repeat(12,minmax(0,1fr))" in html, "需要 12 列栅格（minmax(0,1fr) 防溢出）"
    assert "max-width:1320px" in html, "栅格最大宽 1320px"
    assert "@media (max-width:1119px)" in html, "缺 <1120px 断点"
    assert "@media (max-width:760px){" in html, "缺 <760px 单列断点"
    assert "grid-template-columns:1fr" in html
    assert "min-height:100dvh" in html


def test_five_panels_with_required_spans(html: str) -> None:
    for panel in ("cardUpload", "cardResult", "cardModel", "cardReview", "cardStats"):
        assert attr("id", panel) in html, "缺少面板 " + panel
    assert "glass card span4" in html, "结果卡是唯一的玻璃内容卡（4 列）"
    assert "card span4" in html
    assert "card span7" in html
    assert "card span5" in html


KEY_IDS = (
    "topbar", "statusPill", "statusDot", "statusText", "chips", "modeToggle",
    "demoBanner", "caseBar",
    "drop", "fileInput", "preview", "demoArt", "boxLayer", "boxTags", "stageEmpty",
    "runBtn", "clearBtn", "uploadNotice",
    "resultBadge", "badgeValue", "badgeEn", "ringValue", "ringText",
    "fineName", "fineTopk", "guessRow", "guessText", "decisionReason",
    "guideTitle", "guideSteps", "guideBin",
    "detectBlock", "detectList", "nItems", "boxesToggle", "correctBtn", "resultHint",
    "decisionTag",
    "mRunId", "mBackbone", "mSize", "mP95", "mCalib", "mTau", "mEsc", "mTiming", "mCascade", "modelNote",
    "reviewNote", "reviewStatus", "catButtons", "fineSelect", "reviewerInput",
    "noteInput", "submitReview", "reloadQueue", "reviewMsg", "queueCount", "queueList",
    "statDefer", "statMem", "statRecovered", "statConfirmed", "confusionSvg", "coarseLegend",
)


def test_key_element_ids_present(html: str) -> None:
    missing = [item for item in KEY_IDS if attr("id", item) not in html]
    assert missing == [], "缺少关键元素 id：" + ", ".join(missing)


def test_four_coarse_category_buttons(html: str) -> None:
    for code in SEMANTIC_COLORS:
        assert ("data-c=" + q(code)) in html, "审核台缺少四类按钮 " + code
    assert html.count("class=" + q("cat")) >= 4


def test_panel3_is_model_and_performance(html: str) -> None:
    """面板③ 已由「六类弃权研究」替换为「模型与性能」，旧结构不得回归。"""
    assert "模型与性能" in html
    assert "cardResearch" not in html, "旧六类研究面板不得回归"
    assert "research6" not in html, "旧六类字段不得回归"
    assert "rawTop1Chip" not in html
    assert "dual-row" not in html
    assert ".c6-grid{" not in html
    for field in ("cascade", "escalated", "final_model", "teacher_label_zh",
                  "latency_p95_ms", "model_size_mb", "params_m"):
        assert field in html, "面板③ 契约字段未引用：" + field


def test_no_redundant_prose_blocks(html: str) -> None:
    """删冗余说明：口径长段 / 逐指标长解释 / 读法段不得回归。"""
    assert "scope-tag" not in html, "冗余口径长段不得回归"
    assert "tech-hint" not in html, "冗余「读法」段不得回归"
    assert "三步搬到可交互界面" not in html


# --------------------------------------------------------------- 关键交互
def test_unknown_state_primary_label_and_demoted_guess(html: str) -> None:
    assert "无法识别 · 待人工补充" in html, "未知态主标签必须为「无法识别 · 待人工补充」"
    assert "UNKNOWN_VALUE = " + q("无法识别 · 待人工补充") in html
    assert "模型猜测（已降级，仅供参考）" in html, "未知态必须把模型猜测降级为次要 chip"
    assert "guessRow" in html and "guessText" in html
    assert "decision_reason_zh" in html


def test_multi_object_boxes_and_list(html: str) -> None:
    assert attr("id", "boxLayer") in html, "需要 SVG 检测框图层"
    assert "preserveAspectRatio=" + q("none") in html, "检测框图层需归一化坐标映射"
    assert "dets.length < 2" in html, "多目标（>1）才叠加检测框"
    assert "detectList" in html and "n_items" in html
    assert "coarse4" in html and "score" in html


def test_demo_mode_offline_samples(html: str) -> None:
    assert "demo=1" in html, "需要 ?demo=1 离线演示模式"
    assert ("params.get(" + q("demo") + ")") in html
    assert "setDemo(true, " + q("offline") + ")" in html, "后端不可达时需自动降级为演示数据"
    assert "DEMO_CASES" in html and "DEMO_STATS" in html and "DEMO_QUEUE" in html
    for case in ("accept", "memory", "multi", "unknown"):
        assert re.search(r"^  " + case + r": \{", html, re.M), "缺少演示样例 " + case
    assert "accept_memory" in html


def test_static_snapshot_and_low_motion_mode(html: str) -> None:
    """?motion=0 静态快照模式：headless 截图与投屏需要可确定地关闭动效。"""
    assert "html.no-motion *" in html
    assert "animation:none !important" in html
    assert ("params.get(" + q("motion") + ")") in html
    assert "no-motion" in html
    assert "prefers-reduced-motion" in html, "需尊重系统低动效偏好"


def test_api_v2_contract_surface(html: str) -> None:
    for field in (
        "schema_version", "image_sha1", "coarse4", "label_zh", "conf", "probs",
        "fine", "topk", "decision_reason_zh", "accept_memory", "memory",
        "detections", "n_items", "guidance", "steps_zh", "bin_color",
        "timing_ms", "preprocess", "forward", "total", "n_prototypes",
        "run_id", "backbone", "calibrated", "tau_conf", "tau_ent",
        "cascade", "escalated", "final_model", "teacher_label_zh",
    ):
        assert field in html, "契约字段未引用：" + field
    for route in ("/classify", "/review", "/review/stats", "/classifier_card", "/model_card", "/healthz"):
        assert q(route) in html, "缺少接口引用 " + route
    assert "/review/queue?status=pending&limit=50" in html
    assert "/review/image/" in html
    assert attr("method", "POST") in html or q("POST") in html


def test_graceful_degradation_helpers(html: str) -> None:
    assert "function adaptClassify(" in html
    assert "function numOrNull(" in html
    assert "function esc(" in html, "需要转义助手，避免用户输入直插 DOM"
    assert "eval(" not in html
    assert "new Function(" not in html
    assert "document.write" not in html


# --------------------------------------------------------------- 结构一致性
def test_markup_and_script_balanced(html: str, script: str) -> None:
    for tag in ("section", "svg", "div", "style", "script", "select"):
        opened = len(re.findall("<" + tag + r"\b", html))
        closed = html.count("</" + tag + ">")
        assert opened == closed, tag + " 标签未闭合：" + str(opened) + " vs " + str(closed)
    assert script.count("{") == script.count("}")
    assert script.count("(") == script.count(")")
    assert script.count("[") == script.count("]")


def test_script_parses_with_node_when_available(script: str, tmp_path: Path) -> None:
    node = shutil.which("node")
    if not node:
        pytest.skip("node 不在 PATH，跳过 JS 语法检查")
    target = tmp_path / "dashboard.js"
    target.write_text(script, encoding="utf-8")
    proc = subprocess.run([node, "--check", str(target)], capture_output=True, text=True)
    assert proc.returncode == 0, "内联 JS 语法错误：" + proc.stderr[:400]


def test_novelty_gate_is_explained_in_the_evidence_block(html: str) -> None:
    """D-28：判为「无法识别」时，界面必须说明原因是**新颖度门**，而不是黑箱弃权。

    用户看不出原因，就会把「转人工」当成「系统坏了」。所以拒识理由必须显示在
    证据通道里，并且要带上最近邻相似度与门限两个数值。
    """
    assert "assertNote: d.assert_note || null" in html, "决策对象没有带出 assert_note"
    assert 'res.decision.assertNote === "novelty_below_threshold"' in html
    assert "新颖度门未通过" in html, "缺少新颖度门的可解释 chip"
    assert "novelty_cos: firstNum(" in html, "模型卡里的门限阈值没有接入界面"
    assert "&lt; 门限" in html, "chip 必须同时给出相似度与门限（不可只给结论）"
