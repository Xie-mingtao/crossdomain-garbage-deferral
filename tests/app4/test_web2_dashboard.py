"""tests/app4：M12 Dashboard v2（app/web2/index.html）静态验收。

覆盖任务硬约束：
  1. 零 CDN —— 无任何 http(s) 外链、无 script/link/@import/@font-face、SVG 不带 xmlns；
  2. 深色玻璃拟态 token、深石墨底色与两枚极光光斑（Obsidian Lab 主题，见 docs\31 §14）；
  3. 四类语义色冻结（可回收物 #2563EB / 有害垃圾 #DC2626 / 厨余垃圾 #16A34A / 其他垃圾 #6E7A93）；
  4. 字号层级 12/13/15/17/22/34、tabular-nums、圆角与间距尺度；
  5. 12 列栅格 + 1120 / 760 断点；五面板与关键元素 id；
  6. 未知态主标签「无法识别 · 待人工补充」且模型猜测降级为次要 chip；
  7. 多目标检测框与逐项列表；
  8. ?demo=1 离线演示模式（四个样例覆盖 accept / accept_memory / 多目标 / unknown）。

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
def test_glassmorphism_tokens(html: str) -> None:
    assert "rgba(255,255,255,.045)" in html, "玻璃卡底色 token 缺失"
    assert "backdrop-filter:blur(18px) saturate(140%)" in html, "玻璃模糊 token 缺失"
    assert "rgba(255,255,255,.10)" in html, "玻璃 1px 亮边 token 缺失"
    assert "-webkit-backdrop-filter:blur(18px) saturate(140%)" in html
    assert "--glass:rgba(255,255,255,.045)" in html


def test_background_and_glow_spots(html: str) -> None:
    assert "--bg:#06080D" in html
    assert "#12E0F0" in html, "橙色低饱和光斑缺失"
    assert "#6D5EF8" in html, "蓝色低饱和光斑缺失"
    assert "radial-gradient" in html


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


def test_accent_scales_and_info_blue(html: str) -> None:
    for color in ("#2E1D06", "#B45309", "#F59E0B", "#FBBF24", "#FCD34D"):
        assert color in html, "琥珀阶缺失 " + color
    assert "--info:#3B82F6" in html, "信息蓝 token 缺失"
    assert "--info:" in html


def test_type_scale_tokens(html: str) -> None:
    for size in (12, 13, 15, 17, 22, 34):
        assert ("--fs-" + str(size) + ":" + str(size) + "px") in html, "字号层级缺失 " + str(size)
    for weight in (400, 500, 600, 700):
        assert ("--fw-" + str(weight // 100)) in html, "字重 token 缺失 " + str(weight)


def test_numbers_use_tabular_numerals(html: str) -> None:
    assert "tabular-nums" in html
    assert ".mono{" in html and "font-variant-numeric:tabular-nums" in html


def test_radii_and_spacing_scale(html: str) -> None:
    assert "--r-card:20px" in html, "卡片圆角必须 20px"
    assert "--r-chip:999px" in html, "chip 圆角必须 999px"
    assert "--r-btn:14px" in html, "按钮圆角必须 14px"
    for step in (4, 8, 12, 16, 24, 32):
        assert ("--s" + str(step) + ":" + str(step) + "px") in html, "间距尺度缺失 " + str(step)


def test_neumorphism_is_scoped_to_buttons_ring_and_toggles(html: str) -> None:
    assert "--neu:" in html, "新拟态 token 缺失"
    assert "var(--neu)" in rule_body(html, ".btn{"), "新拟态应作用于按钮"
    assert "var(--neu)" in rule_body(html, ".toggle-track{"), "新拟态应作用于开关轨道"
    assert "var(--neu)" in rule_body(html, ".cat{"), "四类按钮应使用新拟态底座"
    assert ".ring-base{" in html and ".ring-base-hl{" in html, "进度环需要新拟态底座"
    assert "var(--neu)" not in rule_body(html, ".glass{"), "玻璃卡不得混入新拟态阴影"
    assert "var(--neu)" not in rule_body(html, ".card{"), "卡片不得混入新拟态阴影"


# ------------------------------------------------------------------- 布局
def test_twelve_column_grid_and_breakpoints(html: str) -> None:
    assert "grid-template-columns:repeat(12,minmax(0,1fr))" in html, "需要 12 列栅格（minmax(0,1fr) 防溢出）"
    assert "@media (max-width:1119px)" in html, "缺 <1120px 断点"
    assert "@media (max-width:760px)" in html, "缺 <760px 单列断点"
    assert "@media (max-width:760px){" in html and "grid-template-columns:1fr" in html
    assert "min-height:100dvh" in html


def test_five_panels_with_required_spans(html: str) -> None:
    for panel in ("cardUpload", "cardResult", "cardResearch", "cardReview", "cardStats"):
        assert attr("id", panel) in html, "缺少面板 " + panel
    assert "glass card span4" in html
    assert "glass card span7" in html
    assert "glass card span5" in html


KEY_IDS = (
    "topbar", "statusPill", "statusDot", "statusText", "chips", "modeToggle",
    "demoBanner", "caseBar",
    "drop", "fileInput", "preview", "demoArt", "boxLayer", "boxTags", "stageEmpty",
    "runBtn", "clearBtn", "uploadNotice",
    "resultBadge", "badgeValue", "badgeEn", "ringValue", "ringText",
    "fineName", "fineTopk", "guessRow", "guessText", "decisionReason",
    "guideTitle", "guideSteps", "guideBin",
    "detectBlock", "detectList", "nItems", "boxesToggle", "correctBtn", "resultHint",
    "decisionBadge", "rawTop1Chip", "dualBars", "entropyValue", "tValue",
    "tauConf", "tauEnt", "tPre", "tFwd", "tTotal",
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


def test_tech_cyan_scale_present(html: str) -> None:
    """科技青阶：主强调色（按钮 / 聚焦环 / 校准条 / 热力图）。"""
    for color in ("#0E7490", "#06B6D4", "#22D3EE", "#A5F3FC", "--a4:#22D3EE"):
        assert color in html, "科技青阶缺失 " + color


def test_panel3_three_state_bars_are_side_by_side(html: str) -> None:
    """面板③ 三态条必须逐类横向并列（三根并排），不再上下堆叠。"""
    assert ".c6-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))" in html, \
        "三态条需三列并排栅格"
    assert 'class="c6"' in html and "c6-v" in html, "缺少逐类三态行结构"
    assert ".dual-row{" not in html, "旧的上下堆叠双条结构应已移除"
    assert "bar-fill--raw" in html and "bar-fill--src" in html and "bar-fill--oracle" in html


def test_no_redundant_prose_blocks(html: str) -> None:
    """删冗余说明：口径长段 / 逐指标长解释 / 读法段不得回归。"""
    assert "scope-tag" not in html, "冗余口径长段不得回归"
    assert "tech-hint" not in html, "冗余「读法」段不得回归"
    assert "metric-h" in html, "温度拟合值行仍需保留（metric-h）"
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
        "research6", "raw_top1", "calibrated_probs", "entropy", "timing_ms",
        "preprocess", "forward", "total", "n_prototypes",
    ):
        assert field in html, "契约字段未引用：" + field
    for route in ("/classify", "/review", "/review/stats", "/classifier_card", "/predict"):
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

