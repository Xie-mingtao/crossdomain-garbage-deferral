"""tests/app4：/classify 的 scene 参数与社区/分拣线响应回显（集成测试）。

用微型 ONNX + Flask test client 走真实 /classify，而不是只检查 HTML 字符串：
- 缺省/显式 line → scene.mode=line、audience=operator；
- form 或 query 的 scene=community → mode=community、audience=resident；
- 非法 scene 回落为 line；
- 两种模式都返回 dispatch.action（社区页只渲染 guidance，分拣线看板渲染 dispatch；
  服务端统一返回，前端按场景取舍）。微型测试模型无细类头时 guidance 为 None，
  这是既有降级路径，不在本文件断言 guidance 内容。
"""

from __future__ import annotations

import io

import pytest

from tests.app4._helpers4 import app_config, c4_config, jpg, make_client, tiny_onnx_logits_emb


@pytest.fixture(scope="module")
def onnx4(tmp_path_factory):
    d = tmp_path_factory.mktemp("onnx4scene")
    return tiny_onnx_logits_emb(d / "tiny4.onnx", classes=4)


@pytest.fixture()
def client(onnx4, tmp_path):
    return make_client(app_config(tmp_path, c4_config(tmp_path, onnx4)))


def _post(client, scene=None, query=False):
    data = {"image": (io.BytesIO(jpg((12, 200, 90))), "a.jpg")}
    url = "/classify"
    if scene is not None:
        if query:
            url += "?scene=" + scene
        else:
            data["scene"] = scene
    return client.post(url, data=data, content_type="multipart/form-data")


def test_scene_defaults_to_line(client):
    r = _post(client)
    assert r.status_code == 200
    body = r.get_json()
    assert body["scene"] == {"mode": "line", "audience": "operator"}
    assert body["dispatch"]["action"] in ("sort", "temp_zone")


def test_scene_community_in_form_is_echoed(client):
    r = _post(client, "community")
    assert r.status_code == 200
    body = r.get_json()
    assert body["scene"] == {"mode": "community", "audience": "resident"}
    assert body["dispatch"]["action"] in ("sort", "temp_zone")


def test_scene_community_in_query_is_echoed(client):
    r = _post(client, "community", query=True)
    assert r.status_code == 200
    assert r.get_json()["scene"] == {"mode": "community", "audience": "resident"}


def test_scene_line_explicit_and_invalid_fallback(client):
    for value, query in (("line", False), ("LINE", True), ("bogus", False), ("", True)):
        r = _post(client, value, query=query)
        assert r.status_code == 200, (value, query)
        assert r.get_json()["scene"] == {"mode": "line", "audience": "operator"}, (value, query)
