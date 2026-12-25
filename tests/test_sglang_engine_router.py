"""
SGLangEngine HTTP contracts the fully-async path depends on.

1. get_weight_version reads /model_info, because SGLang 0.5.18+ answers /get_weight_version with a
   404 deprecation, and still falls back to the dedicated endpoint on older servers.
2. Router registration is confirmed against GET /workers and retried: the router accepts the POST
   and adds the worker in a background job that can fail afterwards without telling anyone.
3. SGLang 1.0 refuses the management endpoints without the admin key, and accepts weight updates
   only inside a begin/end session.
"""

from types import SimpleNamespace

import pytest

engine_module = pytest.importorskip("slime.backends.sglang_utils.sglang_engine")


class _Response:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        return self._body

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f"HTTP {self.status_code}")


def _engine():
    engine = object.__new__(engine_module.SGLangEngine)
    engine.node_rank = 0
    engine.server_host, engine.server_port = "h", 1
    engine.router_ip, engine.router_port = "r", 2
    engine.args = SimpleNamespace(rollout_health_check_timeout=5)
    return engine


def test_weight_version_from_model_info(monkeypatch):
    calls = []

    def get(url, timeout=None):
        calls.append(url)
        return _Response(200, {"weight_version": "7", "model_path": "m"})

    monkeypatch.setattr(engine_module.requests, "get", get)
    assert _engine().get_weight_version() == "7"
    assert calls == ["http://h:1/model_info"]


def test_weight_version_falls_back_to_legacy_endpoint(monkeypatch):
    def get(url, timeout=None):
        if url.endswith("/model_info"):
            return _Response(200, {"model_path": "m"})
        return _Response(200, {"weight_version": "3"})

    monkeypatch.setattr(engine_module.requests, "get", get)
    assert _engine().get_weight_version() == "3"


def test_router_registration_retries_a_failed_background_job(monkeypatch):
    """
    The first background job fails silently; the worker appears only after the second POST.
    """
    posts, listed = [], []

    def post(url, json=None):
        posts.append(json["url"])
        return _Response(202, {"status": "accepted"})

    def get(url, timeout=None):
        listed.append(len(posts))
        workers = [{"url": "http://h:1"}] if len(posts) >= 2 else [{"url": "http://other:1"}]
        return _Response(200, {"workers": workers})

    monkeypatch.setattr(engine_module.requests, "post", post)
    monkeypatch.setattr(engine_module.requests, "get", get)
    monkeypatch.setattr(engine_module.time, "sleep", lambda _: None)
    _engine()._add_worker_to_router("http://h:1", {"url": "http://h:1"}, attempts=3, wait=0.05)
    assert posts == ["http://h:1", "http://h:1"]


def test_router_registration_gives_up(monkeypatch):
    monkeypatch.setattr(engine_module.requests, "post", lambda url, json=None: _Response(202, {}))
    monkeypatch.setattr(engine_module.requests, "get", lambda url, timeout=None: _Response(200, {"workers": []}))
    monkeypatch.setattr(engine_module.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="did not add"):
        _engine()._add_worker_to_router("http://h:1", {"url": "http://h:1"}, attempts=2, wait=0.01)


def test_management_requests_carry_the_admin_key(monkeypatch):
    calls = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append((url.rsplit("/", 1)[1], json, headers))
        return _Response(200, {"success": True, "message": "Success"})

    monkeypatch.setattr(engine_module.requests, "post", post)
    engine = _engine()
    engine.args.sglang_admin_api_key = "k"
    engine.begin_weight_update()
    engine.pause_generation()
    engine.end_weight_update()
    assert [endpoint for endpoint, _, _ in calls] == ["begin_weight_update", "pause_generation", "end_weight_update"]
    assert calls[0][1] == {"selector": "all"}
    assert all(headers == {"Authorization": "Bearer k"} for _, _, headers in calls)


def test_no_admin_key_sends_no_authorization(monkeypatch):
    headers_sent = []
    monkeypatch.setattr(
        engine_module.requests,
        "post",
        lambda url, json=None, headers=None, timeout=None: headers_sent.append(headers) or _Response(200, {}),
    )
    _engine().continue_generation()
    assert headers_sent == [{}]


def test_validate_args_makes_an_admin_key_per_run():
    arguments = pytest.importorskip("slime.backends.sglang_utils.arguments")
    if not hasattr(arguments.ServerArgs, "admin_api_key"):
        pytest.skip("this SGLang has no admin key")

    def args(key):
        return SimpleNamespace(
            sglang_admin_api_key=key, sglang_pp_size=1, sglang_dp_size=1, rollout_num_gpus_per_engine=2
        )

    first, second, given = args(None), args(None), args("mine")
    for namespace in (first, second, given):
        arguments.validate_args(namespace)
    assert first.sglang_admin_api_key and first.sglang_admin_api_key != second.sglang_admin_api_key
    assert given.sglang_admin_api_key == "mine"
