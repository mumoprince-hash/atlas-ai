from atlas.net import DEFAULT_HEADERS, system_proxies


def test_system_proxy_honours_environment_override(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://example.invalid:8080")
    assert system_proxies().get("https") == "http://example.invalid:8080"


def test_default_user_agent_looks_like_a_browser():
    # Several public providers (Yahoo) reject non-browser user agents.
    assert DEFAULT_HEADERS["User-Agent"].startswith("Mozilla/5.0")
