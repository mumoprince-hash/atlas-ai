"""Tests for the LLM provider (env contract, HTTP contract, stub fallback)."""
from __future__ import annotations

import http.server
import json
import socket
import threading
import time

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.intelligence.llm import (
    LlmConfig,
    LlmProvider,
    LlmUnavailable,
    config_from_env,
    parse_strategy_response,
    stub_strategy_response,
)
from atlas.intelligence.llm import provider as provmod


def test_config_from_env_requires_all_three(monkeypatch):
    for var in ("ATLAS_LLM_BASE_URL", "ATLAS_LLM_MODEL", "ATLAS_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert config_from_env() is None
    monkeypatch.setenv("ATLAS_LLM_BASE_URL", "https://example.com/v1")
    assert config_from_env() is None  # still missing model + key
    monkeypatch.setenv("ATLAS_LLM_MODEL", "gpt-x")
    monkeypatch.setenv("ATLAS_LLM_API_KEY", "secret")
    cfg = config_from_env()
    assert cfg is not None
    assert cfg.base_url == "https://example.com/v1" and cfg.model == "gpt-x"


def test_provider_unavailable_without_config():
    p = LlmProvider(None)
    assert p.available() is False
    assert p.model is None
    with pytest.raises(LlmUnavailable):
        p.complete("hi")


def test_complete_uses_injected_post_fn():
    captured: dict = {}

    def post_fn(url, payload, headers):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        return {"choices": [{"message": {"content": "hello world"}}]}

    p = LlmProvider(LlmConfig(base_url="https://x/v1", model="m", api_key="k"), post_fn=post_fn)
    assert p.complete("prompt") == "hello world"
    assert captured["url"].endswith("/chat/completions")
    assert captured["payload"]["model"] == "m"
    assert captured["headers"]["Authorization"] == "Bearer k"


def test_complete_malformed_response_raises():
    def post_fn(url, payload, headers):
        return {"unexpected": "shape"}

    p = LlmProvider(LlmConfig("https://x/v1", "m", "k"), post_fn=post_fn)
    with pytest.raises(LlmUnavailable):
        p.complete("prompt")


def test_real_local_http_roundtrip(monkeypatch):
    """Prove the httpx path speaks the OpenAI-compatible contract (real local TCP)."""
    # Bypass any corporate/system HTTP proxy for the loopback request.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    seen: dict = {}

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def serve() -> None:
        conn, _ = srv.accept()
        try:
            data = b""
            while b"\r\n\r\n" not in data:
                data += conn.recv(4096)
            head, _, rest = data.partition(b"\r\n\r\n")
            content_length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    content_length = int(line.split(b":", 1)[1].strip())
            while len(rest) < content_length:
                rest += conn.recv(4096)
            req_line = head.split(b"\r\n", 1)[0].decode("ascii", "replace")
            seen["path"] = req_line.split(" ")[1] if " " in req_line else ""
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"authorization:"):
                    seen["auth"] = line.split(b":", 1)[1].strip().decode("ascii", "replace")
            payload = json.dumps({"choices": [{"message": {"content": "live-response"}}]}).encode()
            response = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: " + str(len(payload)).encode() + b"\r\n"
                b"Connection: close\r\n\r\n" + payload
            )
            conn.sendall(response)
        finally:
            conn.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        p = LlmProvider(LlmConfig(f"http://127.0.0.1:{port}/v1", "m", "k"))
        assert p.complete("hi") == "live-response"
        assert seen["path"] == "/v1/chat/completions"
        assert seen["auth"] == "Bearer k"
    finally:
        srv.close()
        thread.join(timeout=2)


def test_stub_parse_roundtrip():
    doc = parse_strategy_response(stub_strategy_response(symbol="BTC/USD", side="sell"))
    assert doc["decision"]["symbol"] == "BTC/USD"
    assert doc["decision"]["side"] == "sell"
    assert "metrics" in doc and "gates" in doc


def test_parse_tolerates_prose_wrapper():
    text = "Sure, here is the strategy:\n```json\n" + stub_strategy_response() + "\n```\nDone."
    doc = parse_strategy_response(text)
    assert doc.get("decision", {}).get("side") in ("buy", "sell")


def test_parse_empty_returns_error():
    assert "parse_error" in parse_strategy_response("")


def test_status_endpoint_honest(monkeypatch):
    from atlas.broker import reset_default_registry

    monkeypatch.delenv("ATLAS_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("ATLAS_LLM_MODEL", raising=False)
    monkeypatch.delenv("ATLAS_LLM_API_KEY", raising=False)
    # The host .env may seed broker keys; clear them so the unconfigured path
    # is exercised deterministically (honest status reflects real config).
    for _broker_var in (
        "ATLAS_KRAKEN_API_KEY",
        "ATLAS_KRAKEN_API_SECRET",
        "ATLAS_KRAKEN_BASE_URL",
        "ATLAS_COINBASE_API_KEY",
        "ATLAS_COINBASE_API_SECRET",
        "ATLAS_COINBASE_PASSPHRASE",
        "ATLAS_COINBASE_SANDBOX_BASE_URL",
    ):
        monkeypatch.delenv(_broker_var, raising=False)
    monkeypatch.delenv("WHOP_API_KEY", raising=False)
    provmod._reset_default_provider()
    reset_default_registry()
    try:
        client = TestClient(app)
        resp = client.get("/elite/status")
        assert resp.status_code == 200
        body = resp.json()
        assert body["llm_available"] is False  # no key configured
        assert body["broker_status"] == "unconfigured"
        assert body["paper_trading"] == "available"
    finally:
        reset_default_registry()
