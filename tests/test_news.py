"""Tests for the RSS news ingest (pure parser + local HTTP server + API)."""
from __future__ import annotations

import http.server
import threading

import pytest
from fastapi.testclient import TestClient

from atlas.application.api import app
from atlas.market_data import news as news_mod


RSS_FIXTURE = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>First headline</title>
      <link>https://example.com/1</link>
      <pubDate>Mon, 01 Jan 2026 00:00:00 GMT</pubDate>
      <description>First summary</description>
    </item>
    <item>
      <title>Second headline</title>
      <link>https://example.com/2</link>
      <pubDate>Tue, 02 Jan 2026 00:00:00 GMT</pubDate>
      <description>Second summary</description>
    </item>
  </channel>
</rss>
"""


def test_parse_rss_extracts_items():
    items = news_mod.parse_rss(RSS_FIXTURE, source="Test")
    assert len(items) == 2
    assert items[0]["title"] == "First headline"
    assert items[0]["source"] == "Test"
    for it in items:
        assert it["link"].startswith("https://")
        assert it["summary"]


def test_parse_empty_returns_empty():
    assert news_mod.parse_rss("") == []


def test_paginate():
    items = [{"i": i} for i in range(105)]
    page1 = news_mod.paginate(items, page=1, page_size=50)
    assert page1["total"] == 105 and page1["pages"] == 3
    assert len(page1["items"]) == 50
    page3 = news_mod.paginate(items, page=3, page_size=50)
    assert len(page3["items"]) == 5


def test_fetch_all_fails_closed_on_bad_feeds():
    # Unroutable host + nonsense → must return [] not raise.
    out = news_mod.fetch_all(feeds=(("Bad", "http://127.0.0.1:9/feed"),))
    assert out == []


def test_news_endpoint_with_local_feed():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = RSS_FIXTURE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/rss+xml")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = TestClient(app)
        resp = client.get(f"/elite/news?feed=http://127.0.0.1:{port}/feed")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 2
        assert body["items"][0]["title"] == "First headline"
    finally:
        server.shutdown()
        server.server_close()


def test_news_endpoint_default_returns_2xx():
    # Live feeds may be unreachable in CI; endpoint must never 5xx.
    client = TestClient(app)
    resp = client.get("/elite/news")
    assert resp.status_code == 200
    assert "items" in resp.json()
