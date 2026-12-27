"""Personalized recommendation feed tests."""

from __future__ import annotations

from atlas.application.api import app
from fastapi.testclient import TestClient


def _mock_read(**kwargs):
    return {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "live": True,
        "universe_size": 2,
        "scanned": 2,
        "count": 2,
        "actionable_count": 2,
        "providers": {},
        "equity": 10_000.0,
        "risk_pct": 0.005,
        "recommendations": [
            {"symbol": "BTC/USD", "asset_class": "crypto", "confidence": 0.7, "side": "long"},
            {"symbol": "EUR/USD", "asset_class": "forex", "confidence": 0.65, "side": "short"},
        ],
        "skipped": [],
        "no_trade": [],
    }


def test_personalized_filters_by_profile(monkeypatch) -> None:
    import atlas.markets.recommendations as rec_mod

    monkeypatch.setattr(rec_mod, "recommend", _mock_read)
    monkeypatch.setattr("atlas.markets.track_record.persist_predictions", lambda *a, **k: 0)

    # Force a crypto-only profile for user "default".
    store = app_state_trader_store()
    store.update("default", markets=["crypto"], instruments=[])

    client = TestClient(app)
    r = client.get("/elite/recommendations", params={"personalized": "true", "record": "false"})
    assert r.status_code == 200
    body = r.json()
    symbols = {i["symbol"] for i in body["recommendations"]}
    assert "EUR/USD" not in symbols
    assert "BTC/USD" in symbols
    assert body["personalized"] is True


def app_state_trader_store():
    from atlas.application.api import app_state

    return app_state.trader_profile_store
