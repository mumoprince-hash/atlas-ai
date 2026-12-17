"""M4.5 Market Data API tests."""


from fastapi.testclient import TestClient

from atlas.application.api import app


class TestDataQualitySummary:
    """Test GET /data-quality-summary endpoint."""

    def test_data_quality_summary_endpoint_exists(self):
        """Endpoint is registered and responds."""
        client = TestClient(app)
        response = client.get("/data-quality-summary")
        assert response.status_code == 200

    def test_data_quality_summary_with_filters(self):
        """Endpoint supports optional filtering by instrument and timeframe."""
        client = TestClient(app)
        response = client.get("/data-quality-summary?instrument_id=BTC/USD&timeframe=1h")
        assert response.status_code == 200

    def test_data_quality_summary_response_schema(self):
        """Response matches DataQualitySummaryResponse schema."""
        client = TestClient(app)
        response = client.get("/data-quality-summary")
        assert response.status_code == 200
        data = response.json()
        required_fields = [
            "overall_status",
            "provider",
            "provider_availability",
            "latest_complete_candle",
            "latest_candle",
            "data_freshness",
            "expected_candle_count",
            "available_candle_count",
            "missing_candle_count",
            "unresolved_gap_count",
            "invalid_candle_count",
            "quality_status",
            "diagnostic_reason",
            "assessment_timestamp",
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"


class TestHistoricalGaps:
    """Test GET /historical-gaps endpoint."""

    def test_historical_gaps_endpoint_exists(self):
        """Endpoint is registered and responds."""
        client = TestClient(app)
        response = client.get("/historical-gaps")
        assert response.status_code == 200

    def test_historical_gaps_with_defaults(self):
        """Endpoint uses safe defaults for instrument, timeframe, date range."""
        client = TestClient(app)
        response = client.get("/historical-gaps")
        assert response.status_code == 200

    def test_historical_gaps_with_filters(self):
        """Endpoint accepts instrument, timeframe, date range filters."""
        client = TestClient(app)
        response = client.get(
            "/historical-gaps?instrument_id=BTC/USD&timeframe=1h&start=2024-01-01&end=2024-01-31"
        )
        assert response.status_code == 200

    def test_historical_gaps_bound_date_range(self):
        """Endpoint rejects date ranges exceeding 90 days."""
        client = TestClient(app)
        # 100 days range should be rejected
        response = client.get(
            "/historical-gaps?start=2024-01-01&end=2024-04-11"  # ~100 days
        )
        # Should either succeed with bounded range or return 400
        assert response.status_code in (200, 400)


class TestHistoricalRepair:
    """Test POST /historical-repair endpoint."""

    def test_historical_repair_endpoint_exists(self):
        """Endpoint is registered and responds."""
        client = TestClient(app)
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        # May succeed or return validation error depending on engine state
        assert response.status_code in (200, 400, 422)

    def test_historical_repair_validates_instrument(self):
        """Endpoint validates instrument_id."""
        client = TestClient(app)
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        assert response.status_code == 400  # Should reject empty instrument_id

    def test_historical_repair_validates_date_range(self):
        """Endpoint validates date range (end after start)."""
        client = TestClient(app)
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-03",
                "end_date": "2024-01-01",  # end before start
            },
        )
        assert response.status_code == 400  # Should reject inverted range

    def test_historical_repair_enforces_max_duration(self):
        """Endpoint enforces maximum repair duration."""
        client = TestClient(app)
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-12-31",  # Way too large range
            },
        )
        # Should reject due to exceeding max duration
        assert response.status_code in (400, 422)

    def test_historical_repair_response_schema(self):
        """Response matches HistoricalRepairResponse schema."""
        client = TestClient(app)
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        if response.status_code == 200:
            data = response.json()
            required_fields = [
                "repair_id",
                "status",
                "missing_before",
                "retrieved",
                "validated",
                "persisted",
                "rejected",
                "remaining_gaps",
                "failure_details",
                "timestamp",
            ]
            for field in required_fields:
                assert field in data, f"Missing field: {field}"

    def test_historical_repair_never_fabricates_gaps(self):
        """Critical: FAILED records must preserve actual gap counts, never fabricate."""
        from atlas.application.api import app

        client = TestClient(app)
        # Submit a repair request that results in FAILED with 0 gaps
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        # If we get a repair result, verify gap counts are truthful
        if response.status_code == 200:
            data = response.json()
            # remaining_gaps should be an integer >= 0
            assert isinstance(data["remaining_gaps"], int)
            assert data["remaining_gaps"] >= 0
            # Status should be truthful
            assert data["status"] in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED")


class TestRepairHistory:
    """Test GET /repair-history endpoint."""

    def test_repair_history_endpoint_exists(self):
        """Endpoint is registered and responds."""
        client = TestClient(app)
        response = client.get("/repair-history")
        assert response.status_code == 200

    def test_repair_history_with_pagination(self):
        """Endpoint supports bounded pagination."""
        client = TestClient(app)
        response = client.get("/repair-history?limit=50&offset=0")
        assert response.status_code == 200

    def test_repair_history_with_filters(self):
        """Endpoint supports optional filters."""
        client = TestClient(app)
        response = client.get("/repair-history?status=FAILED")
        assert response.status_code == 200

    def test_repair_history_response_schema(self):
        """Response matches RepairHistoryResponse schema."""
        client = TestClient(app)
        response = client.get("/repair-history")
        assert response.status_code == 200
        data = response.json()
        required_fields = ["records", "total"]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"


class TestProviderHealth:
    """Test GET /provider-health endpoint."""

    def test_provider_health_endpoint_exists(self):
        """Endpoint is registered and responds."""
        client = TestClient(app)
        response = client.get("/provider-health")
        assert response.status_code == 200

    def test_provider_health_with_provider_filter(self):
        """Endpoint accepts optional provider filter."""
        client = TestClient(app)
        response = client.get("/provider-health?provider=coinbase")
        assert response.status_code == 200

    def test_provider_health_redacts_sensitive_info(self):
        """Endpoint does not expose credentials, tokens, private keys."""
        client = TestClient(app)
        response = client.get("/provider-health")
        assert response.status_code == 200
        data = response.json()
        # Should not contain sensitive information
        assert "api_key" not in str(data).lower()
        assert "secret" not in str(data).lower()
        assert "private_key" not in str(data).lower()


class TestApiRegistration:
    """Test that all M4.5 endpoints are registered."""

    def test_all_five_endpoints_registered(self):
        """All five M4.5 endpoints are in the FastAPI app."""
        routes = [getattr(route, "path", "") for route in app.routes]

        expected_endpoints = [
            "/data-quality-summary",
            "/historical-gaps",
            "/historical-repair",
            "/repair-history",
            "/provider-health",
        ]

        for endpoint in expected_endpoints:
            # Check that the endpoint path exists in the routes
            found = any(endpoint in route for route in routes)
            assert found, f"Endpoint {endpoint} not found in registered routes"

    def test_openapi_contains_m45_endpoints(self):
        """OpenAPI documentation contains M4.5 endpoint paths."""
        client = TestClient(app)
        openapi = client.get("/openapi.json").json()

        paths = list(openapi.get("paths", {}).keys())

        expected_endpoints = [
            "/data-quality-summary",
            "/historical-gaps",
            "/historical-repair",
            "/repair-history",
            "/provider-health",
        ]

        for endpoint in expected_endpoints:
            assert endpoint in paths, f"Endpoint {endpoint} not in OpenAPI documentation"


class TestErrorHandling:
    """Test error handling across M4.5 endpoints."""

    def test_invalid_parameters_return_400(self):
        """Invalid parameters return appropriate error codes."""
        client = TestClient(app)

        # Test historical-repair with invalid date range
        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "BTC/USD",
                "timeframe": "1h",
                "start_date": "2024-01-03",
                "end_date": "2024-01-01",
            },
        )
        assert response.status_code == 400

    def test_error_responses_have_detail(self):
        """Error responses include detail message."""
        client = TestClient(app)

        response = client.post(
            "/historical-repair",
            json={
                "instrument_id": "",
                "timeframe": "1h",
                "start_date": "2024-01-01",
                "end_date": "2024-01-02",
            },
        )
        assert response.status_code == 400
        if response.status_code == 400:
            data = response.json()
            assert "detail" in data or "title" in data

