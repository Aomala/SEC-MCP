"""Actual imported route objects through ASGI; no network, cache writes or startup warmup."""

import importlib
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_segment_endpoint_contract import payload


@pytest.fixture
def route_client(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network call in segment route test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    chat = importlib.import_module("sec_mcp.chat_app")
    cache = importlib.import_module("sec_mcp.supabase_cache")
    sec = importlib.import_module("sec_mcp.sec_client")
    segments = importlib.import_module("sec_mcp.graph.segments")
    read = Mock(return_value=None)
    write = Mock()
    extract = Mock(return_value=None)
    resolver = Mock(return_value="0000000123")
    monkeypatch.setattr(cache, "get_cached", read)
    monkeypatch.setattr(cache, "set_cached", write)
    monkeypatch.setattr(sec, "get_sec_client", lambda: SimpleNamespace(resolve_cik=resolver))
    monkeypatch.setattr(segments, "get_dimensional_segments", extract)
    # Use the route objects actually registered by chat_app. An isolated ASGI
    # application deliberately omits production auth/startup warming; neither
    # is modified by this test or the segment patch.
    app = FastAPI()
    app.router.routes.extend(
        route
        for route in chat.app.router.routes
        if getattr(route, "path", None) in {"/api/segments/{ticker}", "/api/geo-revenue/{ticker}"}
    )
    return TestClient(app), read, write, extract, resolver


def test_actual_route_invalid_period_is_400_without_cache_io(route_client):
    client, read, write, extract, resolver = route_client
    response = client.get("/api/segments/TEST?period=bogus")
    assert response.status_code == 400
    read.assert_not_called()
    write.assert_not_called()
    extract.assert_not_called()
    resolver.assert_not_called()


def test_actual_route_verified_payload_writes_canonical_period(route_client):
    client, read, write, extract, resolver = route_client
    extract.return_value = payload()
    response = client.get("/api/segments/TEST?period=quarterly")
    assert response.status_code == 200
    data = response.json()
    assert [row["value"] for row in data["segments"]] == [60, 40]
    resolver.assert_called_once_with("TEST", prefer_current=True)
    extract.assert_called_once_with("TEST", form_type="10-Q")
    write.assert_called_once_with("TEST", "product_segments", data, "quarter")


def test_actual_route_unavailable_payload_never_writes(route_client):
    client, read, write, extract, resolver = route_client
    response = client.get("/api/geo-revenue/TEST?period=quarter")
    assert response.status_code == 200
    assert response.json()["geographic_segments"] == []
    assert response.json()["meta"]["availability"] == "unavailable"
    write.assert_not_called()
