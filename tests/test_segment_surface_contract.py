"""MCP/overview surface cannot bypass the shared segment view contract."""

from types import SimpleNamespace
from unittest.mock import Mock

from tests.test_segment_endpoint_contract import payload


def configure(monkeypatch, dims):
    import sec_mcp.graph.segments
    import sec_mcp.sec_client
    from sec_mcp import fmp_client
    from sec_mcp.surface import fundamentals as f

    forbidden = Mock(side_effect=AssertionError("Unproved fallback must not run"))
    monkeypatch.setattr(f, "extract_financials", forbidden)
    monkeypatch.setattr(fmp_client, "get_geo_segments", forbidden)
    monkeypatch.setattr(fmp_client, "get_product_segments", forbidden)
    monkeypatch.setattr(
        sec_mcp.sec_client,
        "get_sec_client",
        lambda: SimpleNamespace(resolve_cik=lambda *a, **k: "0000000123"),
    )
    monkeypatch.setattr(sec_mcp.graph.segments, "get_dimensional_segments", lambda *a, **k: dims)
    return f, forbidden


def test_surface_uses_source_percentage_without_annual_denominator(monkeypatch):
    f, forbidden = configure(monkeypatch, payload())
    out = f._segments_block("TEST", "quarterly")
    assert [r["pct"] for r in out["product"]] == [60, 40]
    assert out["geographic"] == [] and out["segmentSeries"] is None
    forbidden.assert_not_called()


def test_unproved_surface_is_empty_chart_with_explicit_partial_facts(monkeypatch):
    d = payload()
    d["source_meta"]["viewChecks"]["product"]["chartEligible"] = False
    d["verifiedFacts"] = {"segments": d["segments"]}
    f, forbidden = configure(monkeypatch, d)
    out = f._segments_block("TEST", "quarterly")
    assert out["product"] == [] and out["geographic"] == [] and out["segmentSeries"] is None
    assert len(out["verifiedFacts"]["product"]) == 2
    assert all(r["pct"] is None and not r["chartEligible"] for r in out["verifiedFacts"]["product"])
    forbidden.assert_not_called()
