"""Offline behavioral tests of the staged production endpoint guard."""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "staged_segment_contract", ROOT / "src/sec_mcp/graph/segment_contract.py"
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def payload():
    rows = [
        dict(
            segment=name,
            value=value,
            pct=value,
            currency="USD",
            periodStart="2026-04-01",
            periodEnd="2026-06-30",
            periodBasis="quarterly",
            sourceAxis="srt_ProductOrServiceAxis",
            sourceConcept="us-gaap_Revenues",
            sourceMember="issuer_" + name + "Member",
            sourceContexts=["ctx-" + name],
            remainingDimensions={},
            sourceEntityCik="0000000123",
        )
        for name, value in [("One", 60), ("Two", 40)]
    ]
    view = dict(
        status="available",
        reconciles=True,
        chartEligible=True,
        structuralProof={"status":"proved","axis":"srt_ProductOrServiceAxis","concept":"us-gaap_Revenues","roleURIs":["https://issuer.example/SegmentRevenue"],"selectedMembers":["issuer_OneMember","issuer_TwoMember"]},
        currency="USD",
        periodStart="2026-04-01",
        periodEnd="2026-06-30",
        periodBasis="quarterly",
        axis="srt_ProductOrServiceAxis",
        concept="us-gaap_Revenues",
        totalRevenue=100,
        roundingTolerance=1,
    )
    return dict(
        segments=rows,
        source_meta=dict(
            issuerCik="0000000123",
            extractorVersion="segments-context-v5",
            periodBasis="quarterly",
            periodStart="2026-04-01",
            periodEnd="2026-06-30",
            reportDate="2026-06-30",
            accession="exact-accession",
            currency="USD",
            segmentsAxis="product",
            viewChecks={"product": view},
        ),
    )


def test_proven_payload_round_trip():
    out = contract.verified_segment_payload(
        payload(), "RENAMED", "quarter", "segments", expected_cik="0000000123"
    )
    assert out["ticker"] == "RENAMED" and [r["value"] for r in out["segments"]] == [
        60,
        40,
    ]


@pytest.mark.parametrize(
    "field,value",
    [
        ("extractorVersion", None),
        ("periodBasis", "annual"),
        ("periodStart", "2026-01-01"),
        ("periodEnd", "2026-03-31"),
        ("reportDate", "2026-09-30"),
        ("accession", None),
        ("currency", "u_USD"),
        ("segmentsAxis", "unknown"),
        ("issuerCik", "999"),
    ],
)
def test_bad_metadata_rejected(field, value):
    d = payload()
    d["source_meta"][field] = value
    assert (
        contract.verified_segment_payload(
            d, "TEST", "quarter", "segments", expected_cik="0000000123"
        )
        is None
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("pct", 99),
        ("pct", None),
        ("value", float("nan")),
        ("value", True),
        ("value", 700),
        ("currency", "EUR"),
        ("periodStart", "2026-01-01"),
        ("periodBasis", "annual"),
        ("sourceContexts", []),
        ("sourceContexts", "not-a-list"),
        ("sourceContexts", [""]),
        ("sourceContexts", [None]),
        ("sourceEntityCik", "999"),
        ("sourceMember", None),
        ("remainingDimensions", {"other": "subtotal"}),
        ("sourceConcept", "different"),
    ],
)
def test_wrong_row_or_unproved_scope_rejected(field, value):
    d = payload()
    d["segments"][0][field] = value
    assert (
        contract.verified_segment_payload(
            d, "TEST", "quarter", "segments", expected_cik="0000000123"
        )
        is None
    )


def test_duplicate_members_fail_closed():
    d = payload()
    d["segments"][1]["sourceMember"] = d["segments"][0]["sourceMember"]
    assert (
        contract.verified_segment_payload(
            d, "TEST", "quarter", "segments", expected_cik="0000000123"
        )
        is None
    )


def endpoint_namespace():
    tree = ast.parse((ROOT / "src/sec_mcp/chat_app.py").read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in {"_seg_cache_fresh", "_verified_segment_response"}
    ]
    ns = {"HTTPException": HTTPException, "log": SimpleNamespace(warning=Mock())}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "staged-chat-routes", "exec"),
        ns,
    )
    return ns


def invoke(cached, dims, period="quarter", identity="0000000123"):
    cache = SimpleNamespace(get_cached=Mock(return_value=cached), set_cached=Mock())
    extractor = Mock(return_value=dims)
    package = ModuleType("sec_mcp")
    package.supabase_cache = cache
    graph = ModuleType("sec_mcp.graph")
    segments = ModuleType("sec_mcp.graph.segments")
    segments.get_dimensional_segments = extractor
    client = ModuleType("sec_mcp.sec_client")
    client.get_sec_client = lambda: SimpleNamespace(
        resolve_cik=Mock(
            side_effect=identity if isinstance(identity, Exception) else None,
            return_value=identity,
        )
    )
    mods = {
        "sec_mcp.sec_client": client,
        "sec_mcp": package,
        "sec_mcp.graph": graph,
        "sec_mcp.graph.segments": segments,
        "sec_mcp.graph.segment_contract": contract,
    }
    with patch.dict(sys.modules, mods):
        result = endpoint_namespace()["_verified_segment_response"](
            "tEsT", period, geographic=False
        )
    return result, cache, extractor


def test_legacy_cached_ytd_is_not_returned_or_rewritten():
    result, cache, extractor = invoke(
        {
            "segments": [{"value": 999}],
            "source": "sec_xbrl_dimensions",
            "meta": {"currency": "USD", "segmentsAxis": "product"},
        },
        None,
    )
    assert result["segments"] == [] and result["meta"]["availability"] == "unavailable"
    extractor.assert_called_once_with("TEST", form_type="10-Q")
    cache.set_cached.assert_not_called()


def test_valid_fresh_quarter_is_cached_in_canonical_quarter_period():
    result, cache, extractor = invoke(None, payload(), period="quarterly")
    assert [r["value"] for r in result["segments"]] == [60, 40]
    cache.get_cached.assert_called_once_with("TEST", "product_segments", "quarter")
    cache.set_cached.assert_called_once_with("TEST", "product_segments", result, "quarter")


def test_verified_cache_hit_avoids_extraction():
    cached = contract.verified_segment_payload(
        payload(), "TEST", "quarter", "segments", expected_cik="0000000123"
    )
    result, cache, extractor = invoke(cached, None)
    assert result is cached
    extractor.assert_not_called()
    cache.set_cached.assert_not_called()


def test_invalid_period_does_not_touch_cache_or_extractor():
    with pytest.raises(HTTPException) as ex:
        invoke(None, payload(), period="bogus")
    assert ex.value.status_code == 400


def test_routes_no_longer_have_unverified_annual_or_fmp_fallback():
    source = (ROOT / "src/sec_mcp/chat_app.py").read_text()
    block = source[
        source.index("def _seg_cache_fresh(") : source.index('@app.get("/api/financials-history/')
    ]
    assert (
        "extract_financials(" not in block
        and "fmp_client" not in block
        and "_parse_geo_from_filing_text" not in block
    )


def test_cached_other_ticker_is_never_returned():
    cached = contract.verified_segment_payload(
        payload(), "OTHER", "quarter", "segments", expected_cik="0000000123"
    )
    result, cache, extractor = invoke(cached, None)
    assert result["ticker"] == "TEST" and result["segments"] == []
    extractor.assert_called_once()
    cache.set_cached.assert_not_called()


def test_cached_other_issuer_is_never_returned():
    cached = contract.verified_segment_payload(
        payload(), "TEST", "quarter", "segments", expected_cik="0000000123"
    )
    result, cache, extractor = invoke(cached, None, identity="999")
    assert result["segments"] == []
    extractor.assert_called_once()
    cache.set_cached.assert_not_called()


@pytest.mark.parametrize("identity", [None, "unknown", ValueError("unknown ticker")])
def test_unresolved_identity_never_reads_writes_or_extracts(identity):
    result, cache, extractor = invoke(None, payload(), identity=identity)
    assert result["segments"] == [] and "identity" in result["meta"]["reason"]
    cache.get_cached.assert_not_called()
    cache.set_cached.assert_not_called()
    extractor.assert_not_called()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(source_meta="bad"),
        lambda p: p["source_meta"].update(viewChecks=[]),
        lambda p: p["source_meta"].update(viewChecks={"product": "bad"}),
        lambda p: p["source_meta"].update(segmentsAxis=[]),
        lambda p: p.update(segments=[None]),
    ],
)
def test_malformed_cached_structure_fails_closed(mutation):
    p = payload()
    mutation(p)
    assert (
        contract.verified_segment_payload(p, "TEST", "quarter", "segments", expected_cik="123")
        is None
    )
