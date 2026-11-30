from types import SimpleNamespace

import pandas as pd
import pytest

from sec_mcp.core.filing_policy import reviewed_filing_policy
from sec_mcp.core.fx import convert_metrics_to_usd, detect_currency
from sec_mcp.sec_client import SECClient, _financial_period_end


def test_dual_currency_requires_declared_metadata_not_frequency():
    df = pd.DataFrame([
        {"concept": "Revenue", "units": "USD", "value": 20},
        {"concept": "Revenue", "units": "MYR", "value": 90},
        *[{"concept": f"Convenience{i}", "units": "USD", "value": 1} for i in range(20)],
    ])
    assert detect_currency(df, strict=True) is None
    df.attrs["reporting_currency"] = "MYR"
    assert detect_currency(df, strict=True) == "MYR"
    df.attrs["reporting_currency"] = "EUR"
    assert detect_currency(df, strict=True) is None


def test_currency_unit_aliases_and_nonmonetary_facts():
    df = pd.DataFrame({"unit": ["iso4217:eur", "ISO4217_eur", "EUR/shares", "shares", "pure"]})
    assert detect_currency(df, strict=True) == "EUR"
    assert detect_currency(pd.DataFrame({"units": ["shares", "pure"]}), strict=True) is None
    assert detect_currency(pd.DataFrame({"units": ["KGM", "kWh", "BBL"]}), strict=True) is None


def _statement_frame():
    frame = pd.DataFrame([
        {"concept": "Assets", "units": "USD", "start": None, "end": "2025-12-31", "accn": "filing"},
        {"concept": "Revenues", "units": "USD", "start": "2025-01-01", "end": "2025-12-31", "accn": "filing"},
        {"concept": "NetIncomeLoss", "units": "USD", "start": "2025-01-01", "end": "2025-12-31", "accn": "filing"},
        {"concept": "ShareBasedCompensationArrangementByShareBasedPaymentAwardOptionsOutstandingWeightedAverageExercisePrice",
         "units": "ILS/shares", "start": None, "end": "2025-12-31", "accn": "filing"},
    ])
    frame.attrs.update(period_end="2025-12-31", accession="filing", form_type="10-K")
    return frame


def test_currency_uses_statement_context_not_note_currency_frequency():
    frame = _statement_frame()
    repeated = pd.concat([frame, *[frame.iloc[[-1]]] * 40], ignore_index=True)
    repeated.attrs = frame.attrs.copy()
    assert detect_currency(repeated, strict=True) == "USD"


def test_currency_context_excludes_prior_dates_and_acquisition_stubs():
    frame = _statement_frame()
    other = pd.DataFrame([
        {"concept": "Assets", "units": "EUR", "start": None, "end": "2024-12-31", "accn": "filing"},
        {"concept": "Revenues", "units": "EUR", "start": "2025-09-01", "end": "2025-12-31", "accn": "filing"},
    ])
    combined = pd.concat([frame, other], ignore_index=True)
    combined.attrs = frame.attrs.copy()
    assert detect_currency(combined, strict=True) == "USD"


def test_currency_context_still_rejects_dual_convenience_columns():
    frame = _statement_frame()
    convenience = frame.iloc[:3].copy()
    convenience["units"] = "MYR"
    combined = pd.concat([frame, convenience], ignore_index=True)
    combined.attrs = frame.attrs.copy()
    assert detect_currency(combined, strict=True) is None
    partial_native = combined[~(combined["concept"].eq("NetIncomeLoss")
                               & combined["units"].eq("MYR"))].copy()
    assert detect_currency(partial_native, strict=True) is None


def test_currency_requires_consistent_cross_statement_evidence():
    frame = _statement_frame()
    frame.loc[frame["concept"].eq("Assets"), "units"] = "EUR"
    assert detect_currency(frame, strict=True) is None
    balance_only = frame.iloc[[0, 3]].copy()
    assert detect_currency(balance_only, strict=True) is None


def test_fx_preserves_share_counts_and_ratios_but_converts_eps(monkeypatch):
    monkeypatch.setattr("sec_mcp.core.fx.get_fx_rate", lambda *_: 0.25)
    source = {"revenue": 100, "weighted_shares_basic": 40, "weighted_shares_diluted": 45,
              "shares_outstanding": 42, "net_margin": 0.1, "eps_basic": 2, "eps_diluted": 1.9}
    result, rate = convert_metrics_to_usd(source, "MYR")
    assert result == {**source, "revenue": 25, "eps_basic": 0.5, "eps_diluted": 0.475}
    assert rate == 0.25
    assert source["revenue"] == 100


@pytest.mark.parametrize("rate", [float("nan"), float("inf"), -1, 0])
def test_invalid_fx_cannot_create_published_values(monkeypatch, rate):
    monkeypatch.setattr("sec_mcp.core.fx.get_fx_rate", lambda *_: rate)
    result, used = convert_metrics_to_usd({"revenue": 100}, "EUR")
    assert result == {"revenue": 100}
    assert used is None


def test_reviewed_policy_is_metadata_bound_to_the_exact_filing():
    acc = "0001185185-26-001520"
    policy = reviewed_filing_policy("0001876766", acc)
    assert policy["revenue_concept"] == "RevenueFromContractWithCustomerIncludingAssessedTax"
    assert "value" not in policy
    assert policy["evidence_url"].startswith("https://www.sec.gov/Archives/")
    assert reviewed_filing_policy("1989930", acc) == {}
    assert reviewed_filing_policy("1876766", "0001185185-27-001520") == {}


def test_period_anchor_excludes_post_year_end_transaction_and_share_dates():
    df = pd.DataFrame([
        {"concept": "Assets", "start": None, "end": "2025-12-31"},
        {"concept": "Liabilities", "start": None, "end": "2025-12-31"},
        {"concept": "Revenues", "start": "2025-01-01", "end": "2025-12-31"},
        {"concept": "Cash", "start": None, "end": "2026-01-13"},
        {"concept": "CommonStockSharesOutstanding", "start": None, "end": "2026-01-26"},
    ])
    assert _financial_period_end(df, "10-K") == pd.Timestamp("2025-12-31")
    assert _financial_period_end(df.sample(frac=1, random_state=3), "10-K") == pd.Timestamp("2025-12-31")


def test_period_anchor_does_not_choose_more_complete_comparative_year():
    df = pd.DataFrame([
        {"concept": c, "start": None, "end": end}
        for end, concepts in [("2024-12-31", ["Assets", "Liabilities", "Equity"]),
                              ("2025-12-31", ["Assets", "Liabilities"])]
        for c in concepts
    ] + [{"concept": "Revenue", "start": f"{year}-01-01", "end": f"{year}-12-31"}
         for year in [2024, 2025]])
    assert _financial_period_end(df, "20-F") == pd.Timestamp("2025-12-31")


def test_submissions_report_date_takes_precedence_over_fact_guess(monkeypatch):
    facts = pd.DataFrame([
        {"concept": "Assets", "start": None, "end": pd.Timestamp("2026-01-13"),
         "filed": pd.Timestamp("2026-06-04"), "accn": "case", "form": "10-K"},
        {"concept": "Liabilities", "start": None, "end": pd.Timestamp("2026-01-13"),
         "filed": pd.Timestamp("2026-06-04"), "accn": "case", "form": "10-K"},
    ])
    client = SECClient.__new__(SECClient)
    monkeypatch.setattr(client, "get_facts_dataframe", lambda *_, **__: facts)
    monkeypatch.setattr(client, "resolve_cik", lambda *_: "1879403")
    monkeypatch.setattr(client, "_get_submissions", lambda *_: {
        "filings": {"recent": {"accessionNumber": ["case"], "reportDate": ["2025-12-31"]}}})
    assert client.get_periodic_filings("ANY")[0].report_date == "2025-12-31"


def test_old_numerical_cache_keys_are_not_reused(tmp_path, monkeypatch):
    from sec_mcp import disk_cache
    from sec_mcp.extraction_version import EXTRACTION_VERSION
    from sec_mcp.supabase_cache import _cache_key

    monkeypatch.setattr(disk_cache, "CACHE_DIR", tmp_path)
    old = tmp_path / "EXAMPLE" / "0001_26_000001.json"
    old.parent.mkdir()
    old.write_text('{"data":{"metrics":{"revenue":123}},"cached_at":9999999999}')
    assert disk_cache.get("EXAMPLE", "0001-26-000001") is None
    assert old.exists()
    for kind in ["financials", "product_segments", "geo_segments", "quarter_metrics", "sec_income_history_v2"]:
        assert _cache_key("EXAMPLE", kind).startswith(EXTRACTION_VERSION + "|")
    assert _cache_key("EXAMPLE", "section_business") == "EXAMPLE|section_business|annual||"


def test_bulk_reads_and_coverage_exclude_old_numerical_cache(monkeypatch):
    from sec_mcp.commerce import bulk
    from sec_mcp.extraction_version import EXTRACTION_VERSION
    from sec_mcp.supabase_cache import _cache_key

    calls = []

    class Query:
        def table(self, name):
            calls.append(("table", name))
            return self

        def __getattr__(self, method):
            def record(*args, **kwargs):
                calls.append((method, args, kwargs))
                if method == "execute":
                    return SimpleNamespace(data=[], count=0)
                return self
            return record

    monkeypatch.setattr(bulk, "_client", Query)
    assert bulk._fetch_cached_rows(["example"], "financials", "annual") == {}
    assert ("in_", ("cache_key", [_cache_key("example", "financials", "annual")]), {}) in calls
    calls.clear()
    assert bulk.covered_tickers() == []
    prefix_filter = ("like", ("cache_key", f"{EXTRACTION_VERSION}|%"), {})
    assert prefix_filter in calls
    calls.clear()
    assert bulk.coverage_report()["coverage"] == {"annualFundamentals": 0, "ttmMetrics": 0, "quarterMetrics": 0}
    assert calls.count(prefix_filter) == 3
