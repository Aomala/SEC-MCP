"""Period and semantic contracts that must survive the upstream/integrity merge."""

from types import SimpleNamespace

import pandas as pd
import pytest

from sec_mcp import financials
from sec_mcp.xbrl_mappings import IndustryClass


def test_annual_capture_preserves_filed_q4_eps_cashflow_and_weighted_shares():
    rows = []
    for tag, annual, quarter, unit in [
        ("NetIncomeLoss", 800, 190, "USD"),
        ("EarningsPerShareBasic", 8, 1.82, "USD/shares"),
        ("WeightedAverageNumberOfSharesOutstandingBasic", 100, 104, "shares"),
        ("NetCashProvidedByUsedInOperatingActivities", 900, 211, "USD"),
    ]:
        rows.extend(
            [
                dict(
                    concept=tag,
                    value=annual,
                    units=unit,
                    start="2025-01-01",
                    end="2025-12-31",
                    accn="annual",
                ),
                dict(
                    concept=tag,
                    value=quarter,
                    units=unit,
                    start="2025-10-01",
                    end="2025-12-31",
                    accn="annual",
                ),
            ]
        )
    frame = pd.DataFrame(rows)
    frame.attrs.update(period_end="2025-12-31", accession="annual", reporting_currency="USD")
    source = {
        "net_income": "Net Income (Loss)",
        "eps_basic": "EPS (Basic)",
        "weighted_shares_basic": "Weighted Avg Shares (Basic)",
        "operating_cash_flow": "Operating Cash Flow",
    }
    result = financials._capture_three_month(
        frame,
        dict(net_income=800, eps_basic=8, weighted_shares_basic=100, operating_cash_flow=900),
        source,
        IndustryClass.STANDARD,
    )
    assert result["net_income"] == 190
    assert result["eps_basic"] == 1.82
    assert result["weighted_shares_basic"] == 104
    assert result["operating_cash_flow"] == 211


def test_q4_uses_direct_filed_nonadditive_values_and_flow_in_preference_to_subtraction(monkeypatch):
    annual = {
        "ticker_or_cik": "ANY",
        "fiscal_year": 2025,
        "period_type": "annual",
        "reporting_currency": "USD",
        "filing_info": {"report_date": "2025-12-31", "accession_number": "annual"},
        "metrics": {
            "revenue": 410,
            "net_income": 50,
            "eps_basic": 4.8,
            "weighted_shares_basic": 100,
        },
        "metrics_3m": {
            "revenue": 110,
            "net_income": 19,
            "eps_basic": 1.82,
            "weighted_shares_basic": 104,
        },
    }
    client = SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: [
            SimpleNamespace(accession_number="annual", report_date="2025-12-31")
        ]
    )
    monkeypatch.setattr(financials, "get_sec_client", lambda: client)
    monkeypatch.setattr(financials, "extract_financials", lambda *a, **k: annual)
    rows = [
        {
            "fiscal_year": 2025,
            "quarter_label": f"Q{i} (Standalone)",
            "quality": "standalone",
            "reporting_currency": "USD",
            "filing_info": {"report_date": end},
            "metrics": {"revenue": 100, "net_income": 10},
        }
        for i, end in enumerate(["2025-03-31", "2025-06-30", "2025-09-30"], 1)
    ]
    q4 = next(r for r in financials._synthesize_q4("ANY", rows) if r["quality"] == "q4_synthesized")
    assert q4["metrics"]["net_income"] == 19
    assert q4["metrics"]["eps_basic"] == 1.82
    assert q4["metrics"]["weighted_shares_basic"] == 104
    assert q4["metrics"]["weighted_shares_diluted"] is None
    assert q4["eps_source"] == "reported"


def test_quarter_subtraction_uses_native_currency_before_applying_current_fx():
    rows = [
        {
            "fiscal_year": 2025,
            "quarter_label": "Q2 (6-month YTD)",
            "period_type": "quarterly",
            "is_ytd": True,
            "reporting_currency": "EUR",
            "fx_rate": 1.2,
            "filing_info": {"report_date": "2025-06-30"},
            "metrics": {"revenue": 270, "weighted_shares_basic": 123},
        },
        {
            "fiscal_year": 2025,
            "quarter_label": "Q1 (Standalone)",
            "period_type": "quarterly",
            "is_ytd": False,
            "reporting_currency": "EUR",
            "fx_rate": 1.1,
            "filing_info": {"report_date": "2025-03-31"},
            "metrics": {"revenue": 110, "weighted_shares_basic": 122},
        },
    ]
    q2 = financials._decumulate_quarters_inmemory(rows)[0]
    assert q2["metrics"]["revenue"] == pytest.approx(150)
    assert q2["metrics"]["weighted_shares_basic"] is None
    assert q2["metrics"]["weighted_shares_diluted"] is None


def test_formatter_keeps_true_zero_consolidated_equity_and_missing_weighted_counts():
    result = {
        "metrics": {
            "total_equity": 0,
            "stockholders_equity": 10,
            "weighted_shares_basic": 0,
            "shares_outstanding": 100,
        },
        "filing_info": {"report_date": "2025-12-31"},
    }
    out = financials.sec_to_fmp_statements(result)
    assert out["balance"]["totalEquity"] == 0
    assert out["income"]["weightedAverageShsOut"] == 0
    assert out["income"]["weightedAverageShsOutDil"] is None


def test_financial_services_total_reconciles_without_ticker_or_industry_override():
    rows = [
        ("RevenuesNetOfInterestExpense", 72229),
        ("InterestIncomeExpenseNet", 17364),
        ("NoninterestIncome", 54865),
        ("RevenueFromContractWithCustomerExcludingAssessedTax", 41304),
    ]
    frame = pd.DataFrame(
        [
            dict(
                concept=tag,
                value=value,
                units="USD",
                start="2025-01-01",
                end="2025-12-31",
                accn="filing",
            )
            for tag, value in rows
        ]
    )
    frame.attrs.update(period_end="2025-12-31", accession="filing", reporting_currency="USD")
    from sec_mcp.xbrl_mappings import get_revenue_concepts

    result = financials._resolve_metric_legacy(
        frame, get_revenue_concepts(IndustryClass.STANDARD), duration_pref="annual", is_revenue=True
    )
    assert result.value == 72229
    assert result.method == "reconciled_reported_total"
    # A different noninterest duration cannot establish the same proof.
    frame.loc[frame.concept == "NoninterestIncome", "start"] = "2025-07-01"
    result = financials._resolve_metric_legacy(
        frame, get_revenue_concepts(IndustryClass.STANDARD), duration_pref="annual", is_revenue=True
    )
    assert result.method != "reconciled_reported_total"


def test_share_unit_guard_withholds_instead_of_guessing_a_million_multiplier():
    metrics = dict(
        net_income=2362e6,
        eps_basic=3.33,
        eps_diluted=3.32,
        weighted_shares_basic=709.1,
        weighted_shares_diluted=711.1,
    )
    assert set(financials._guard_share_count_units(metrics)) == {
        "weighted_shares_basic",
        "weighted_shares_diluted",
    }
    assert metrics["weighted_shares_basic"] is None
    assert metrics["weighted_shares_diluted"] is None
    valid = dict(net_income=2362e6, eps_basic=3.33, weighted_shares_basic=709.1e6)
    assert financials._guard_share_count_units(valid) == []
    assert valid["weighted_shares_basic"] == 709.1e6


def test_da_does_not_choose_largest_subset_accretion_or_missing_components():
    def frame(values):
        data = pd.DataFrame(
            [
                dict(
                    concept=tag,
                    value=value,
                    units="USD",
                    start="2025-01-01",
                    end="2025-12-31",
                    accn="annual",
                )
                for tag, value in values
            ]
        )
        data.attrs.update(period_end="2025-12-31", accession="annual", reporting_currency="USD")
        return data

    def resolve(values):
        return financials._unambiguous_da_total(frame(values), duration_pref="annual")[0]

    assert resolve([("DepreciationDepletionAndAmortization", 100)]) == 100
    assert (
        resolve(
            [("DepreciationDepletionAndAmortization", 100), ("DepreciationAndAmortization", 300)]
        )
        is None
    )
    assert resolve([("DepreciationAmortizationAndAccretionNet", 300)]) is None
    assert resolve([("Depreciation", 100)]) is None
    assert resolve([("AmortizationOfIntangibleAssets", 100)]) is None


@pytest.mark.parametrize("new_count,old_count", [(1_000, 100), (100, 1_000)])
def test_forward_or_reverse_share_jump_cannot_rescale_direct_filing_values(new_count, old_count):
    old = {
        "metrics": {
            "eps_basic": 4.2,
            "weighted_shares_basic": old_count,
            "shares_outstanding": old_count,
        },
        "metrics_3m": {"eps_basic": 1.1, "weighted_shares_basic": old_count},
        "filing_info": {"report_date": "2025-12-31"},
    }
    new = {
        "metrics": {"eps_basic": 0.42, "weighted_shares_basic": new_count},
        "filing_info": {"report_date": "2026-03-31"},
    }
    financials._split_adjust([new, old])
    assert old["metrics"]["eps_basic"] == 4.2
    assert old["metrics"]["weighted_shares_basic"] == old_count
    assert old["metrics"]["shares_outstanding"] == old_count
    assert old["metrics_3m"] == {"eps_basic": 1.1, "weighted_shares_basic": old_count}
    assert old.get("split_factor", 1) == 1
    assert old["share_basis"] == "reported_in_source_filing"


def test_annual_alignment_does_not_rescale_q4_eps_or_already_restated_comparative():
    annual = {
        "metrics": {"eps_basic": 4.2, "weighted_shares_basic": 100},
        "metrics_3m": {"eps_basic": 1.1, "weighted_shares_basic": 100},
    }
    quarter = {"metrics": {"eps_basic": 0.42, "weighted_shares_basic": 1000}}
    financials._align_to(annual, quarter)
    assert annual["metrics"]["eps_basic"] == 4.2
    assert annual["metrics_3m"]["eps_basic"] == 1.1
    assert annual["metrics_3m"]["weighted_shares_basic"] == 100
    comparative = {"metrics": {"eps_basic": 0.42, "weighted_shares_basic": 1000}}
    financials._align_to(comparative, quarter)
    assert comparative["metrics"] == {"eps_basic": 0.42, "weighted_shares_basic": 1000}
    assert comparative.get("split_factor", 1) == 1


def test_legacy_adjusted_share_basis_is_not_mislabeled_as_reported():
    legacy = {"metrics": {"eps_basic": 0.42, "weighted_shares_basic": 1000}, "split_factor": 10}
    financials._split_adjust([legacy])
    assert legacy["share_basis"] == "prior_adjustment_not_independently_verified"
    assert legacy["metrics"]["eps_basic"] == 0.42
