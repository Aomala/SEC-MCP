"""Offline context-integrity regressions, including unrelated industry peers."""
from types import SimpleNamespace

import pandas as pd
import pytest

from sec_mcp import financials
from sec_mcp.facts.selection import normalize_unit, prepare_fact_frame, select_fact, unit_currency
from sec_mcp.financials import (
    _apply_quality_filters,
    _build_statement_from_facts,
    _filter_to_currency,
    _lookup_fact,
    _resolve_custom_extension,
    _resolve_metric_legacy,
    _validate,
)
from sec_mcp.xbrl_mappings import CONCEPT_MAP, ConceptEntry, IndustryClass, get_revenue_concepts


def facts(*rows, currency="USD", end="2025-12-31", unit_column="units", **attrs):
    frame = pd.DataFrame([
        {"concept": tag, "value": value, "start": start, "end": stop,
         unit_column: unit, "accn": "filing-1", "filed": "2026-03-01"}
        for tag, value, start, stop, unit in rows
    ])
    frame.attrs.update(period_end=end, accession="filing-1", form_type="10-K", **attrs)
    if currency is not None:
        frame.attrs["reporting_currency"] = currency
    return frame


def annual(tag, value, unit="USD", start="2025-01-01", end="2025-12-31"):
    return tag, value, start, end, unit


def instant(tag, value, end="2025-12-31", unit="USD"):
    return tag, value, None, end, unit


@pytest.mark.parametrize("unit_column", ["units", "unit", "Unit"])
@pytest.mark.parametrize("native", ["MYR", "CNY", "EUR"])
def test_declared_currency_wins_before_selection_and_row_order(unit_column, native):
    frame = facts(annual("Revenue", 90, native), annual("Revenue", 20, "USD"),
                  currency=native, unit_column=unit_column)
    for shuffled in (frame, frame.iloc[::-1]):
        assert _lookup_fact(shuffled, "Revenue", duration_pref="annual") == 90
        filtered = _filter_to_currency(shuffled, native)
        assert filtered[unit_column].tolist() == [native]


def test_dual_currency_without_declared_currency_is_unresolved():
    frame = facts(annual("Revenue", 90, "MYR"), annual("Revenue", 20), currency=None)
    assert _lookup_fact(frame, "Revenue", duration_pref="annual") is None


def test_filter_never_restores_wrong_currency_rows():
    frame = facts(annual("Revenue", 20))
    assert _filter_to_currency(frame, "MYR").empty


def test_iso_currency_alias_and_per_share_unit():
    frame = facts(annual("Revenue", 90, "iso4217:MYR"),
                  annual("EarningsPerShareBasic", 2, "MYR/shares"),
                  annual("EarningsPerShareBasic", 1, "USD/shares"), currency="MYR")
    assert _lookup_fact(frame, "Revenue", duration_pref="annual") == 90
    assert _lookup_fact(frame, "EarningsPerShareBasic", duration_pref="annual") == 2


@pytest.mark.parametrize("unit", ["iso4217:eur", "ISO4217:EUR", "Iso4217_eur", "eur"])
def test_currency_normalization_is_case_insensitive_in_selection_and_filter(unit):
    frame = facts(annual("Revenue", 90, unit), annual("Revenue", 20, "usd"),
                  annual("EarningsPerShareBasic", 2, unit + "/shares"), currency="EUR")
    assert normalize_unit(unit) == "EUR"
    assert _lookup_fact(frame, "Revenue", duration_pref="annual") == 90
    filtered = _filter_to_currency(frame, "eur")
    assert len(filtered) == 2
    assert _lookup_fact(filtered, "EarningsPerShareBasic", duration_pref="annual") == 2


@pytest.mark.parametrize("unit", ["shares", "pure", "xbrli:shares", "KGM", "kWh", "BBL"])
def test_nonmonetary_units_are_preserved(unit):
    assert normalize_unit(unit) == unit
    assert unit_currency(unit) is None
    frame = facts(annual("PhysicalQuantity", 90, unit))
    assert len(_filter_to_currency(frame, "EUR")) == 1


def test_acquisition_stub_does_not_become_annual_revenue():
    frame = facts(annual("Revenues", 66, start="2025-09-08"),
                  annual("RevenueFromContractWithCustomerExcludingAssessedTax", 9362))
    result = _resolve_metric_legacy(frame, get_revenue_concepts(IndustryClass.STANDARD),
                                    duration_pref="annual", is_revenue=True)
    assert result.value == 9362


def test_conflicting_full_year_revenue_requires_verified_statement_scope():
    frame = facts(annual("Revenues", 809),
                  annual("RevenueFromContractWithCustomerIncludingAssessedTax", 24518))
    kwargs = dict(duration_pref="annual", is_revenue=True)
    concepts = get_revenue_concepts(IndustryClass.STANDARD)
    assert _resolve_metric_legacy(frame, concepts, **kwargs).value is None
    frame.attrs["revenue_concept"] = "RevenueFromContractWithCustomerIncludingAssessedTax"
    assert _resolve_metric_legacy(frame, concepts, **kwargs).value == 24518


def test_reviewed_other_income_top_line_preserves_label_and_blocks_synthetic_gross_profit(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    frame = facts(annual("Revenues", 150, end="2025-09-30"),
                  annual("Revenues", 50, start="2025-07-01", end="2025-09-30"),
                  annual("CostOfRevenue", 30, start="2025-07-01", end="2025-09-30"),
                  end="2025-09-30", revenue_concept="Revenues",
                  reviewed_filing_policy={"revenue_label": "Total Revenues and Other Income",
                                          "allow_revenue_cost_gross_profit": False})
    result = {"metrics": {"revenue": 150, "gross_profit": None}, "reporting_currency": "USD"}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025, facts_df=frame)
    assert result["metrics"]["revenue"] == 50
    assert result["metrics"]["gross_profit"] is None
    assert result["metrics_sourced"]["revenue"] == "Total Revenues and Other Income"


def test_transaction_cash_instant_not_year_end_cash():
    frame = facts(instant("Assets", 27416), instant("Cash", 1151, end="2024-05-09"),
                  instant("CashAndCashEquivalents", 3085))
    assert _lookup_fact(frame, "Cash") is None
    assert _lookup_fact(frame, "CashAndCashEquivalents") == 3085


def test_prior_year_capex_never_substitutes_for_current_missing_or_zero():
    frame = facts(annual("Revenue", 68507),
                  annual("PaymentsToAcquirePropertyPlantAndEquipment", 5033,
                         start="2024-01-01", end="2024-12-31"))
    assert _lookup_fact(frame, "PaymentsToAcquirePropertyPlantAndEquipment", duration_pref="annual") is None
    zero = facts(*[annual("Revenue", 68507), annual("PaymentsToAcquirePropertyPlantAndEquipment", 0)])
    assert _lookup_fact(zero, "PaymentsToAcquirePropertyPlantAndEquipment", duration_pref="annual") == 0


def test_full_statement_rows_use_the_same_period_currency_and_conflict_checks():
    frame = facts(annual("Revenue", 90, "MYR"), annual("Revenue", 20, "USD"),
                  annual("Revenue", 80, "MYR", start="2024-01-01", end="2024-12-31"),
                  annual("PaymentsToAcquirePropertyPlantAndEquipment", 5, "MYR",
                         start="2024-01-01", end="2024-12-31"), currency="MYR")
    rows = _build_statement_from_facts(frame, ["Revenue", "PaymentsToAcquirePropertyPlantAndEquipment"],
                                       duration_pref="annual")
    assert len(rows) == 1
    assert rows[0]["value"] == 90 and rows[0]["prior_value"] == 80
    assert rows[0]["unit"] == "MYR" and rows[0]["end_date"] == "2025-12-31"


def test_conflicting_duplicate_facts_fail_closed_even_if_row_order_changes():
    frame = facts(annual("Revenue", 100), annual("Revenue", 105))
    for order in (frame, frame.iloc[::-1]):
        assert _lookup_fact(order, "Revenue", duration_pref="annual") is None


def test_equal_duplicates_do_not_create_a_phantom_prior_period():
    frame = facts(annual("Revenue", 100), annual("Revenue", 100),
                  annual("Revenue", 90, start="2024-01-01", end="2024-12-31"))
    assert _lookup_fact(frame, "Revenue", duration_pref="annual") == 100
    assert _lookup_fact(frame, "Revenue", period_index=1, duration_pref="annual") == 90


def test_prepared_view_is_extraction_local_and_equivalent_after_quality_filter():
    original = facts(annual("Revenue", 100), annual("Revenue", 90,
                     start="2024-01-01", end="2024-12-31"))
    prepared = prepare_fact_frame(original)
    assert "_value" not in original.columns
    for period_index in (0, 1):
        assert select_fact(_apply_quality_filters(prepared), "Revenue", period_index,
                           duration_pref="annual") == select_fact(original, "Revenue", period_index,
                                                                  duration_pref="annual")
    original.loc[0, "value"] = 999
    assert select_fact(prepared, "Revenue", duration_pref="annual").value == 100
    assert select_fact(prepare_fact_frame(original), "Revenue", duration_pref="annual").value == 999


def test_instant_cannot_resolve_duration_fact_with_same_tag():
    frame = facts(annual("Cash", 50), instant("Assets", 100))
    assert _lookup_fact(frame, "Cash") is None


def test_flow_with_missing_duration_cannot_become_annual_revenue():
    frame = facts(instant("Revenue", 50), instant("Assets", 100))
    assert _lookup_fact(frame, "Revenue", duration_pref="annual") is None


@pytest.mark.parametrize("industry", [IndustryClass.STANDARD, IndustryClass.BANK, IndustryClass.INSURANCE])
def test_asset_subtotals_and_liabilities_plus_equity_are_not_total_metrics(industry):
    frame = facts(instant("NoncurrentAssets", 80), instant("InvestmentsAndCash", 70),
                  instant("LiabilitiesAndStockholdersEquity", 100))
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["total_assets"], industry=industry).value is None
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["total_equity"], industry=industry).value is None


def test_ifrs_cash_equivalents_and_parent_equity_keep_their_scope():
    frame = facts(instant("Cash", 10), instant("CashAndCashEquivalents", 12),
                  instant("Equity", 50), instant("EquityAttributableToOwnersOfParent", 45),
                  instant("NoncontrollingInterests", 5),
                  instant("RedeemableNoncontrollingInterestEquityCarryingAmount", 8))
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["cash_and_equivalents"]).value == 12
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["stockholders_equity"]).value == 45
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["total_equity"]).value == 50
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["minority_interest"]).value == 5
    assert _resolve_metric_legacy(frame, CONCEPT_MAP["redeemable_noncontrolling_interest"]).value == 8


def test_rejected_dimensions_are_not_restored_when_every_row_is_rejected():
    frame = facts(annual("Revenue", 100))
    frame["dimensions"] = ['{"BusinessSegmentAxis": "AdvisoryMember"}']
    assert _apply_quality_filters(frame).empty


def test_all_dimension_columns_are_checked_even_when_first_is_empty():
    frame = facts(annual("Revenue", 100))
    frame["dimension"] = None
    frame["segments"] = [{"BusinessSegmentAxis": "AdvisoryMember"}]
    assert _apply_quality_filters(frame).empty


def test_custom_total_is_not_selected_by_largest_absolute_value():
    frame = facts(annual("issuer:NetRevenueAlpha", 100), annual("issuer:NetRevenueBeta", 900))
    value, source = _resolve_custom_extension(frame, lambda c: "NetRevenue" in c,
                                             "Custom Revenue", 0, duration_pref="annual")
    assert value is None and source is None


def test_aggregate_components_cannot_mix_units_without_declared_currency():
    frame = facts(annual("InterestIncomeExpenseNet", 100, "USD"),
                  annual("NoninterestIncome", 500, "EUR"), currency=None)
    concepts = [ConceptEntry("InterestIncomeExpenseNet", "NII", aggregate=True),
                ConceptEntry("NoninterestIncome", "Fees", aggregate=True)]
    assert _resolve_metric_legacy(frame, concepts, duration_pref="annual").value is None


def test_bank_revenue_does_not_double_count_gross_interest_or_nested_trading():
    frame = facts(annual("InterestIncomeExpenseNet", 60),
                  annual("InterestIncomeOperating", 100),
                  annual("NoninterestIncome", 50), annual("TradingRevenue", 20))
    result = _resolve_metric_legacy(frame, get_revenue_concepts(IndustryClass.BANK),
                                    industry=IndustryClass.BANK,
                                    duration_pref="annual", is_revenue=True)
    assert result.value == 110


def test_incomplete_bank_revenue_components_remain_unresolved():
    frame = facts(annual("InterestIncomeOperating", 100), annual("TradingRevenue", 20))
    result = _resolve_metric_legacy(frame, get_revenue_concepts(IndustryClass.BANK),
                                    industry=IndustryClass.BANK,
                                    duration_pref="annual", is_revenue=True)
    assert result.value is None


def test_quarter_ytd_context_is_uniform_across_income_and_cash_flow():
    frame = facts(annual("Revenue", 90, start="2025-01-01", end="2025-09-30"),
                  annual("Revenue", 30, start="2025-07-01", end="2025-09-30"),
                  annual("NetCashProvidedByUsedInOperatingActivities", 20,
                         start="2025-01-01", end="2025-09-30"), end="2025-09-30")
    revenue = select_fact(frame, "Revenue", duration_pref="quarterly", target_fp="Q3")
    cash = select_fact(frame, "NetCashProvidedByUsedInOperatingActivities",
                       duration_pref="quarterly", target_fp="Q3")
    assert revenue.value == 90 and cash.value == 20
    assert revenue.context == cash.context


def test_missing_prior_never_leaves_ytd_values_labeled_standalone(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    result = {"metrics": {"revenue": 90, "operating_cash_flow": 20, "total_assets": 100},
              "is_ytd": False, "quarter_label": "Q3 (Standalone)"}
    financials._decumulate_cash_flow(result, "ANY", {"accession_number": "current"}, 2025)
    assert result["metrics"]["revenue"] is None
    assert result["metrics"]["operating_cash_flow"] is None
    assert result["metrics"]["total_assets"] == 100
    assert result["quality"] == "standalone_unavailable"
    assert result["validation"][-1]["rule"] == "standalone_quarter_unavailable"


def test_quarter_ratios_use_final_flows_and_preceding_quarter_balances(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: [SimpleNamespace(report_date="2025-06-30", accession_number="prior")]))
    prior = {"metrics": {"revenue": 60, "net_income": 3, "total_assets": 80, "stockholders_equity": 40},
             "fiscal_year": 2025, "reporting_currency": "USD", "filing_info": {"report_date": "2025-06-30"}}
    monkeypatch.setattr(financials, "extract_financials", lambda *a, **k: prior)
    frame = facts(annual("Revenue", 90, end="2025-09-30"),
                  annual("Revenue", 30, start="2025-07-01", end="2025-09-30"),
                  annual("NetIncomeLoss", 9, end="2025-09-30"),
                  annual("NetIncomeLoss", 6, start="2025-07-01", end="2025-09-30"), end="2025-09-30")
    result = {"metrics": {"revenue": 90, "net_income": 9, "total_assets": 100, "stockholders_equity": 60},
              "reporting_currency": "USD", "ratios": {"net_margin": .1},
              "prior_metrics": {"total_assets": 1, "stockholders_equity": 1}}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025, facts_df=frame)
    assert result["ratios"]["net_margin"] == pytest.approx(.2)
    assert result["ratios"]["return_on_assets"] == pytest.approx(6 / 90)
    assert result["ratios"]["return_on_equity"] == pytest.approx(6 / 50)
    assert result["ratio_period_basis"]["prior_balance_end"] == "2025-06-30"
    assert result["ratio_period_basis"]["annualized"] is False


def test_quarter_bank_drivers_replace_ytd_block_and_apply_fx_once(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    rows = []
    for tag, ytd, quarter in [("RevenuesNetOfInterestExpense", 150, 50),
                              ("InterestIncomeExpenseNet", 90, 30),
                              ("NoninterestIncome", 60, 20), ("NetIncomeLoss", 30, 10)]:
        rows.extend([annual(tag, ytd, "EUR", end="2025-09-30"),
                     annual(tag, quarter, "EUR", start="2025-07-01", end="2025-09-30")])
    frame = facts(*rows, currency="EUR", end="2025-09-30")
    result = {"metrics": {"revenue": 300, "net_income": 60}, "reporting_currency": "EUR", "fx_rate": 2,
              "sic_code": 6020, "industry_class": "bank", "ratios": {"net_margin": .4},
              "bank_revenue_drivers": {"total_net_revenue": 300, "business_segments": [{"value": 999}]}}
    financials._decumulate_cash_flow(result, "ANONYMOUS", {"report_date": "2025-09-30"}, 2025, facts_df=frame)
    block = result["bank_revenue_drivers"]
    assert block["total_net_revenue"] == result["metrics"]["revenue"] == 100
    assert block["net_interest_income"] == 60 and block["noninterest_income"] == 40
    assert sum(row["value"] for row in block["income_type"]) == 100
    assert "business_segments" not in block
    assert block["period_type"] == "quarterly"
    assert result["ratios"]["net_margin"] == pytest.approx(.2)


def test_unavailable_quarter_removes_stale_ratios_and_bank_drivers(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    result = {"metrics": {"revenue": 150, "net_income": 30}, "sic_code": 6020,
              "ratios": {"net_margin": .2}, "bank_revenue_drivers": {"total_net_revenue": 150}}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025)
    assert result["ratios"]["net_margin"] is None
    assert "bank_revenue_drivers" not in result
    assert any(item["rule"] == "standalone_bank_drivers_unavailable" for item in result["validation"])


def test_history_decumulation_refreshes_ratios_and_withholds_cumulative_drivers():
    q1 = {"fiscal_year": 2025, "quarter_label": "Q1 (Standalone)", "is_ytd": False,
          "metrics": {"revenue": 100, "net_income": 10, "total_assets": 100, "stockholders_equity": 50},
          "filing_info": {"report_date": "2025-03-31"}}
    q2 = {"fiscal_year": 2025, "quarter_label": "Q2 (6-month YTD)", "is_ytd": True,
          "metrics": {"revenue": 250, "net_income": 40, "total_assets": 120, "stockholders_equity": 60},
          "filing_info": {"report_date": "2025-06-30"}, "ratios": {"net_margin": .16},
          "bank_revenue_drivers": {"total_net_revenue": 250}}
    financials._decumulate_quarters_inmemory([q1, q2])
    assert q2["ratios"]["net_margin"] == pytest.approx(.2)
    assert q2["ratios"]["return_on_assets"] == pytest.approx(30 / 110)
    assert q2["ratio_period_basis"]["prior_balance_end"] == "2025-03-31"
    assert "bank_revenue_drivers" not in q2


def test_synthesized_q4_uses_q3_balances_and_does_not_inherit_annual_drivers(monkeypatch):
    annual_result = {"metrics": {"revenue": 400, "net_income": 80, "total_assets": 160, "stockholders_equity": 80},
                     "filing_info": {"report_date": "2025-12-31"},
                     "bank_revenue_drivers": {"total_net_revenue": 400}}
    monkeypatch.setattr(financials, "extract_financials", lambda *a, **k: annual_result)
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: [SimpleNamespace(report_date="2025-12-31", accession_number="annual")]))
    quarters = [{"fiscal_year": 2025, "quarter_label": f"Q{i} (Standalone)", "quality": "standalone",
                 "metrics": {"revenue": 100, "net_income": i * 10, "total_assets": 80 + i * 20,
                             "stockholders_equity": 40 + i * 10},
                 "filing_info": {"report_date": end}}
                for i, end in enumerate(["2025-03-31", "2025-06-30", "2025-09-30"], 1)]
    result = financials._synthesize_q4("ANY", quarters)
    q4 = next(row for row in result if row.get("quality") == "q4_synthesized")
    assert q4["ratios"]["net_margin"] == pytest.approx(.2)
    assert q4["ratios"]["return_on_assets"] == pytest.approx(20 / 150)
    assert q4["ratio_period_basis"]["prior_balance_end"] == "2025-09-30"
    assert "bank_revenue_drivers" not in q4
    assert annual_result["bank_revenue_drivers"]["total_net_revenue"] == 400


def test_direct_quarter_facts_recover_income_when_prior_cash_flow_is_missing(monkeypatch):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    frame = facts(annual("Revenue", 90, end="2025-09-30"),
                  annual("Revenue", 30, start="2025-07-01", end="2025-09-30"),
                  annual("NetCashProvidedByUsedInOperatingActivities", 20, end="2025-09-30"),
                  end="2025-09-30")
    result = {"metrics": {"revenue": 90, "operating_cash_flow": 20}, "reporting_currency": "USD"}
    financials._decumulate_cash_flow(result, "ANY", {"accession_number": "filing-1", "report_date": "2025-09-30"},
                                    2025, facts_df=frame)
    assert result["metrics"]["revenue"] == 30
    assert result["metrics"]["operating_cash_flow"] is None
    assert result["quarter_resolution"]["revenue"] == "Reported standalone quarter fact"


@pytest.mark.parametrize("quarter_lease,expected", [(30, 130), (None, None)])
def test_direct_quarter_capex_preserves_equipment_on_lease_scope(monkeypatch, quarter_lease, expected):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: []))
    rows = [annual("PaymentsToAcquirePropertyPlantAndEquipment", 300, end="2025-09-30"),
            annual("PaymentsToAcquirePropertyPlantAndEquipment", 100, start="2025-07-01", end="2025-09-30"),
            annual("PaymentsToAcquireEquipmentOnLease", 90, end="2025-09-30")]
    if quarter_lease is not None:
        rows.append(annual("PaymentsToAcquireEquipmentOnLease", quarter_lease, start="2025-07-01", end="2025-09-30"))
    frame = facts(*rows, end="2025-09-30")
    result = {"metrics": {"capital_expenditures": 390}, "reporting_currency": "USD",
              "metrics_sourced": {"capital_expenditures": "Capital Expenditures + Equipment on Lease"}}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025, facts_df=frame)
    assert result["metrics"]["capital_expenditures"] == expected


@pytest.mark.parametrize("invalid", ["fiscal_year", "currency", "missing_metrics"])
def test_invalid_prior_ytd_does_not_authorize_subtraction(monkeypatch, invalid):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: [SimpleNamespace(report_date="2025-06-30", accession_number="prior")]))
    prior = {"metrics": {"revenue": 60}, "fiscal_year": 2025, "reporting_currency": "USD"}
    if invalid == "fiscal_year":
        prior["fiscal_year"] = 2024
    if invalid == "currency":
        prior["reporting_currency"] = "EUR"
    if invalid == "missing_metrics":
        prior["metrics"] = {}
    monkeypatch.setattr(financials, "extract_financials", lambda *a, **k: prior)
    result = {"metrics": {"revenue": 90}, "reporting_currency": "USD"}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025)
    assert result["metrics"]["revenue"] is None


@pytest.mark.parametrize("industry,tag", [
    (IndustryClass.STANDARD, "RevenueFromContractWithCustomerExcludingAssessedTax"),
    (IndustryClass.BANK, "RevenuesNetOfInterestExpense"),
    (IndustryClass.INSURANCE, "Revenues"),
    (IndustryClass.REIT, "Revenues"),
    (IndustryClass.UTILITY, "Revenues"),
])
@pytest.mark.parametrize("scale", [1000, 1_000_000_000])
def test_unambiguous_small_and_large_cross_industry_peers_remain_available(industry, tag, scale):
    frame = facts(annual(tag, 7 * scale), instant("Assets", 20 * scale))
    result = _resolve_metric_legacy(frame, get_revenue_concepts(industry), industry=industry,
                                    duration_pref="annual", is_revenue=True)
    assert result.value == 7 * scale


def test_validation_does_not_overwrite_reported_liabilities_or_parent_equity():
    metrics = dict(total_assets=13_443_517, total_liabilities=13_291_769,
                   stockholders_equity=-6_089_358, minority_interest=4_241_106,
                   total_equity=-1_848_252, revenue=68_507_806, net_income=-30_544_564)
    before = dict(metrics)
    warnings = _validate(metrics, IndustryClass.STANDARD, {})
    assert metrics == before
    assert any(w["rule"] == "accounting_equation" for w in warnings)
    metrics["temporary_equity"] = 2_000_000
    assert not any(w["rule"] == "accounting_equation"
                   for w in _validate(metrics, IndustryClass.STANDARD, {}))


@pytest.mark.parametrize("reported_gp, expected", [(None, 70), (71, 71)])
def test_quarter_derived_gross_profit_uses_final_components_without_overwriting_reported(monkeypatch, reported_gp, expected):
    monkeypatch.setattr(financials, "get_sec_client", lambda: SimpleNamespace(
        get_periodic_filings_smart=lambda *a, **k: [SimpleNamespace(report_date="2025-06-30", accession_number="prior")]))
    prior = {"metrics": {"revenue": 180, "cost_of_revenue": 40, "gross_profit": 140},
             "fiscal_year": 2025, "reporting_currency": "USD"}
    monkeypatch.setattr(financials, "extract_financials", lambda *a, **k: prior)
    rows = [annual("Revenue", 300, end="2025-09-30"),
            annual("Revenue", 100, start="2025-07-01", end="2025-09-30"),
            annual("CostOfRevenue", 30, start="2025-07-01", end="2025-09-30")]
    if reported_gp is not None:
        rows.append(annual("GrossProfit", reported_gp, start="2025-07-01", end="2025-09-30"))
    frame = facts(*rows, end="2025-09-30")
    result = {"metrics": {"revenue": 300, "cost_of_revenue": 89, "gross_profit": 211},
              "reporting_currency": "USD", "metrics_sourced": {"gross_profit": "Computed: Revenue - Cost of Revenue"}}
    financials._decumulate_cash_flow(result, "ANY", {"report_date": "2025-09-30"}, 2025, facts_df=frame)
    assert result["metrics"]["gross_profit"] == expected


@pytest.mark.parametrize("conflicting_fact", [False, True])
def test_reviewed_revenue_ignores_duplicate_mapping_alias_but_not_conflicting_facts(conflicting_fact):
    rows = [annual("Revenue", 90344, "MYR")]
    if conflicting_fact:
        rows.append(annual("Revenue", 90345, "MYR"))
    frame = facts(*rows, currency="MYR", revenue_concept="Revenue")
    entries = [ConceptEntry("Revenue", "Revenue"), ConceptEntry("Revenue", "IFRS Revenue")]
    result = _resolve_metric_legacy(frame, entries, duration_pref="annual", is_revenue=True)
    assert result.value == (None if conflicting_fact else 90344)
    assert result.method == ("unresolved_context" if conflicting_fact else "verified_statement_concept")


@pytest.mark.parametrize("industry", [IndustryClass.STANDARD, IndustryClass.BANK])
def test_net_income_above_revenue_is_nonfatal_diagnostic_and_preserves_values(industry):
    metrics = {"revenue": 4_726_000, "net_income": 8_764_000}
    before = dict(metrics)
    diagnostics = _validate(metrics, industry, {})
    assert metrics == before
    assert diagnostics and not any(item["severity"] == "error" for item in diagnostics)
    check = next(item for item in diagnostics if item["rule"] == "revenue_gt_net_income")
    assert check["severity"] == "warning"
    assert "Nonoperating gains" in check["message"]
