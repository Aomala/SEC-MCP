"""Offline regression cases for the November 26 segment-data audit."""
from types import SimpleNamespace

import pytest

from sec_mcp.graph import segments as s

PRODUCT = "srt:ProductOrServiceAxis"
GEO = "srt:StatementGeographicalAxis"
BUSINESS = "us-gaap:StatementBusinessSegmentsAxis"
REVENUE = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"


def fact(value, member=None, *, axis=PRODUCT, start="2026-04-01", end="2026-06-30",
         currency="USD", concept=REVENUE, label=None, extra=None, **kwargs):
    row = {"concept": concept, "numeric_value": value, "period_start": start,
           "period_end": end, "currency": currency, "unit_ref": currency,
           "entity_identifier": "123", "context_ref": f"{member}-{start}", "decimals": "INF"}
    if member:
        row.update({f"dim_{axis.replace(':', '_')}": member, "is_dimensioned": True,
                    "dimension_member_label": label or member.split(":")[-1].removesuffix("Member")})
    for key, val in (extra or {}).items():
        row[f"dim_{key.replace(':', '_')}"] = val
    row.update(kwargs)
    return row


def partition(**kwargs):
    return [fact(100, **kwargs), fact(60, "test:OneMember", **kwargs),
            fact(40, "test:TwoMember", **kwargs)]


def view(rows, axes=(PRODUCT,), **kwargs):
    return s._axis_view(rows, axes, report_date=kwargs.pop("report_date", "2026-06-30"),
                        period_kind=kwargs.pop("period_kind", "quarterly"), **kwargs)


def test_captured_apple_three_months_not_ytd():
    # AAPL 10-Q 0000320193-26-000020: exact published leaf figures, USD.
    # https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/aapl-20260627.htm
    quarter = [54252, 30739, 7883, 10352, 6191]
    ytd = [196515, 91728, 27277, 27137, 21700]
    names = ["IPhone", "Services", "WearablesHomeAndAccessories", "Mac", "IPad"]
    rows = []
    for start, values in [("2026-03-29", quarter), ("2025-09-28", ytd)]:
        rows.append(fact(sum(values) * 1_000_000, start=start, end="2026-06-27"))
        rows += [fact(v * 1_000_000, f"aapl:{n}Member", start=start, end="2026-06-27")
                 for n, v in zip(names, values, strict=True)]
    result = view(rows, report_date="2026-06-27")
    assert result["status"] == "available"
    assert {r["value"] for r in result["rows"]} == {n * 1_000_000 for n in quarter}
    assert {r["periodStart"] for r in result["rows"]} == {"2026-03-29"}


def test_requested_date_does_not_choose_later_period():
    rows = partition() + partition(start="2026-07-01", end="2026-09-30")
    assert {r["periodEnd"] for r in view(rows)["rows"]} == {"2026-06-30"}
    assert view(rows, report_date="2026-12-31")["rows"] == []


def test_annual_rejects_quarter_and_semiannual_is_not_a_quarter():
    rows = partition(start="2026-01-01")
    assert view(rows)["rows"] == []
    annual = view(partition(start="2025-07-01"), period_kind="annual")
    assert annual["status"] == "available"
    assert view(partition(), period_kind="annual")["rows"] == []


@pytest.mark.parametrize("bad", [None, "not-a-date"])
def test_missing_report_date_fails_closed(bad):
    assert view(partition(), report_date=bad)["rows"] == []


def test_ambiguous_valid_quarter_starts_fail_closed():
    rows = partition() + partition(start="2026-03-31")
    assert "duration starts" in view(rows)["reason"]


def test_captured_rtx_origin_and_customer_geography_are_not_collapsed():
    # FY2025 RTX customer-location sales total USD88,603m. Origin-based US
    # USD74,778m must never replace customer-location US USD47,291m.
    # https://www.sec.gov/Archives/edgar/data/101829/000010182926000006/rtx-20251231.htm
    kw = {"axis": GEO, "start": "2025-01-01", "end": "2025-12-31"}
    amounts = [47291, 18799, 13782, 3621, 5110]
    rows = [fact(88603e6, **kw)] + [fact(v * 1e6, f"rtx:Region{i}Member", **kw)
                                      for i, v in enumerate(amounts)]
    rows.append(fact(74778e6, "rtx:Region0Member", extra={"rtx:RevenueLocationBasisAxis": "rtx:OriginMember"}, **kw))
    result = view(rows, (GEO,), report_date="2025-12-31", period_kind="annual")
    assert result["status"] == "available"
    assert result["rows"][0]["value"] == 47291e6
    assert all(row["remainingDimensions"] == {} for row in result["rows"])


def test_qualified_total_and_unqualified_rows_do_not_mix():
    rows = partition()
    rows[0]["dim_srt_ConsolidationItemsAxis"] = "srt:OperatingSegmentsMember"
    assert "reported total" in view(rows)["reason"]


def test_business_and_geographic_axes_remain_separate():
    rows = partition(axis=BUSINESS) + [fact(100, "country:US", axis=GEO)]
    result = view(rows, (BUSINESS,))
    assert {r["sourceAxis"] for r in result["rows"]} == {"us-gaap_StatementBusinessSegmentsAxis"}


def test_only_multi_axis_contexts_remain_unavailable():
    rows = partition(extra={"srt:ConsolidationItemsAxis": "srt:OperatingSegmentsMember"})
    assert "multi-axis" in view(rows)["reason"]


def test_currencies_are_never_combined_or_relabelled():
    rows = partition(currency="EUR") + partition(currency="USD")
    assert "Multiple currencies" in view(rows)["reason"]
    result = view(rows, currency="EUR")
    assert result["status"] == "available"
    assert all(r["currency"] == "EUR" for r in result["rows"])


def test_unknown_unit_and_per_share_units_fail_closed():
    for unit in ("u1", "USD/shares", None):
        rows = partition(currency=None, unit_ref=unit)
        assert "Unresolved monetary unit" in view(rows)["reason"]


def test_exact_concept_not_substring_or_total_from_different_definition():
    rows = partition()
    rows[0]["concept"] = "us-gaap:Revenues"
    assert "reported total" in view(rows)["reason"]
    for r in rows:
        r["concept"] = "example:RevenueFromContractWithCustomerExcludingAssessedTaxOther"
    assert view(rows)["rows"] == []


def test_conflicting_duplicates_fail_instead_of_selecting_maximum():
    rows = partition() + [fact(70, "test:OneMember")]
    assert "Conflicting duplicate" in view(rows)["reason"]


def test_identical_repeated_facts_keep_all_context_provenance():
    rows = partition() + [fact(60, "test:OneMember", context_ref="duplicate")]
    result = view(rows)
    assert len(result["rows"]) == 2
    assert "duplicate" in result["rows"][0]["sourceContexts"]


def test_same_label_different_members_fails_closed():
    rows = partition()
    rows[1]["dimension_member_label"] = rows[2]["dimension_member_label"] = "Other"
    assert "display label" in view(rows)["reason"]


def test_partial_breakdown_is_not_normalized_to_100_percent():
    rows = partition()
    rows[0]["numeric_value"] = 200
    result = view(rows)
    assert result["rows"] == []
    assert result["totalRevenue"] == 200
    assert result["breakdownSum"] == 100


def test_coincidental_subset_sum_does_not_delete_a_real_category():
    rows = [fact(200), fact(100, "test:OneMember"), fact(60, "test:TwoMember"), fact(40, "test:ThreeMember")]
    result = view(rows)
    assert len(result["rows"]) == 3
    assert [r["pct"] for r in result["rows"]] == [50, 30, 20]


def test_linkbase_hierarchy_can_select_reported_coarse_partition():
    rows = [fact(150), fact(100, "test:ParentMember"), fact(60, "test:ChildOneMember"),
            fact(40, "test:ChildTwoMember"), fact(50, "test:OtherMember")]
    assert view(rows)["rows"] == []
    hierarchy = {"test_ParentMember": {"test_ChildOneMember", "test_ChildTwoMember"}}
    edges = {s._qname(PRODUCT): {"test_Domain"}, "test_Domain": {"test_ParentMember", "test_OtherMember"}, s._qname(REVENUE): set(), **hierarchy}
    result = view(rows, networks=[{"role":"https://issuer.example/Revenue","edges":edges}])
    assert {r["sourceMember"] for r in result["rows"]} == {"test_ParentMember", "test_OtherMember"}


def test_zero_and_negative_reported_categories_are_not_dropped():
    rows = [fact(100), fact(120, "test:SalesMember"), fact(-20, "test:EliminationsMember"), fact(0, "test:OtherMember")]
    result = view(rows)
    assert {r["value"] for r in result["rows"]} == {120, -20, 0}


def test_rounding_uses_reported_precision_and_reported_denominator():
    rows = [fact(100, decimals="0"), fact(60, "test:OneMember", decimals="0"),
            fact(39, "test:TwoMember", decimals="0")]
    result = view(rows)
    assert result["status"] == "available"
    assert sum(r["pct"] for r in result["rows"]) == 99  # Never normalized.


class RawFacts:
    def __init__(self, rows):
        self.rows = rows
        self.xbrl = SimpleNamespace(parser=SimpleNamespace(domains={}))

    def query(self):
        return self

    def execute(self):
        return self.rows

    def to_dataframe(self):
        raise AssertionError("Would hide conflicting source facts")


def structured(facts):
    """A source fixture with an explicit same-role flat member hierarchy."""
    axes = {}
    concepts = set()
    for row in facts.rows:
        concepts.add(s._qname(row["concept"]))
        for key,value in row.items():
            if key.startswith("dim_"):
                axes.setdefault(s._qname(key[4:]),set()).add(s._qname(value))
    nodes = {concept: SimpleNamespace(children=[]) for concept in concepts}
    for axis,members in axes.items():
        nodes[axis] = SimpleNamespace(children=[axis+"Domain"])
        nodes[axis+"Domain"] = SimpleNamespace(children=sorted(members))
        nodes.update({member:SimpleNamespace(children=[]) for member in members})
    facts.xbrl.parser.presentation_trees = {"https://issuer.example/Revenue":SimpleNamespace(all_nodes=nodes)}
    return facts


def test_raw_records_avoid_upstream_dataframe_deduplication():
    facts = RawFacts(partition() + [fact(70, "test:OneMember")])
    assert s._axis_breakdown(facts, (PRODUCT,), report_date="2026-06-30", period_kind="quarterly") == ([], None)


def test_resolved_unit_measure_overrides_opaque_id_and_rejects_divided_units():
    facts = RawFacts(partition(currency="USD", unit_ref="opaque-unit"))
    facts.xbrl.units = {"opaque-unit": {"type": "simple", "measure": "iso4217:EUR"}}
    rows, currency = s._axis_breakdown(facts, (PRODUCT,), report_date="2026-06-30", period_kind="quarterly")
    assert currency == "EUR" and all(r["currency"] == "EUR" for r in rows)
    facts.xbrl.units["opaque-unit"] = {"type": "divide", "numerator": ["iso4217:USD"], "denominator": ["xbrli:shares"]}
    assert s._axis_breakdown(facts, (PRODUCT,), report_date="2026-06-30", period_kind="quarterly") == ([], None)


def test_ifrs_geography_keeps_native_currency_and_exact_year():
    rows = partition(axis="ifrs-full:GeographicalAreasAxis", concept="ifrs-full:Revenue",
                     currency="MYR", start="2025-07-01")
    result = view(rows, s._GEO_AXES, period_kind="annual")
    assert result["status"] == "available"
    assert result["currency"] == "MYR"
    assert result["concept"] == "ifrs-full_Revenue"


def test_cache_is_accession_scoped_and_returns_defensive_copy(monkeypatch):
    import sec_mcp.sec_client
    s._cache.clear()
    monkeypatch.setattr(sec_mcp.sec_client, "get_sec_client", lambda: SimpleNamespace(resolve_cik=lambda ticker, **kwargs: "0000000123"))
    filing = SimpleNamespace(accession_no="one", form="10-Q", report_date="2026-06-30")
    xbrl = SimpleNamespace(facts=structured(RawFacts(partition())), period_of_report="2026-06-30",
                           document_type="10-Q", entity_info={"fiscal_period": "Q2", "fiscal_year": "2026"})
    monkeypatch.setattr(s, "_xbrl_for", lambda *a: (filing, xbrl))
    monkeypatch.setattr(sec_mcp.sec_client, "get_form_alternatives", lambda f: [f])
    first = s.get_dimensional_segments("TEST", "10-Q")
    assert first["source_meta"]["periodStart"] == "2026-04-01"
    first["segments"][0]["value"] = 999
    assert s.get_dimensional_segments("TEST", "10-Q")["segments"][0]["value"] == 60
    filing.accession_no = "two"
    xbrl.facts = RawFacts(partition() + [fact(70, "test:OneMember")])
    second = s.get_dimensional_segments("TEST", "10-Q")
    assert second["segments"] == []
    assert second["source_meta"]["availability"] == "unavailable"
    assert second["source_meta"]["extractorVersion"] == s.EXTRACTOR_VERSION


def test_native_currency_conflict_between_public_views_fails_closed(monkeypatch):
    import sec_mcp.sec_client
    s._cache.clear()
    monkeypatch.setattr(sec_mcp.sec_client, "get_sec_client", lambda: SimpleNamespace(resolve_cik=lambda ticker, **kwargs: "0000000123"))
    rows = partition(currency="EUR") + partition(axis=GEO, currency="USD")
    filing = SimpleNamespace(accession_no="mixed", form="10-Q", report_date="2026-06-30")
    xbrl = SimpleNamespace(facts=RawFacts(rows), period_of_report="2026-06-30", entity_info={})
    monkeypatch.setattr(s, "_xbrl_for", lambda *a: (filing, xbrl))
    monkeypatch.setattr(sec_mcp.sec_client, "get_form_alternatives", lambda f: [f])
    result = s.get_dimensional_segments("TEST", "10-Q")
    assert result["segments"] == result["geographic_segments"] == []
    assert result["source_meta"]["currency"] is None


def test_dimensional_fetch_uses_exact_cik_and_exposes_entity(monkeypatch):
    from unittest.mock import Mock

    import sec_mcp.sec_client
    s._cache.clear()
    resolver = Mock(side_effect=lambda ticker, *, prefer_current=False: '123' if prefer_current else '999')
    monkeypatch.setattr(sec_mcp.sec_client, 'get_sec_client', lambda: SimpleNamespace(resolve_cik=resolver))
    monkeypatch.setattr(sec_mcp.sec_client, 'get_form_alternatives', lambda form: [form])
    filing = SimpleNamespace(accession_no='issuer-test', form='10-Q', report_date='2026-06-30')
    xbrl = SimpleNamespace(facts=structured(RawFacts(partition())), period_of_report='2026-06-30', entity_info={})
    fetch = Mock(return_value=(filing, xbrl))
    monkeypatch.setattr(s, '_xbrl_for', fetch)
    result = s.get_dimensional_segments('RENAMED', '10-Q')
    fetch.assert_called_once_with(123, '10-Q')
    resolver.assert_called_once_with('RENAMED', prefer_current=True)
    assert result['source_meta']['issuerCik'] == '0000000123'
    assert {row['sourceEntityCik'] for row in result['segments']} == {'0000000123'}
    from sec_mcp.graph.segment_contract import verified_segment_payload
    assert verified_segment_payload(result, 'RENAMED', 'quarter', 'segments', expected_cik='123')


def test_other_entity_facts_are_excluded_before_partition_selection(monkeypatch):
    import sec_mcp.sec_client
    s._cache.clear()
    monkeypatch.setattr(sec_mcp.sec_client, 'get_sec_client', lambda: SimpleNamespace(resolve_cik=lambda ticker, **kwargs: '0000000123'))
    monkeypatch.setattr(sec_mcp.sec_client, 'get_form_alternatives', lambda form: [form])
    filing = SimpleNamespace(accession_no='wrong-issuer', form='10-Q', report_date='2026-06-30')
    wrong = [dict(row, entity_identifier='999') for row in partition()]
    xbrl = SimpleNamespace(facts=RawFacts(wrong), period_of_report='2026-06-30', entity_info={})
    monkeypatch.setattr(s, '_xbrl_for', lambda *args: (filing, xbrl))
    result = s.get_dimensional_segments('BK', '10-Q')
    assert result['segments'] == result['geographic_segments'] == []
    assert result['source_meta']['availability'] == 'unavailable'
    filing.accession_no = 'mixed-issuer'
    xbrl.facts = structured(RawFacts(wrong + partition()))
    result = s.get_dimensional_segments('BK', '10-Q')
    assert [row['value'] for row in result['segments']] == [60, 40]
    assert {row['sourceEntityCik'] for row in result['segments']} == {'0000000123'}


def test_unknown_ticker_identity_cannot_fall_back_to_company_lookup(monkeypatch):
    from unittest.mock import Mock

    import sec_mcp.sec_client
    s._cache.clear()
    resolver = Mock(side_effect=ValueError('Unknown exact ticker'))
    monkeypatch.setattr(sec_mcp.sec_client, 'get_sec_client', lambda: SimpleNamespace(resolve_cik=resolver))
    fetch = Mock()
    monkeypatch.setattr(s, '_xbrl_for', fetch)
    assert s.get_dimensional_segments('UNKNOWN', '10-Q') is None
    fetch.assert_not_called()


def test_newmain_coverage_metadata_uses_verified_same_context(monkeypatch):
    import sec_mcp.sec_client
    s._cache.clear()
    monkeypatch.setattr(sec_mcp.sec_client, 'get_sec_client', lambda: SimpleNamespace(resolve_cik=lambda ticker, **kwargs: '0000000123'))
    monkeypatch.setattr(sec_mcp.sec_client, 'get_form_alternatives', lambda form: [form])
    filing = SimpleNamespace(accession_no='coverage-api', form='10-Q', report_date='2026-06-30')
    xbrl = SimpleNamespace(facts=structured(RawFacts(partition())), period_of_report='2026-06-30', entity_info={})
    monkeypatch.setattr(s, '_xbrl_for', lambda *args: (filing, xbrl))
    meta = s.get_dimensional_segments('TEST', '10-Q')['source_meta']
    assert meta['totalRevenue'] == meta['segmentsTotalRevenue'] == 100
    assert meta['segmentsCoverage'] == 1.0 and meta['segmentsSumCheck'] == 'ok'
    assert meta['geographyCoverage'] is None and meta['geographySumCheck'] == 'unavailable'
