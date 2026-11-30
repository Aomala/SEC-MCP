"""Role-scoped structure proof; numeric coincidence never authorizes a chart."""

from types import SimpleNamespace

from sec_mcp.graph import segments as s
from sec_mcp.graph.segment_contract import verified_segment_payload
from tests.test_segment_context_integrity import PRODUCT, REVENUE, RawFacts, fact, partition, view
from tests.test_segment_endpoint_contract import payload

AXIS = s._qname(PRODUCT)
CONCEPT = s._qname(REVENUE)
ONE = "test_OneMember"
TWO = "test_TwoMember"


def network(edges=None, role="https://issuer.example/Revenue"):
    return {
        "role": role,
        "edges": edges
        or {
            AXIS: {"test_Domain"},
            "test_Domain": {ONE, TWO},
            ONE: set(),
            TWO: set(),
            CONCEPT: set(),
        },
    }


def test_numeric_reconciliation_does_not_prove_structure():
    result = view(partition())
    assert result["reconciles"] and not result["chartEligible"]
    assert result["structuralProof"]["status"] == "unproved"


def test_flat_same_role_hierarchy_authorizes_current_member_frontier():
    result = view(partition(), networks=[network()])
    assert result["chartEligible"] and result["structuralProof"]["selectedMembers"] == [ONE, TWO]


def test_axis_and_revenue_in_different_roles_do_not_combine():
    first = network()
    first["edges"].pop(CONCEPT)
    second = network({CONCEPT: set()}, role="https://issuer.example/Other")
    assert not view(partition(), networks=[first, second])["chartEligible"]


def test_missing_member_or_wrong_axis_does_not_authorize_chart():
    first = network()
    first["edges"]["test_Domain"] = {ONE}
    assert not view(partition(), networks=[first])["chartEligible"]
    first = network()
    first["edges"]["other_Axis"] = first["edges"].pop(AXIS)
    assert not view(partition(), networks=[first])["chartEligible"]


def test_conflicting_roles_do_not_choose_convenient_frontier():
    rows = [
        fact(150),
        fact(100, "test:ParentMember"),
        fact(60, "test:ChildOneMember"),
        fact(40, "test:ChildTwoMember"),
        fact(50, "test:OtherMember"),
    ]
    parents = {
        AXIS: {"test_Domain"},
        CONCEPT: set(),
        "test_Domain": {"test_ParentMember", "test_OtherMember"},
        "test_ParentMember": {"test_ChildOneMember", "test_ChildTwoMember"},
    }
    flat = {
        AXIS: {"test_Domain"},
        CONCEPT: set(),
        "test_Domain": {
            "test_ParentMember",
            "test_ChildOneMember",
            "test_ChildTwoMember",
            "test_OtherMember",
        },
    }
    result = view(
        rows, networks=[network(parents), network(flat, role="https://issuer.example/Conflicting")]
    )
    assert not result["chartEligible"] and "Conflicting" in result["structuralProof"]["reason"]
    assert result["rows"] == [] and result["verifiedFacts"]


def test_cycle_or_shared_descendant_is_not_a_partition():
    cycle = network()
    cycle["edges"][ONE] = {AXIS}
    assert not view(partition(), networks=[cycle])["chartEligible"]
    edges = {
        AXIS: {"test_Domain"},
        CONCEPT: set(),
        "test_Domain": {ONE, TWO},
        ONE: {"test_SharedMember"},
        TWO: {"test_SharedMember"},
    }
    proof = s._structural_partition(
        {ONE: [], TWO: [], "test_SharedMember": []}, AXIS, CONCEPT, [network(edges)]
    )
    assert proof["status"] == "unproved" and "Overlapping" in proof["reason"]


def test_income_components_are_not_product_segments_even_with_hierarchy():
    rows = [
        fact(100),
        fact(70, "issuer:SalesAndOtherOperatingRevenueMember"),
        fact(30, "issuer:IncomeFromEquityAffiliatesMember"),
    ]
    edges = {
        AXIS: {"issuer_Domain"},
        CONCEPT: set(),
        "issuer_Domain": {
            "issuer_SalesAndOtherOperatingRevenueMember",
            "issuer_IncomeFromEquityAffiliatesMember",
        },
    }
    result = view(rows, networks=[network(edges)])
    assert not result["chartEligible"] and "Income-statement" in result["structuralProof"]["reason"]


def test_contract_rejects_numeric_only_cached_payload():
    p = payload()
    view_ = p["source_meta"]["viewChecks"]["product"]
    view_.pop("structuralProof")
    assert verified_segment_payload(p, "TEST", "quarter", "segments", expected_cik="123") is None


def test_malformed_cached_structure_fails_closed_without_raising():
    for members in ([["nested"]], [{"member": "wrong"}], [None], "wrong"):
        p = payload()
        p["source_meta"]["viewChecks"]["product"]["structuralProof"]["selectedMembers"] = members
        assert (
            verified_segment_payload(p, "TEST", "quarter", "segments", expected_cik="123") is None
        )
    p = payload()
    p["source_meta"]["viewChecks"]["product"]["structuralProof"]["selectedMembers"] = ["wrong"]
    assert verified_segment_payload(p, "TEST", "quarter", "segments", expected_cik="123") is None


def test_actual_edgartools_presentation_models_are_supported():
    # Runs on both the locked and current production dependency environments.
    from edgar.xbrl.models import PresentationNode, PresentationTree

    edges = network()["edges"]
    nodes = {
        key: PresentationNode(element_id=key, children=sorted(children))
        for key, children in edges.items()
    }
    tree = PresentationTree(
        role_uri="https://issuer.example/Revenue",
        definition="Revenue",
        root_element_id=AXIS,
        all_nodes=nodes,
    )
    facts = RawFacts(partition())
    facts.xbrl.parser.presentation_trees = {tree.role_uri: tree}
    actual = s._presentation_networks(facts)
    assert view(partition(), networks=actual)["chartEligible"]


def test_central_public_arrays_withhold_numeric_only_and_preserve_partial_facts(monkeypatch):
    import sec_mcp.sec_client

    s._cache.clear()
    monkeypatch.setattr(
        sec_mcp.sec_client,
        "get_sec_client",
        lambda: SimpleNamespace(resolve_cik=lambda *a, **k: "0000000123"),
    )
    monkeypatch.setattr(sec_mcp.sec_client, "get_form_alternatives", lambda f: [f])
    filing = SimpleNamespace(accession_no="no-structure", form="10-Q", report_date="2026-06-30")
    xbrl = SimpleNamespace(
        facts=RawFacts(partition()), period_of_report="2026-06-30", entity_info={}
    )
    monkeypatch.setattr(s, "_xbrl_for", lambda *a: (filing, xbrl))
    result = s.get_dimensional_segments("TEST", "10-Q")
    assert result["segments"] == [] and len(result["verifiedFacts"]["segments"]) == 2
    assert all(
        r["pct"] is None and r["chartEligible"] is False
        for r in result["verifiedFacts"]["segments"]
    )
    assert result["source_meta"]["segmentsChartEligible"] is False


def test_shared_unreported_descendant_also_blocks_chart():
    edges = {
        AXIS: {"test_Domain"},
        CONCEPT: set(),
        "test_Domain": {ONE, TWO},
        ONE: {"test_UnreportedSharedMember"},
        TWO: {"test_UnreportedSharedMember"},
    }
    result = view(partition(), networks=[network(edges)])
    assert result["reconciles"] and not result["chartEligible"]
    assert "unreported descendants" in result["structuralProof"]["reason"]
