"""Historical issuer lineage is date-bounded evidence, not a ticker alias."""

from copy import deepcopy

from sec_mcp.sec_client import _merge_company_facts


def test_predecessor_after_reorganization_and_undated_facts_are_excluded():
    primary = {"cik": 2115436, "facts": {}}
    predecessor = {"cik": 34088, "facts": {"us-gaap": {"Revenues": {
        "units": {"USD": [
            {"end": "2026-06-30", "val": 10, "accn": "historic"},
            {"end": "2026-09-30", "val": 20, "accn": "subsidiary"},
            {"val": 30, "accn": "undated"},
            {"end": "2026-02-31", "val": 40, "accn": "invalid"},
        ]}
    }}}}
    original = deepcopy(predecessor)
    result = _merge_company_facts(primary, predecessor)
    facts = result["facts"]["us-gaap"]["Revenues"]["units"]["USD"]
    assert [(f["accn"], f["val"]) for f in facts] == [("historic", 10)]
    assert facts[0]["_sourceCik"] == "0000034088"
    assert result["cik"] == 2115436
    assert result["_lineageEvidence"]["lastPeriodEnd"] == "2026-06-30"
    assert predecessor == original


def test_unproved_issuer_pair_is_not_merged():
    primary = {"cik": 1390777, "facts": {}}
    unrelated = {"cik": 1075531, "facts": {"us-gaap": {"Revenue": {}}}}
    assert _merge_company_facts(primary, unrelated) is primary
