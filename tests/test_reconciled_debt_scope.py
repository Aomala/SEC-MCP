import pandas as pd
import pytest

from sec_mcp.financials import _reconciled_debt_components


def frame(rows):
    data = pd.DataFrame(
        [
            {
                "concept": tag,
                "value": value,
                "units": unit,
                "start": None,
                "end": end,
                "accn": "filing-1",
            }
            for tag, value, unit, end in rows
        ]
    )
    data.attrs.update(
        reporting_currency="USD", period_end="2025-12-31", accession="filing-1", form_type="10-K"
    )
    return data


def evidence():
    # Public MAR2025 debt table: https://www.sec.gov/Archives/edgar/data/1048286/000104828626000007/mar-20251231.htm
    # The bare LongTermDebt fact is explicitly the "Other" row, not the total.
    return [
        ("LongTermDebt", 23e6, "USD", "2025-12-31"),
        ("DebtAndCapitalLeaseObligations", 16204e6, "USD", "2025-12-31"),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent", 1209e6, "USD", "2025-12-31"),
        ("LongTermDebtAndCapitalLeaseObligations", 14995e6, "USD", "2025-12-31"),
    ]


def test_reported_total_reconciliation_recovers_scope_from_other_note_subset():
    result = _reconciled_debt_components(frame(evidence()))
    assert result["total"] == 16204e6
    assert result["current"] == 1209e6 and result["noncurrent"] == 14995e6


@pytest.mark.parametrize(
    "changed", [("currency", 2), ("date", 2), ("missing", 2), ("conflict", 1), ("principal", 1)]
)
def test_scope_proof_rejects_mixed_context_missing_conflicts_and_carrying_value_differences(
    changed,
):
    rows = evidence()
    kind, i = changed
    if kind == "currency":
        rows[i] = (rows[i][0], rows[i][1], "EUR", rows[i][3])
    elif kind == "date":
        rows[i] = (rows[i][0], rows[i][1], rows[i][2], "2024-12-31")
    elif kind == "missing":
        rows.pop(i)
    elif kind == "conflict":
        rows.append((rows[i][0], rows[i][1] + 1000, rows[i][2], rows[i][3]))
    elif kind == "principal":
        rows[i] = (rows[i][0], rows[i][1] + 2000000, rows[i][2], rows[i][3])
    assert _reconciled_debt_components(frame(rows)) is None


def test_ifrs_current_noncurrent_borrowings_are_a_distinct_nonoverlapping_scope():
    rows = [
        ("Borrowings", 500, "USD", "2025-12-31"),
        ("CurrentBorrowings", 100, "USD", "2025-12-31"),
        ("NoncurrentBorrowings", 400, "USD", "2025-12-31"),
    ]
    assert _reconciled_debt_components(frame(rows))["total"] == 500


def test_reconciled_zero_is_preserved_but_absence_is_not_zero():
    rows = [
        ("Borrowings", 0, "USD", "2025-12-31"),
        ("CurrentBorrowings", 0, "USD", "2025-12-31"),
        ("NoncurrentBorrowings", 0, "USD", "2025-12-31"),
    ]
    assert _reconciled_debt_components(frame(rows))["total"] == 0
    assert _reconciled_debt_components(frame(rows[:2])) is None


def test_long_term_table_does_not_discard_separate_short_term_borrowings():
    rows = [
        ("DebtAndCapitalLeaseObligations", 64997e6, "USD", "2025-12-31"),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent", 6056e6, "USD", "2025-12-31"),
        ("LongTermDebtAndCapitalLeaseObligations", 58941e6, "USD", "2025-12-31"),
        ("ShortTermBorrowings", 2005e6, "USD", "2025-12-31"),
    ]
    assert _reconciled_debt_components(frame(rows)) is None
    assert _reconciled_debt_components(frame(rows[:-1]), existing_short_term_debt=2005e6) is None


def test_existing_current_debt_is_not_double_counted_when_same_proven_current_scope():
    assert (
        _reconciled_debt_components(frame(evidence()), existing_short_term_debt=1209e6)["total"]
        == 16204e6
    )
