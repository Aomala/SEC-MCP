"""Reviewed filing metadata, never numeric answer overrides.

Policies are accession-scoped: they cannot silently carry to a new filing,
issuer, fiscal year or taxonomy change. New entries require source evidence.
The generic resolver still checks period, currency and concept context.
"""

from __future__ import annotations

_POLICIES = {
    "0001213900-25-044439": {
        "cik": "1935172",
        "revenue_concept": "RevenueFromContractWithCustomerIncludingAssessedTax",
        "revenue_label": "Consolidated net revenues",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1935172/000121390025044439/ea0238811-20f_xiaoicorp.htm",
        "evidence_section": "Consolidated Statements of Operations, F-5, and Note 2(q), F-20; Revenues tag in the note describes expected future recognition of remaining performance obligations",
    },
    "0001213900-26-037687": {
        "cik": "1981662",
        "revenue_concept": "Revenues",
        "revenue_label": "Consolidated revenues from IVF and referral services",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1981662/000121390026037687/ea0283766-20f_newgenivf.htm",
        "evidence_section": "Consolidated Statements of Operations and Note 18; competing contract-revenue tag represents the geographic long-lived-assets total rather than revenue",
    },
    "0001213900-25-100369": {
        "cik": "1954594",
        "revenue_concept": "Revenues",
        "revenue_label": "Consolidated revenues",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1954594/000121390025100369/ea0261580-20f_haoxi.htm",
        "evidence_section": "Consolidated Statements of Operations and Note 2(k); contract-revenue tag describes revenue from beginning customer advances, a subset of total revenues",
    },
    "0001213900-25-097949": {
        "cik": "1972074",
        "reporting_currency": "MYR",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1972074/000121390025097949/ea0257854-20f_linkers.htm",
        "evidence_section": "Note 2.16 Functional and presentation currency, F-21; consolidated statements presented in RM, distinct from parent functional USD",
    },
    "0001493152-26-023516": {
        "cik": "2023796",
        "reporting_currency": "SGD",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/2023796/000149315226023516/form20-f.htm",
        "evidence_section": "Foreign Exchange Risk; explicitly identifies the Singapore dollar as reporting currency",
    },
    "0001493152-26-016874": {
        "cik": "1211805",
        "reporting_currency": "USD",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1211805/000149315226016874/form10-k.htm",
        "evidence_section": "Note 2(b), Functional currency, F-8; consolidated financial statements F-3 and F-4 in U.S. dollars",
    },
    "0001493152-26-053237": {
        "cik": "1211805",
        "reporting_currency": "USD",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1211805/000149315226053237/form10-q.htm",
        "evidence_section": "Part I Item 1; financial statement headers on pages 1, 3, 4 and 6 state U.S. dollars in thousands",
    },
    "0001213900-25-035542": {
        "cik": "1989930",
        "reporting_currency": "MYR",
        "revenue_concept": "Revenue",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1989930/000121390025035542/ea0238693-20f_founder.htm",
        "evidence_section": "Consolidated statements of profit or loss; Note 16 Total Revenue; MYR presentation and USD convenience columns",
    },
    "0001213900-26-033208": {
        "cik": "1821424",
        "reporting_currency": "CNY",
        "revenue_concept": "Revenues",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1821424/000121390026033208/ea0282756-20f_ucommune.htm",
        "evidence_section": "Consolidated statements of operations; CNY presentation and USD convenience columns",
    },
    "0001185185-26-001520": {
        "cik": "1876766",
        "reporting_currency": "USD",
        "revenue_concept": "RevenueFromContractWithCustomerIncludingAssessedTax",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1876766/000118518526001520/licn20f123125.htm",
        "evidence_section": "Consolidated statements of operations; total revenues versus pre-IPO advisory service revenue",
    },
    "0000104169-26-000055": {
        "cik": "104169",
        "revenue_concept": "Revenues",
        "revenue_label": "Total revenues including membership and other income",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/104169/000010416926000055/wmt-20260131.htm",
        "evidence_section": "Consolidated Statements of Income, page 52; Total revenues after Net sales and Membership and other income",
    },
    "0000104169-26-000154": {
        "cik": "104169",
        "revenue_concept": "Revenues",
        "revenue_label": "Total revenues including membership and other income",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/104169/000010416926000154/wmt-20260731.htm",
        "evidence_section": "Condensed Consolidated Statements of Income; Total revenues, three- and six-month contexts",
    },
    "0001527541-26-000050": {
        "cik": "1527541",
        "revenue_concept": "Revenues",
        "revenue_label": "Total revenue including rental and other revenue",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1527541/000152754126000050/whlr-20251231.htm",
        "evidence_section": "Consolidated Statements of Operations, page 46; Rental revenues plus Other revenues",
    },
    "0001683168-26-002561": {
        "cik": "1709628",
        "revenue_concept": "RevenueFromContractWithCustomerExcludingAssessedTax",
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/1709628/000168316826002561/cloudastructure_i10k-123125.htm",
        "evidence_section": "Note 3 Revenue from Contracts with Customers, F-12; precise total, versus rounded Revenues tag",
    },
    "0000093410-26-000078": {
        "cik": "93410",
        "revenue_concept": "Revenues",
        "revenue_label": "Total Revenues and Other Income",
        "allow_revenue_cost_gross_profit": False,
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/93410/000009341026000078/cvx-20251231.htm",
        "evidence_section": "Consolidated Statement of Income, page 65; Total Revenues and Other Income, distinct from Sales and other operating revenues",
    },
    "0000093410-26-000200": {
        "cik": "93410",
        "revenue_concept": "Revenues",
        "revenue_label": "Total Revenues and Other Income",
        "allow_revenue_cost_gross_profit": False,
        "evidence_url": "https://www.sec.gov/Archives/edgar/data/93410/000009341026000200/cvx-20260930.htm",
        "evidence_section": "Consolidated Statement of Income, page 3; Total Revenues and Other Income, distinct from Sales and other operating revenues",
    },
}


def reviewed_filing_policy(cik: str | int, accession: str | None) -> dict:
    """Return proven metadata only for the exact issuer and accession."""
    row = _POLICIES.get(accession or "")
    if row is None or str(cik).lstrip("0") != row["cik"]:
        return {}
    return {**row, "reviewed_at": "2026-11-26", "policy_version": 1}
