"""Select facts by filing context, never by row order or numerical size.

The caller may provide ``period_end``, ``period_start``, ``accession`` and
``reporting_currency`` in DataFrame.attrs.  Missing facts stay missing: a
previous year, transaction date, alternate currency or acquisition stub is
not a substitute for the requested financial statement context.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import pandas as pd

_ANCHORS = {
    "Assets", "Liabilities", "StockholdersEquity", "Equity",
    "Revenue", "Revenues", "SalesRevenueNet", "NetIncomeLoss", "ProfitLoss",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RevenueFromContractsWithCustomers", "RevenuesNetOfInterestExpense",
    "OperatingIncomeLoss", "NetCashProvidedByUsedInOperatingActivities",
    "CashFlowsFromUsedInOperatingActivities", "CashAndCashEquivalents",
    "CashAndCashEquivalentsAtCarryingValue",
}
_QUARTER_BANDS = {"Q1": (65, 115), "Q2": (155, 205), "H1": (155, 205),
                  "Q3": (245, 295), "M9": (245, 295), "Q4": (65, 115)}
# Currency codes, not arbitrary three-letter physical units (KGM, KWH, BBL).
_CURRENCIES = frozenset([
    'AED', 'AFN', 'ALL', 'AMD', 'ANG', 'AOA', 'ARS', 'AUD', 'AWG', 'AZN', 'BAM', 'BBD',
    'BDT', 'BGN', 'BHD', 'BIF', 'BMD', 'BND', 'BOB', 'BOV', 'BRL', 'BSD', 'BTN', 'BWP',
    'BYN', 'BZD', 'CAD', 'CDF', 'CHE', 'CHF', 'CHW', 'CLF', 'CLP', 'CNY', 'COP', 'COU',
    'CRC', 'CUC', 'CUP', 'CVE', 'CZK', 'DJF', 'DKK', 'DOP', 'DZD', 'EGP', 'ERN', 'ETB',
    'EUR', 'FJD', 'FKP', 'GBP', 'GEL', 'GHS', 'GIP', 'GMD', 'GNF', 'GTQ', 'GYD', 'HKD',
    'HNL', 'HRK', 'HTG', 'HUF', 'IDR', 'ILS', 'INR', 'IQD', 'IRR', 'ISK', 'JMD', 'JOD',
    'JPY', 'KES', 'KGS', 'KHR', 'KMF', 'KPW', 'KRW', 'KWD', 'KYD', 'KZT', 'LAK', 'LBP',
    'LKR', 'LRD', 'LSL', 'LYD', 'MAD', 'MDL', 'MGA', 'MKD', 'MMK', 'MNT', 'MOP', 'MRU',
    'MUR', 'MVR', 'MWK', 'MXN', 'MXV', 'MYR', 'MZN', 'NAD', 'NGN', 'NIO', 'NOK', 'NPR',
    'NZD', 'OMR', 'PAB', 'PEN', 'PGK', 'PHP', 'PKR', 'PLN', 'PYG', 'QAR', 'RON', 'RSD',
    'RUB', 'RWF', 'SAR', 'SBD', 'SCR', 'SDG', 'SEK', 'SGD', 'SHP', 'SLE', 'SLL', 'SOS',
    'SRD', 'SSP', 'STN', 'SVC', 'SYP', 'SZL', 'THB', 'TJS', 'TMT', 'TND', 'TOP', 'TRY',
    'TTD', 'TWD', 'TZS', 'UAH', 'UGX', 'USD', 'USN', 'UYI', 'UYU', 'UYW', 'UZS', 'VED',
    'VES', 'VND', 'VUV', 'WST', 'XAF', 'XAG', 'XAU', 'XBA', 'XBB', 'XBC', 'XBD', 'XCD',
    'XCG', 'XDR', 'XOF', 'XPD', 'XPF', 'XPT', 'XSU', 'XUA', 'YER', 'ZAR', 'ZMW', 'ZWG',
    'ZWL',
])


def local_name(value: object) -> str:
    name = str(value)
    return re.split(r"[:}]", name)[-1].removeprefix("us-gaap_").removeprefix("ifrs-full_")


def unit_currency(value: object) -> str | None:
    """Recognize a monetary numerator without relabeling physical units."""
    if not isinstance(value, str):
        return None
    numerator = value.strip().split("/", 1)[0].strip()
    numerator = re.sub(r"^iso4217[:_]", "", numerator, flags=re.IGNORECASE).upper()
    return numerator if numerator in _CURRENCIES else None


def normalize_unit(value: object) -> str:
    text = str(value).strip()
    currency = unit_currency(text)
    if currency is None:
        return text
    parts = text.split("/", 1)
    return currency + ("/" + parts[1].strip() if len(parts) == 2 else "")


def _column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if name in frame.columns), None)


def _date(value: object) -> pd.Timestamp | None:
    date = pd.to_datetime(value, errors="coerce")
    return None if date is None or pd.isna(date) else date.normalize()


@dataclass(frozen=True)
class SelectedFact:
    value: float
    concept: str
    start: str | None
    end: str | None
    unit: str | None
    accession: str | None

    @property
    def context(self) -> tuple:
        return self.start, self.end, self.unit, self.accession


def prepare_fact_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Build an extraction-local immutable selection view once.

    Original facts are never changed. The prepared columns travel with pandas
    row filtering, so the quality/currency views retain aligned annotations.
    This is not a global cache: each extraction prepares its own fresh copy.
    Callers must not modify fact values in this private prepared view.
    """
    work = frame.copy()
    c = _column(work, ("concept", "Concept", "tag", "Tag"))
    v = _column(work, ("value", "Value", "val"))
    if c is None or v is None:
        return pd.DataFrame()
    work["_name"] = work[c].map(local_name)
    work["_value"] = pd.to_numeric(work[v], errors="coerce")
    for col, aliases in (("_start", ("start", "startDate")),
                         ("_end", ("end", "period", "Period", "endDate"))):
        actual = _column(work, aliases)
        work[col] = pd.to_datetime(work[actual], errors="coerce") if actual else pd.NaT
    work["_days"] = (work["_end"] - work["_start"]).dt.days
    unit = _column(work, ("units", "unit", "Unit"))
    work["_unit"] = work[unit].map(normalize_unit) if unit else None
    acc = _column(work, ("accn", "accession", "accession_number"))
    work["_accession"] = work[acc].astype(str) if acc else None
    work.attrs["_selection_prepared"] = True
    return work


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.attrs.get("_selection_prepared") and all(
        column in frame.columns for column in
        ("_name", "_value", "_start", "_end", "_days", "_unit", "_accession")
    )
    work = frame if prepared else prepare_fact_frame(frame)
    if work.empty:
        return work
    acc = _column(work, ("accn", "accession", "accession_number"))
    requested_acc = frame.attrs.get("accession")
    if requested_acc and acc:
        def normalize(x):
            return str(x).replace("-", "")
        work = work[work["_accession"].map(normalize) == normalize(requested_acc)]
    ccy = frame.attrs.get("reporting_currency")
    if ccy and _column(work, ("units", "unit", "Unit")):
        ccy = normalize_unit(ccy)
        monetary = work["_unit"].map(unit_currency).notna()
        work = work[~monetary | work["_unit"].str.split("/").str[0].eq(ccy)]
    return work


def _eligible_flows(work: pd.DataFrame, preference: str | None, fp: str | None) -> pd.DataFrame:
    flows = work[work["_start"].notna() & work["_end"].notna()]
    if preference == "annual":
        return flows[flows["_days"].between(340, 400)]
    if preference == "quarter_only":
        return flows[flows["_days"].between(65, 115)]
    if preference in ("quarterly", "standalone_q"):
        # Extraction supplies uniform YTD flows; its existing decumulation
        # computes the standalone quarter after all fields share this basis.
        if fp and fp.upper() in _QUARTER_BANDS:
            low, high = _QUARTER_BANDS[fp.upper()]
            return flows[flows["_days"].between(low, high)]
        return flows[flows["_days"].between(65, 115)
                     | flows["_days"].between(155, 205)
                     | flows["_days"].between(245, 295)]
    return flows


def select_fact(
    frame: pd.DataFrame | None,
    concept: str,
    period_index: int = 0,
    *,
    match_mode: str = "exact",
    duration_pref: str | None = None,
    target_fp: str | None = None,
    instant: bool = False,
) -> SelectedFact | None:
    """Return one unambiguous value and its context, or None.

    The target date is chosen from the entire financial statement before
    looking for the requested concept. Consequently a missing current tag
    cannot silently advance to its most recent historical occurrence.
    """
    if frame is None or frame.empty or period_index < 0:
        return None
    work = _prepare(frame)
    if work.empty:
        return None
    if match_mode == "exact":
        matches = work[work["_name"].eq(local_name(concept))]
    else:
        matches = work[work["_name"].str.contains(concept, case=False, regex=False, na=False)]
    if matches.empty:
        return None

    anchors = work[work["_name"].isin(_ANCHORS)]
    if anchors.empty:
        anchors = work
    # When resolving an instant, filing form supplies the matching annual or
    # interim anchor class; it does not impose a duration on the instant.
    anchor_pref = duration_pref
    form = str(frame.attrs.get("form_type") or "").upper()
    if not anchor_pref:
        anchor_pref = "annual" if form in ("10-K", "10-K/A", "20-F", "20-F/A", "40-F") else None
    anchor_flows = _eligible_flows(anchors, anchor_pref, target_fp)
    anchor_dates = anchor_flows["_end"] if not anchor_flows.empty else anchors["_end"]
    explicit = _date(frame.attrs.get("period_end") or frame.attrs.get("filing_report_date"))
    dates = sorted({x.normalize() for x in anchor_dates.dropna()
                    if explicit is None or x <= explicit}, reverse=True)
    if explicit is not None:
        dates = [explicit] + [x for x in dates if x != explicit]
    if dates:
        if period_index >= len(dates):
            return None
        end = dates[period_index]
        matches = matches[matches["_end"].eq(end)]
    elif explicit is not None or period_index:
        return None
    else:
        # Compatibility for tiny synthetic/legacy frames without any date
        # columns; ambiguity still fails closed. Production frames have dates.
        end = None
    if matches.empty:
        return None

    if instant or (duration_pref is None and matches["_start"].isna().all()):
        matches = matches[matches["_start"].isna()]
    elif duration_pref:
        matches = _eligible_flows(matches, duration_pref, target_fp)
        if matches.empty:
            return None
        if matches["_start"].notna().any():
            start = _date(frame.attrs.get("period_start")) if period_index == 0 else None
            aligned = anchor_flows[anchor_flows["_end"].eq(end)] if end is not None else anchor_flows
            if start is None and not aligned.empty:
                # One common fiscal start, chosen independently of the metric.
                # YTD uses the longest supported duration at that period end.
                starts = aligned["_start"].dropna()
                if not starts.empty:
                    start = starts.min()
            if start is not None:
                matches = matches[matches["_start"].eq(start)]
    if matches.empty:
        return None

    # Equal duplicate reports are harmless; different units, contexts or
    # values are not. Never dedupe a conflicting fact by arbitrary row order.
    context_cols = ["_name", "_start", "_end", "_unit"]
    if len(matches[context_cols].drop_duplicates()) != 1:
        return None
    values = matches["_value"].dropna().unique()
    if len(values) != 1 or not math.isfinite(float(values[0])):
        return None
    row = matches.iloc[0]
    def stringify(x):
        return x.date().isoformat() if pd.notna(x) else None
    accessions = matches["_accession"].dropna().unique()
    return SelectedFact(float(values[0]), str(row["_name"]), stringify(row["_start"]),
                        stringify(row["_end"]), row["_unit"],
                        str(accessions[0]) if len(accessions) == 1 else None)
