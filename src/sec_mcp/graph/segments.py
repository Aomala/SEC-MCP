"""Revenue dimensions with exact periods, units, and dimensional contexts.

Period end alone cannot distinguish a quarter from YTD. Display labels cannot
distinguish customer geography from origin geography or a consolidated figure
from a subtotal. Ambiguous contexts and unreconciled partitions fail closed.
"""
from __future__ import annotations

import copy
import datetime as dt
import logging
import math
import re
import threading
from decimal import Decimal, InvalidOperation

from sec_mcp.config import get_config

log = logging.getLogger(__name__)
EXTRACTOR_VERSION = "segments-context-v5"
_REVENUE_CONCEPTS = (
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
    "us-gaap:Revenues", "us-gaap:SalesRevenueNet",
    "us-gaap:RevenuesNetOfInterestExpense",
    "ifrs-full:RevenueFromContractsWithCustomers", "ifrs-full:Revenue",
)
_BUSINESS_AXES = ("us-gaap_StatementBusinessSegmentsAxis",)
_PRODUCT_AXES = ("srt_ProductOrServiceAxis",)
_GEO_AXES = ("srt_StatementGeographicalAxis", "us-gaap_StatementGeographicalAxis",
             "ifrs-full_GeographicalAreasAxis")
_GEO_WORDS = ("americas", "europe", "china", "japan", "asia", "united states",
              "international", "emea", "apac", "canada", "rest of", "domestic",
              "foreign", "other countries", "latin america", "middle east")
_cache: dict[tuple, dict] = {}
_lock = threading.Lock()


def _qname(value):
    return str(value or "").replace(":", "_", 1)


def _date(value):
    try:
        return dt.date.fromisoformat(str(value)[:10]).isoformat()
    except (TypeError, ValueError):
        return None


def _present(value):
    return value is not None and not (isinstance(value, float) and math.isnan(value))


def _number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def _currency(row):
    if row.get("_monetary_unit_valid") is False:
        return None
    # Prefer currency resolved by edgartools from the actual unit measure.
    currency = row.get("currency")
    if _present(currency) and re.fullmatch(r"[A-Za-z]{3}", str(currency)):
        return str(currency).upper()
    match = re.fullmatch(r"(?:(?:u_|U_)?(?:iso4217:)?)([A-Za-z]{3})",
                         str(row.get("unit_ref") or ""))
    return match.group(1).upper() if match else None


def _dimensions(row):
    result = {}
    for key, value in row.items():
        if str(key).startswith("dim_") and _present(value):
            if not isinstance(value, str) or not value:
                return None
            result[_qname(str(key)[4:])] = _qname(value)
    if row.get("is_dimensioned") and not result:
        return None  # A member label does not prove a complete context.
    return result


def _in_period(row, report_date, period_kind):
    start, end = _date(row.get("period_start")), _date(row.get("period_end"))
    if not start or end != report_date:
        return False
    days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1
    low, high = (300, 400) if period_kind == "annual" else (75, 105)
    return low <= days <= high


def _precision(row):
    """Half a reported rounding unit; missing precision supplies no allowance."""
    try:
        decimals = int(row.get("decimals"))
        return Decimal(10) ** -decimals / 2 if -15 <= decimals <= 15 else Decimal(0)
    except (TypeError, ValueError, OverflowError):
        return Decimal(0)


def _same_value(records):
    values = {_number(row.get("numeric_value")) for row in records}
    return None not in values and len(values) == 1


def _member_label(row, member):
    for field in ("dimension_member_label", "member_label", "dimension_label"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.replace("[Member]", "").strip()
    local = re.sub(r"(Member|Domain)$", "", member.split("_", 1)[-1])
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", local)


def _hierarchy(facts):
    """Definition-linkbase parent/child evidence, never inferred from sums."""
    parser = getattr(getattr(facts, "xbrl", None), "parser", None)
    domains = getattr(parser, "domains", {}) or {}
    return {_qname(parent): {_qname(child) for child in getattr(domain, "members", [])}
            for parent, domain in domains.items()}


def _presentation_networks(facts):
    """Keep SEC presentation edges scoped to their original extended role."""
    parser = getattr(getattr(facts, "xbrl", None), "parser", None)
    trees = getattr(parser, "presentation_trees", {}) or {}
    result = []
    for role, tree in trees.items():
        nodes = getattr(tree, "all_nodes", {}) or {}
        edges = {_qname(key): {_qname(child) for child in getattr(node, "children", [])}
                 for key, node in nodes.items()}
        result.append({"role": str(role), "edges": edges})
    return result


def _structural_partition(members, axis, concept, networks):
    """Prove one consistent role-scoped frontier of current reported members.

    A numeric sum is not hierarchy evidence. Every current member must be
    reachable under the exact axis in a role that also presents this revenue
    concept. Selected parents form an antichain and cover each current member
    exactly once. Conflicting qualifying roles fail closed.
    """
    candidates = []
    for network in networks or []:
        edges = network.get("edges") or {}
        if axis not in edges or concept not in edges:
            continue
        def descendants(root, edges=edges):
            seen, visiting = set(), set()
            def visit(node):
                if node in visiting:
                    raise ValueError("Cyclic presentation hierarchy")
                if node in seen:
                    return
                visiting.add(node)
                for child in edges.get(node, ()):
                    visit(child)
                visiting.remove(node)
                seen.add(node)
            visit(root)
            return seen - {root}
        try:
            reachable = descendants(axis)
            if not set(members).issubset(reachable):
                continue
            closure = {member: descendants(member) for member in members}
        except ValueError:
            return {"status": "unproved", "reason": "Cyclic role-scoped hierarchy"}
        selected = {member for member in members
                    if not any(member in closure[parent] for parent in members if parent != member)}
        if any(closure[left] & closure[right] for left in selected for right in selected if left != right):
            return {"status": "unproved", "reason": "Overlapping presentation branches, including unreported descendants"}
        if not selected or any(sum(member == parent or member in closure[parent] for parent in selected) != 1
                               for member in members):
            return {"status": "unproved", "reason": "Overlapping presentation branches"}
        candidates.append({"role": network.get("role"), "selected": selected})
    if not candidates:
        return {"status": "unproved", "reason": "No same-role axis/concept/member hierarchy evidence"}
    if len({tuple(sorted(c["selected"])) for c in candidates}) != 1:
        return {"status": "unproved", "reason": "Conflicting role-scoped member frontiers"}
    return {"status": "proved", "axis": axis, "concept": concept,
            "roleURIs": sorted({c["role"] for c in candidates}),
            "selectedMembers": sorted(candidates[0]["selected"]),
            "reportedMembers": sorted(members),
            "method": "Same-role axis reachability, antichain and unique coverage of current reported members"}


def _coarse_partition(members, hierarchy):
    """Keep reported parents; drop only linkbase-proven descendants.

    A coarse parent avoids assuming every descendant was tagged. Without
    hierarchy evidence an overlapping partition fails reconciliation instead.
    """
    descendants = set()
    for parent in members:
        pending, visited = list(hierarchy.get(parent, ())), {parent}
        while pending:
            child = pending.pop()
            if child in visited:
                if child == parent:
                    return None
                continue
            visited.add(child)
            if child in members:
                descendants.add(child)
            pending.extend(hierarchy.get(child, ()))
    return {member: rows for member, rows in members.items() if member not in descendants}


def _unavailable(reason, **metadata):
    return {"rows": [], "currency": None, "status": "unavailable", "reason": reason, **metadata}


def _axis_view(records, axes, *, report_date, period_kind, hierarchy=None, currency=None, networks=None):
    if not report_date or period_kind not in {"annual", "quarterly"}:
        return _unavailable("Requested filing date or duration is unavailable")
    hierarchy = hierarchy or {}
    for axis in axes:
        axis = _qname(axis)
        for concept in _REVENUE_CONCEPTS:
            concept = _qname(concept)
            relevant = [row for row in records if _qname(row.get("concept")) == concept
                        and _in_period(row, report_date, period_kind)]
            tagged = [row for row in relevant if axis in (_dimensions(row) or {})]
            if not tagged:
                continue
            # Never collapse additional business, consolidation, origin,
            # customer, scenario, or typed dimensions into a display label.
            exact = [row for row in tagged if set(_dimensions(row) or {}) == {axis}]
            if not exact:
                return _unavailable("Only qualified or multi-axis contexts are available", axis=axis, concept=concept)
            if any(_currency(row) is None for row in exact):
                return _unavailable("Unresolved monetary unit", axis=axis, concept=concept)
            units = {_currency(row) for row in exact}
            if currency:
                exact = [row for row in exact if _currency(row) == currency]
                if not exact:
                    return _unavailable("No facts in the requested native currency", axis=axis, concept=concept)
            elif len(units) != 1:
                return _unavailable("Multiple currencies require an explicit native currency", axis=axis, concept=concept)
            native = currency or next(iter(units))
            contexts = {(_date(row.get("period_start")), row.get("entity_identifier")) for row in exact}
            if len(contexts) != 1:
                return _unavailable("Conflicting duration starts or reporting entities", axis=axis, concept=concept)
            start, entity = next(iter(contexts))
            totals = [row for row in relevant if _dimensions(row) == {}
                      and _date(row.get("period_start")) == start
                      and row.get("entity_identifier") == entity and _currency(row) == native]
            if not totals or not _same_value(totals):
                return _unavailable("Missing or conflicting same-context reported total", axis=axis, concept=concept)
            total = _number(totals[0].get("numeric_value"))
            if total is None or total <= 0:
                return _unavailable("Reported total is not a positive monetary value", axis=axis, concept=concept)
            members = {}
            for row in exact:
                members.setdefault(_dimensions(row)[axis], []).append(row)
            if any(not _same_value(duplicates) for duplicates in members.values()):
                return _unavailable("Conflicting duplicate member facts", axis=axis, concept=concept)
            structure = _structural_partition(members, axis, concept, networks)
            if axis == "srt_ProductOrServiceAxis" and any(re.search(
                r"(IncomeFromEquityAffiliates|EquityInEarnings|OtherIncome|OperatingIncome|NetIncome|ProfitLoss|IncomeTax|PensionBenefits|OtherRevenueInterest|SalesAndOtherOperatingRevenue)Member$",
                member.split("_", 1)[-1]) for member in members):
                structure = {"status": "unproved", "reason": "Income-statement components do not establish product/service segments"}
            if structure["status"] == "proved":
                members = {member: members[member] for member in structure["selectedMembers"]}
            # Negative/zero facts may be genuine reconciling categories.
            amount = sum((_number(rows[0]["numeric_value"]) for rows in members.values()), Decimal(0))
            tolerance = max(Decimal(1), _precision(totals[0]) + sum(
                (_precision(rows[0]) for rows in members.values()), Decimal(0)))
            output, labels = [], set()
            for member, duplicates in members.items():
                row = duplicates[0]
                label = _member_label(row, member)
                if label.casefold() in labels:
                    return _unavailable("Different members share a display label", axis=axis, concept=concept)
                labels.add(label.casefold())
                value = _number(row["numeric_value"])
                output.append({"segment": label, "value": float(value),
                               "pct": round(float(value / total * 100), 1),
                               "currency": native, "periodStart": start,
                               "periodEnd": report_date, "periodBasis": period_kind,
                               "sourceConcept": concept, "sourceAxis": axis,
                               "sourceMember": member,
                               "sourceContexts": sorted({str(r.get("context_ref")) for r in duplicates
                                                         if r.get("context_ref")}),
                               "remainingDimensions": {},
                               "sourceEntityCik": str(int(entity)).zfill(10) if str(entity).isdigit() else None})
            output = sorted(output, key=lambda row: (-row["value"], row["sourceMember"]))
            if abs(amount - total) > tolerance:
                return _unavailable("Incomplete or overlapping member set; reported total does not reconcile",
                                    axis=axis, concept=concept, totalRevenue=float(total),
                                    breakdownSum=float(amount), currency=native,
                                    verifiedFacts=output, chartEligible=False, structuralProof=structure)
            return {"rows": output, "verifiedFacts": output,
                    "chartEligible": structure["status"] == "proved", "structuralProof": structure,
                    "currency": native, "status": "available", "reason": None,
                    "axis": axis, "concept": concept, "periodStart": start,
                    "periodEnd": report_date, "periodBasis": period_kind,
                    "totalRevenue": float(total), "breakdownSum": float(amount),
                    "reconciles": True, "percentageBasis": "Same-concept reported total",
                    "roundingTolerance": float(tolerance)}
    return _unavailable("No exact-period revenue facts on the requested axis")


def _raw_records(facts):
    # to_dataframe() deduplicates upstream. execute() preserves conflicts.
    records = [dict(row) for row in facts.query().execute()]
    units = getattr(getattr(facts, "xbrl", None), "units", None)
    if units is not None:
        for row in records:
            unit = units.get(row.get("unit_ref")) or {}
            measure = unit.get("measure", "")
            # edgartools' currency field also resolves the numerator of a
            # per-share unit. Revenue requires a simple monetary unit.
            valid = unit.get("type") == "simple" and bool(
                re.fullmatch(r"iso4217:[A-Za-z]{3}", str(measure)))
            row["_monetary_unit_valid"] = valid
            row["currency"] = measure.split(":")[-1].upper() if valid else None
    return records


def _axis_breakdown(facts, axes, *, report_date=None, period_kind=None, currency=None):
    """Compatibility wrapper; missing period metadata fails closed."""
    view = _axis_view(_raw_records(facts), axes, report_date=_date(report_date),
                      period_kind=period_kind, hierarchy=_hierarchy(facts), currency=currency)
    return view["rows"], view["currency"]


def _looks_geographic(rows):
    return len(rows) >= 2 and all(any(word in row["segment"].lower() for word in _GEO_WORDS)
                                 for row in rows)


def _apply_coverage(rows: list[dict], total: float | None) -> dict:
    """Measure a breakdown against consolidated revenue.

    `pct` used to be value ÷ Σ(segments), so it always summed to 100% even
    when the axis covered 42% of revenue (AMD) or double-counted it (CSX
    163%, INTC 133%, BKR geography 152%). Partial axes now get pct of TOTAL
    revenue; over-complete ones keep their relative split but are flagged —
    the members overlap, so neither split is trustworthy.
    """
    if not rows or not total or total <= 0:
        return {"coverage": None, "sumCheck": None}
    s = sum(r["value"] for r in rows)
    coverage = s / total
    if coverage <= 1.02:
        for r in rows:
            r["pct"] = round(100 * r["value"] / total, 1)
    check = "ok" if 0.98 <= coverage <= 1.02 else ("partial" if coverage < 0.98 else "exceeds_total")
    return {"coverage": round(coverage, 4), "sumCheck": check}

def _xbrl_for(ticker, form_type):
    import edgar
    edgar.set_identity(get_config().edgar_identity)
    filing = edgar.Company(ticker).get_filings(form=form_type, amendments=False).latest(1)
    return (filing, filing.xbrl()) if filing is not None else (None, None)


def get_dimensional_segments(ticker: str, form_type: str = "10-K") -> dict | None:
    """Verified dimensions, or empty views with explicit availability reasons.

    Existing segment/value/pct fields remain intact. Additional provenance
    records the duration, native currency and revenue definition for each view.
    """
    from sec_mcp.sec_client import get_form_alternatives, get_sec_client

    period = "quarterly" if form_type in {"10-Q", "10-Q/A", "6-K"} else "annual"
    try:
        raw_cik = get_sec_client().resolve_cik(ticker.upper(), prefer_current=True)
        if not str(raw_cik).isdigit():
            return None
        expected_cik = str(int(raw_cik)).zfill(10)
        filing = xbrl = None
        for alternative in get_form_alternatives(form_type):
            filing, xbrl = _xbrl_for(int(expected_cik), alternative)
            if xbrl is not None:
                break
        if xbrl is None:
            return None
        info = getattr(xbrl, "entity_info", None) or {}
        end = _date(getattr(xbrl, "period_of_report", None) or getattr(filing, "report_date", None))
        accession = str(getattr(filing, "accession_no", "") or "")
        key = (EXTRACTOR_VERSION, expected_cik, ticker.upper(), form_type, period, accession, end)
        if accession:
            with _lock:
                if key in _cache:
                    return copy.deepcopy(_cache[key])
        records, hierarchy = _raw_records(xbrl.facts), _hierarchy(xbrl.facts)
        networks = _presentation_networks(xbrl.facts)
        records = [row for row in records if str(row.get("entity_identifier", "")).isdigit()
                   and str(int(row["entity_identifier"])).zfill(10) == expected_cik]
        views = {name: _axis_view(records, axes, report_date=end, period_kind=period, hierarchy=hierarchy, networks=networks)
                 for name, axes in (("business", _BUSINESS_AXES), ("product", _PRODUCT_AXES), ("geographic", _GEO_AXES))}
        biz, prod, geo = (views[name]["rows"] for name in ("business", "product", "geographic"))
        region_business = _looks_geographic(biz)
        segs = prod or ([] if region_business else biz)
        seg_axis = "product" if prod else ("business" if segs else None)
        geo_axis = "geographic" if geo else None
        if not geo and region_business:
            geo, geo_axis = biz, "business"
        active = [views[axis] for axis in (seg_axis, geo_axis) if axis]
        if len({view["currency"] for view in active}) > 1 or len({view.get("periodStart") for view in active}) > 1:
            for view in views.values():
                if view["rows"]:
                    view.update(rows=[], status="unavailable", reason="Cross-view currency or duration conflict")
            segs, geo, seg_axis, geo_axis, active = [], [], None, None, []
        product_facts = views["product"].get("verifiedFacts") or []
        business_facts = views["business"].get("verifiedFacts") or []
        geographic_facts = views["geographic"].get("verifiedFacts") or []
        if not geographic_facts and _looks_geographic(business_facts):
            geographic_facts = business_facts
        chart_segs = segs if seg_axis and views[seg_axis].get("chartEligible") else []
        chart_geo = geo if geo_axis and views[geo_axis].get("chartEligible") else []
        def partial_facts(rows):
            return [{**row, "pct": None, "chartEligible": False,
                     "factScope": "Individual reported fact; no additive-chart certification"} for row in rows]
        result = {"segments": chart_segs, "geographic_segments": chart_geo,
                  "verifiedFacts": {"segments": partial_facts(product_facts or ([] if _looks_geographic(business_facts) else business_facts)),
                                    "geographic_segments": partial_facts(geographic_facts)},
                  "source": "sec_xbrl_dimensions",
                  "source_meta": {"issuerCik": expected_cik, "formType": getattr(xbrl, "document_type", None) or getattr(filing, "form", None),
                                  "fiscalPeriod": info.get("fiscal_period"), "fiscalYear": info.get("fiscal_year"),
                                  "reportDate": end, "accession": accession or None,
                                  "currency": active[0]["currency"] if active else None,
                                  "periodStart": active[0].get("periodStart") if active else None,
                                  "periodEnd": end, "periodBasis": period,
                                  "segmentsAxis": seg_axis, "geographyAxis": geo_axis,
                                  "extractorVersion": EXTRACTOR_VERSION,
                                  "availability": "available" if chart_segs or chart_geo else "partial_facts" if product_facts or business_facts or geographic_facts else "unavailable",
                                  "viewChecks": {name: {k: v for k, v in view.items() if k not in {"rows", "verifiedFacts"}}
                                                 for name, view in views.items()}}}
        # Keep the current public coverage metadata, but compute it from
        # the exact selected filing context rather than a nearby companyfact.
        meta = result["source_meta"]
        totals = {view.get("totalRevenue") for view in active}
        definitions = {view.get("concept") for view in active}
        meta["totalRevenue"] = next(iter(totals)) if len(totals) == 1 and len(definitions) == 1 else None
        for prefix, axis in (("segments", seg_axis), ("geography", geo_axis)):
            view = views.get(axis, {})
            total = view.get("totalRevenue")
            amount = view.get("breakdownSum")
            verified = view.get("status") == "available" and view.get("reconciles") is True
            meta[prefix + "TotalRevenue"] = total
            meta[prefix + "Coverage"] = round(amount / total, 4) if verified and total and amount is not None else None
            meta[prefix + "SumCheck"] = "ok" if verified and view.get("chartEligible") else "numeric_only" if verified else "unavailable"
            meta[prefix + "ChartEligible"] = bool(view.get("chartEligible"))
        if accession:
            with _lock:
                if len(_cache) >= 64:
                    _cache.clear()
                _cache[key] = copy.deepcopy(result)
        return result
    except Exception as exc:
        log.warning("dimensional segments unavailable for %s: %s", ticker, exc)
        return None
