"""Fail closed on segment payloads without a proved filing-duration contract."""

import datetime as dt
import math
import re

SEGMENT_CONTRACT_VERSION = "segments-context-v5"


def normalized_cik(value):
    return str(int(str(value))).zfill(10) if str(value).isdigit() else None


def verified_segment_payload(dims, ticker, period, key, *, expected_cik=None):
    if period not in {"annual", "quarter", "quarterly"} or key not in {
        "segments",
        "geographic_segments",
    }:
        return None
    if not isinstance(dims, dict):
        return None
    meta = dims.get("source_meta") or dims.get("meta") or {}
    if not isinstance(meta, dict):
        return None
    expected_cik = normalized_cik(expected_cik)
    if not expected_cik or normalized_cik(meta.get("issuerCik")) != expected_cik:
        return None
    rows = dims.get(key) or []
    basis = "annual" if period == "annual" else "quarterly"
    if meta.get("extractorVersion") != SEGMENT_CONTRACT_VERSION or meta.get("periodBasis") != basis:
        return None
    currency = meta.get("currency")
    start, end = meta.get("periodStart"), meta.get("periodEnd")
    try:
        days = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days + 1
    except (ValueError, TypeError):
        return None
    low, high = (300, 400) if basis == "annual" else (75, 105)
    if not low <= days <= high or end != meta.get("reportDate") or not meta.get("accession"):
        return None
    if not re.fullmatch(r"[A-Z]{3}", str(currency)) or not isinstance(rows, list) or not rows:
        return None
    axis = meta.get("segmentsAxis" if key == "segments" else "geographyAxis")
    checks = meta.get("viewChecks") or {}
    if not isinstance(checks, dict) or not isinstance(axis, str):
        return None
    view = checks.get(axis) or {}
    if not isinstance(view, dict):
        return None
    if (
        view.get("status") != "available"
        or view.get("reconciles") is not True
        or view.get("chartEligible") is not True
    ):
        return None
    structure = view.get("structuralProof") or {}
    if not isinstance(structure, dict) or structure.get("status") != "proved":
        return None
    roles = structure.get("roleURIs")
    if (
        not isinstance(roles, list)
        or not roles
        or any(not isinstance(role, str) or not role for role in roles)
    ):
        return None
    if structure.get("axis") != view.get("axis") or structure.get("concept") != view.get("concept"):
        return None
    if any(
        view.get(k) != v
        for k, v in {
            "currency": currency,
            "periodStart": start,
            "periodEnd": end,
            "periodBasis": basis,
        }.items()
    ):
        return None
    members = set()
    for row in rows:
        if not isinstance(row, dict):
            return None
        value = row.get("value")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return None
        if any(
            row.get(k) != v
            for k, v in {
                "currency": currency,
                "periodStart": start,
                "periodEnd": end,
                "periodBasis": basis,
                "remainingDimensions": {},
            }.items()
        ):
            return None
        if row.get("sourceAxis") != view.get("axis") or row.get("sourceConcept") != view.get(
            "concept"
        ):
            return None
        if normalized_cik(row.get("sourceEntityCik")) != expected_cik:
            return None
        contexts = row.get("sourceContexts")
        if (
            not isinstance(contexts, list)
            or not contexts
            or any(not isinstance(context, str) or not context.strip() for context in contexts)
        ):
            return None
        if (
            not isinstance(row.get("sourceMember"), str)
            or not row["sourceMember"]
            or row["sourceMember"] in members
        ):
            return None
        members.add(row["sourceMember"])
    selected_members = structure.get("selectedMembers")
    if (
        not isinstance(selected_members, list)
        or any(not isinstance(member, str) or not member for member in selected_members)
        or set(selected_members) != members
        or len(selected_members) != len(members)
    ):
        return None
    total = view.get("totalRevenue")
    tolerance = view.get("roundingTolerance")
    if (
        not isinstance(total, (int, float))
        or isinstance(total, bool)
        or not math.isfinite(total)
        or total <= 0
    ):
        return None
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(tolerance)
        or tolerance < 0
    ):
        return None
    if abs(sum(row["value"] for row in rows) - total) > tolerance:
        return None
    for row in rows:
        pct = row.get("pct")
        if isinstance(pct, bool) or not isinstance(pct, (int, float)) or not math.isfinite(pct):
            return None
        if abs(pct - round(row["value"] / total * 100, 1)) > 0.000001:
            return None
    return {"ticker": ticker, key: rows, "source": "sec_xbrl_dimensions", "meta": meta}
