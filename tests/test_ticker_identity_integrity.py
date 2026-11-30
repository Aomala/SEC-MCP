"""Regression cases for cross-issuer ticker resolution; no network access."""
import importlib.util
from pathlib import Path

import pytest

FILE = Path(__file__).resolve().parents[1] / "src/sec_mcp/sec_client.py"
spec = importlib.util.spec_from_file_location("identity_staged_sec_client", FILE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def client(mapping):
    result = object.__new__(module.SECClient)
    result._get_tickers_map = lambda: {
        key: {"cik_str": str(cik), "ticker": key} for key, cik in mapping.items()
    }
    return result

def test_retired_bk_does_not_resolve_to_booking():
    c = client({"BKNG": 1075531, "BNY": 1390777})
    with pytest.raises(ValueError):
        c.resolve_cik("BK")
    assert c.resolve_cik("BNY") == "0001390777"

@pytest.mark.parametrize("symbol", ["BRK-A", "BRK.A", "BRK/A", "BRK"])
def test_equivalent_share_classes_share_one_identity(symbol):
    assert client({"BRK-A": 1067983, "BRK-B": 1067983}).resolve_cik(symbol) == "0001067983"

def test_ambiguous_class_family_is_not_guessed():
    with pytest.raises(ValueError):
        client({"TEST-A": 1, "TEST-B": 2}).resolve_cik("TEST")

@pytest.mark.parametrize("symbol,mapping", [("BA", {"B": 1}), ("ABBB", {"A": 1}), ("AB", {"ABC": 1}), ("MMC", {"MMCX": 1})])
def test_no_character_stripping_or_issuer_prefix_fallback(symbol, mapping):
    with pytest.raises(ValueError):
        client(mapping).resolve_cik(symbol)

def test_exact_symbols_and_numeric_ciks_still_resolve():
    c = client({"BA": 12927, "BRK-B": 1067983})
    assert c.resolve_cik("ba") == "0000012927"
    assert c.resolve_cik("320193") == "0000320193"
    assert c.resolve_cik("CIK0000320193") == "0000320193"

def test_current_filing_identity_is_separate_from_historical_override(monkeypatch):
    monkeypatch.setattr(module, "_CIK_OVERRIDES", {"HIST": "123"})
    c = client({"HIST": 456})
    assert c.resolve_cik("HIST") == "0000000123"
    assert c.resolve_cik("HIST", prefer_current=True) == "0000000456"


def test_xom_resolves_current_registrant_without_freezing_latest_filings():
    c = client({"XOM": 2115436})
    assert c.resolve_cik("XOM") == "0002115436"
    assert c.resolve_cik("XOM", prefer_current=True) == "0002115436"
