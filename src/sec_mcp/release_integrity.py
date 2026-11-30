"""Public, deterministic fingerprint of the numerical serving code; no secrets."""

import hashlib
from functools import lru_cache
from pathlib import Path

from sec_mcp.extraction_version import EXTRACTION_VERSION
from sec_mcp.graph.segment_contract import SEGMENT_CONTRACT_VERSION

_COMPONENTS = (
    "chat_app.py", "financials.py", "xbrl_mappings.py", "sec_client.py",
    "extraction_version.py", "supabase_cache.py", "disk_cache.py",
    "facts/selection.py", "core/filing_policy.py", "core/fx.py",
    "graph/segments.py", "graph/segment_contract.py", "commerce/bulk.py",
    "screener.py", "surface/fundamentals.py", "release_integrity.py",
)


@lru_cache(maxsize=1)
def integrity_release() -> dict[str, str]:
    """Hash the deployed files once, without network/config/credential access."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for relative in _COMPONENTS:
        digest.update(relative.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256((root / relative).read_bytes()).digest())
    return {
        "cacheNamespace": EXTRACTION_VERSION,
        "segmentContract": SEGMENT_CONTRACT_VERSION,
        "sourceFingerprint": digest.hexdigest(),
    }
