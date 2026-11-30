"""Deployment proof must bind actual code bytes, not just a marketing version."""

import hashlib
import socket
from pathlib import Path

from sec_mcp import release_integrity


def test_release_fingerprint_matches_deployed_component_bytes_without_network(monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("Release health must not access network")

    monkeypatch.setattr(socket.socket, "connect", reject_network)
    release_integrity.integrity_release.cache_clear()
    result = release_integrity.integrity_release()
    root = Path(release_integrity.__file__).resolve().parent
    digest = hashlib.sha256()
    for relative in release_integrity._COMPONENTS:
        digest.update(relative.encode() + b"\0")
        digest.update(hashlib.sha256((root / relative).read_bytes()).digest())
    assert result["sourceFingerprint"] == digest.hexdigest()
    assert result["cacheNamespace"] == "context-v2"
    assert result["segmentContract"] == "segments-context-v5"


def test_health_preserves_status_and_exposes_release_proof(monkeypatch):
    from sec_mcp import chat_app

    expected = {"cacheNamespace": "context-v2", "sourceFingerprint": "captured"}
    monkeypatch.setattr(release_integrity, "integrity_release", lambda: expected)
    assert chat_app.health() == {"status": "ok", "integrity": expected}
