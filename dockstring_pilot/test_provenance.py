"""Manifest-free execution is restricted to explicit synthetic fixtures."""
import hashlib
import json

import pytest

from . import provenance as P
from . import evaluator_spec as spec
from .prepare import prepare


def test_missing_manifest_rejects_unmarked_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SOURCE_MANIFEST", tmp_path / "SOURCE-MANIFEST.json")
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    with pytest.raises(FileNotFoundError, match="Real runs require"):
        P.source_manifest_sha256(prepared)
    (prepared / "READY.json").write_text('{}')
    with pytest.raises(FileNotFoundError, match="Real runs require"):
        P.source_manifest_sha256(prepared)


def test_only_explicit_boolean_marker_allows_synthetic_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "SOURCE_MANIFEST", tmp_path / "SOURCE-MANIFEST.json")
    (tmp_path / "READY.json").write_text('{"synthetic": "true"}')
    with pytest.raises(FileNotFoundError):
        P.source_manifest_sha256(tmp_path)
    (tmp_path / "READY.json").write_text('{"synthetic": true}')
    assert P.source_manifest_sha256(tmp_path) == "synthetic-test"


def test_manifest_digest_takes_precedence(tmp_path, monkeypatch):
    manifest = tmp_path / "SOURCE-MANIFEST.json"
    monkeypatch.setattr(P, "SOURCE_MANIFEST", manifest)
    source = tmp_path / "example.py"
    source.write_text("# synthetic manifest fixture\n")
    manifest.write_text(json.dumps({"example.py": hashlib.sha256(source.read_bytes()).hexdigest()}))
    (tmp_path / "READY.json").write_text('{"synthetic": true}')
    assert P.source_manifest_sha256(tmp_path) == hashlib.sha256(manifest.read_bytes()).hexdigest()


@pytest.mark.parametrize("relative", ["../outside.py", "/outside.py", "docs/info.md", ".venv/code.py"])
def test_manifest_rejects_disallowed_paths(tmp_path, monkeypatch, relative):
    manifest = tmp_path / "SOURCE-MANIFEST.json"
    monkeypatch.setattr(P, "SOURCE_MANIFEST", manifest)
    manifest.write_text(json.dumps({relative: "0" * 64}))
    with pytest.raises(ValueError, match="disallowed"):
        P.source_manifest_sha256(tmp_path)


def test_manifest_rejects_symlink_escape(tmp_path, monkeypatch):
    root = tmp_path / "package"
    root.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("# outside fixture\n")
    (root / "link.py").symlink_to(outside)
    manifest = root / "SOURCE-MANIFEST.json"
    monkeypatch.setattr(P, "SOURCE_MANIFEST", manifest)
    manifest.write_text(json.dumps({"link.py": hashlib.sha256(outside.read_bytes()).hexdigest()}))
    with pytest.raises(ValueError, match="outside"):
        P.source_manifest_sha256(root)


def test_manifest_rejects_changed_or_unlisted_sources(tmp_path, monkeypatch):
    manifest = tmp_path / "SOURCE-MANIFEST.json"
    monkeypatch.setattr(P, "SOURCE_MANIFEST", manifest)
    source = tmp_path / "example.py"
    source.write_text("# fixture\n")
    manifest.write_text(json.dumps({"example.py": hashlib.sha256(source.read_bytes()).hexdigest()}))
    source.write_text("# altered fixture\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        P.source_manifest_sha256(tmp_path)
    source.write_text("# fixture\n")
    (tmp_path / "unlisted.py").write_text("# new fixture\n")
    with pytest.raises(ValueError, match="does not cover"):
        P.source_manifest_sha256(tmp_path)


def test_prepare_uses_package_local_specification():
    assert prepare.__globals__["spec"] is spec
    assert spec.ATTRS == ['JAK2','IGF1R','KIT','LCK','MAPK14','MAPKAPK2','MET','PTK2','SRC']
