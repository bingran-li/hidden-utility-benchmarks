"""Validated source identity for prepared-data runs.

Real runs require SOURCE-MANIFEST.json at the package source root. Every listed
Python/C++ source is checked, including coverage of all source files. The only
manifest-free mode is for synthetic test fixtures whose READY.json explicitly
contains {"synthetic": true}; such logs are marked "synthetic-test". This marker
is not emitted by real-data preparation and must not be used for real inputs.
"""
import hashlib
import json
from pathlib import Path

SOURCE_MANIFEST = Path(__file__).resolve().parents[1] / "SOURCE-MANIFEST.json"
EXCLUDED_PARTS = {".venv", ".git", "__pycache__", "build"}
SOURCE_SUFFIXES = {".py", ".cpp"}


def _validated_manifest_digest(manifest):
    root = manifest.parent.resolve()
    raw = manifest.read_bytes()
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Source manifest must be a nonempty relative-path to SHA256 mapping")
    checked = set()
    for relative, expected in entries.items():
        if not isinstance(relative, str):
            raise ValueError("Source manifest paths must be strings")
        path = Path(relative)
        if (path.is_absolute() or ".." in path.parts or path.as_posix() != relative
                or path.suffix not in SOURCE_SUFFIXES or EXCLUDED_PARTS.intersection(path.parts)):
            raise ValueError("Source manifest contains a disallowed source path")
        source = root / path
        if not source.resolve().is_relative_to(root):
            raise ValueError("Source manifest path resolves outside the package root")
        if not isinstance(expected, str) or len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
            raise ValueError("Source manifest contains an invalid SHA256")
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch: {relative}; generate a new manifest and use a new output directory")
        checked.add(relative)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*")
              if p.is_file() and p.suffix in SOURCE_SUFFIXES
              and not EXCLUDED_PARTS.intersection(p.relative_to(root).parts)}
    if checked != actual:
        raise ValueError("Source manifest does not cover the current Python/C++ source tree")
    return hashlib.sha256(raw).hexdigest()


def source_manifest_sha256(prepared):
    if SOURCE_MANIFEST.is_file():
        return _validated_manifest_digest(SOURCE_MANIFEST)
    ready = Path(prepared) / "READY.json"
    if ready.is_file() and json.loads(ready.read_text()).get("synthetic") is True:
        return "synthetic-test"
    raise FileNotFoundError(
        "Real runs require SOURCE-MANIFEST.json at the package source root; "
        "only explicitly marked synthetic test fixtures may omit it"
    )
