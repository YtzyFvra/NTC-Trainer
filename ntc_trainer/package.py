"""NTC neural package: directory with manifest.json + payload files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
KIND = "ntc"


@dataclass
class PackagePaths:
    root: Path
    manifest: Path
    data_dir: Path


def package_layout(out_dir: Path) -> PackagePaths:
    root = out_dir
    return PackagePaths(root=root, manifest=root / "manifest.json", data_dir=root / "data")


def new_manifest_skeleton(tool_name: str, tool_version: str) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": {"name": tool_name, "version": tool_version},
        "packaging_test_only": False,
        "source_textures": [],
        "groups": [],
        "io": {
            "input": "UV coordinates sample latent feature grids; decoder MLP reconstructs texel channels.",
            "output": "Per-group reconstructed channels in the order listed under each group's textures.",
        },
        "test_vectors": [],
        "notes": (
            "Runtime loads kind=ntc packages. Real compression payloads are .ntc binaries produced by "
            "an external NTC backend (e.g. ntc-cli). Packaging-test packages must set packaging_test_only=true "
            "and must not claim neural compression quality."
        ),
    }


def write_manifest(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_manifest(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("kind") != KIND:
        raise ValueError(f"expected kind={KIND}, got {doc.get('kind')!r}")
    if int(doc.get("format_version", -1)) != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version: {doc.get('format_version')!r}")
    return doc


def load_package(root: Path) -> tuple[dict[str, Any], PackagePaths]:
    layout = package_layout(root)
    if not layout.manifest.is_file():
        raise FileNotFoundError(f"missing manifest: {layout.manifest}")
    return read_manifest(layout.manifest), layout
