"""Portable path handling for package manifests.

A package handed to someone else must not contain machine-specific locations
such as drive-letter paths, UNC paths, or POSIX absolute paths.
"""

from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath
from typing import Any, Iterator

# Drive-letter path (C:\ or C:/), UNC path (\\server\share or //server/share).
_DRIVE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")
_UNC = re.compile(r"(?:^|[\s=])(?:\\\\|//)[^\\/\s]")
# POSIX absolute path at the start of the string or after '=' or whitespace.
_POSIX = re.compile(r"(?:^|[\s=])/(?!/)[^\s/]")


def looks_absolute(text: str) -> bool:
    """Return True if the string contains a machine-specific absolute path."""
    if not text:
        return False
    return bool(_DRIVE.search(text) or _UNC.search(text) or _POSIX.search(text))


def iter_strings(node: Any, where: str = "$") -> Iterator[tuple[str, str]]:
    """Yield (location, string) for every key and value string in a JSON tree."""
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(k, str):
                yield (f"{where}.<key>", k)
            yield from iter_strings(v, f"{where}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from iter_strings(v, f"{where}[{i}]")
    elif isinstance(node, str):
        yield (where, node)


def find_absolute_paths(doc: Any) -> list[tuple[str, str]]:
    return [(where, s) for where, s in iter_strings(doc) if looks_absolute(s)]


def relative_to_root(path: str | Path, root: Path) -> str | None:
    """Return path relative to root with forward slashes, or None if outside root."""
    try:
        rel = os.path.relpath(Path(path).resolve(), Path(root).resolve())
    except ValueError:
        return None
    rel_posix = Path(rel).as_posix()
    if rel_posix == ".." or rel_posix.startswith("../") or PureWindowsPath(rel_posix).is_absolute():
        return None
    return rel_posix


def portable_command(cmd: list[str], package_root: Path, tool_name: str = "ntc-cli") -> list[str]:
    """Rewrite a backend command for the manifest.

    The executable becomes the bare tool name. Path arguments inside the package
    become relative to the package root. Any other absolute path is reduced to
    its file name, so no machine directory is recorded.
    """
    out: list[str] = []
    for i, tok in enumerate(cmd):
        if i == 0:
            out.append(tool_name)
            continue
        prefix = ""
        value = tok
        if tok.startswith("-") and "=" in tok:
            prefix, value = tok.split("=", 1)
            prefix += "="
        if looks_absolute(value):
            rel = relative_to_root(value, package_root)
            if rel is None:
                rel = PureWindowsPath(value.replace("/", "\\")).name or Path(value).name
            value = rel
        out.append(prefix + value)
    return out
