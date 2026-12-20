"""Discover and group material textures under a mod directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Source formats discovered on disk. DDS is converted before ntc-cli sees it.
IMAGE_EXTS = {".png", ".tga", ".jpg", ".jpeg", ".exr", ".bmp", ".dds"}

# Role detection. Longer / explicit names first. Skyrim short suffixes
# (_B, _N, _G, _D, _E) and _EM require a separator before the token so a
# trailing letter alone does not misclassify ordinary stems.
# Unsuffixed names default to BaseColor (classic Skyrim diffuse).
ROLE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "BaseColor",
        re.compile(
            r"(?:^|[_\-\s])(basecolordiffuse|basecolor|albedo|diffuse|color|bc)(\d*)$",
            re.I,
        ),
    ),
    (
        "Normal",
        re.compile(
            r"(?:^|[_\-\s])(normalcombined|normalmap|normal|nrm|nor)(\d*)$",
            re.I,
        ),
    ),
    ("ORM", re.compile(r"(?:^|[_\-\s])(orm|arm|rma)(\d*)$", re.I)),
    ("Roughness", re.compile(r"(?:^|[_\-\s])(roughness|rough)(\d*)$", re.I)),
    # Optional trailing _e appears on some Skyrim PBR metallic maps.
    (
        "Metallic",
        re.compile(
            r"(?:^|[_\-\s])(metallic|metalness|metal)(?:_e)?(\d*)$",
            re.I,
        ),
    ),
    ("AO", re.compile(r"(?:^|[_\-\s])(ao|ambientocclusion|occlusion)(\d*)$", re.I)),
    (
        "Emissive",
        re.compile(
            r"(?:^|[_\-\s])(emissive|emission|emit|em)(\d*)$",
            re.I,
        ),
    ),
    (
        "Gloss",
        re.compile(
            r"(?:^|[_\-\s])(glossiness|gloss|smoothness)(\d*)$",
            re.I,
        ),
    ),
    ("Opacity", re.compile(r"(?:^|[_\-\s])(opacity|alpha|mask)(\d*)$", re.I)),
    # Skyrim short suffixes (separator required).
    ("BaseColor", re.compile(r"[_\-](b)(\d*)$", re.I)),
    ("BaseColor", re.compile(r"[_\-](d)(\d*)$", re.I)),  # classic diffuse
    ("Normal", re.compile(r"[_\-](n)(\d*)$", re.I)),
    ("Gloss", re.compile(r"[_\-](g)(\d*)$", re.I)),
    ("Emissive", re.compile(r"[_\-](e)(\d*)$", re.I)),  # classic emissive/glow
]

ROLE_COLOR_SPACE = {
    "BaseColor": "srgb",
    "Normal": "linear",
    "ORM": "linear",
    "Roughness": "linear",
    "Metallic": "linear",
    "AO": "linear",
    "Emissive": "srgb",
    "Gloss": "linear",
    "Opacity": "linear",
}

ROLE_SEMANTICS = {
    "BaseColor": {"Albedo": "RGB"},
    "Normal": {"Normal": "RGB"},
    "Roughness": {"Roughness": "R"},
    "Metallic": {"Metalness": "R"},
    "AO": {"Occlusion": "R"},
    "Emissive": {"Emissive": "RGB"},
    "Gloss": {"Glossiness": "R"},
    "Opacity": {"AlphaMask": "R"},
}

ROLE_PREFERRED_ORDER = [
    "BaseColor", "Normal", "ORM", "Roughness", "Metallic", "AO", "Emissive", "Gloss", "Opacity", "Unknown",
]


@dataclass
class TextureRef:
    path: Path
    relative: str
    role: str
    color_space: str
    sha256: str
    group_key: str


@dataclass
class TextureGroup:
    name: str
    textures: list[TextureRef] = field(default_factory=list)

    def by_role(self, role: str) -> TextureRef | None:
        for t in self.textures:
            if t.role == role:
                return t
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def role_and_prefix(stem: str) -> tuple[str, str]:
    """Return (role, group_prefix) for a filename stem."""
    for role, pat in ROLE_PATTERNS:
        m = pat.search(stem)
        if m:
            prefix = stem[: m.start(1)].rstrip("_- ")
            if not prefix:
                prefix = stem
            return role, prefix
    # Classic Skyrim diffuse maps are often unsuffixed.
    return "BaseColor", stem


# Backwards-compatible private alias used by older tests/callers.
_role_and_prefix = role_and_prefix


def iter_images(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def discover_groups(mod_dir: Path) -> list[TextureGroup]:
    """Walk mod_dir, classify textures by suffix, group by relative parent + name prefix."""
    mod_dir = mod_dir.resolve()
    buckets: dict[str, TextureGroup] = {}
    for path in iter_images(mod_dir):
        rel = path.relative_to(mod_dir).as_posix()
        role, prefix = role_and_prefix(path.stem)
        parent = path.parent.relative_to(mod_dir).as_posix()
        if parent == ".":
            group_key = prefix
        else:
            parent_name = Path(parent).name
            group_key = prefix if parent_name.lower() == prefix.lower() else f"{parent}/{prefix}"
        group_name = group_key.replace("/", "_")
        ref = TextureRef(
            path=path,
            relative=rel,
            role=role,
            color_space=ROLE_COLOR_SPACE.get(role, "linear"),
            sha256=sha256_file(path),
            group_key=group_key,
        )
        if group_name not in buckets:
            buckets[group_name] = TextureGroup(name=group_name)
        buckets[group_name].textures.append(ref)
    groups = [buckets[k] for k in sorted(buckets)]
    return _regroup_supported_pairs(groups)


def _image_size(path: Path) -> tuple[int, int] | None:
    """Return (width, height) from a DDS or PNG header, or None."""
    try:
        data = path.read_bytes()[:32]
    except OSError:
        return None
    if len(data) >= 20 and data[:4] == b"DDS ":
        height, width = struct.unpack_from("<II", data, 12)
        if width > 0 and height > 0:
            return int(width), int(height)
        return None
    if len(data) >= 24 and data[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack_from(">II", data, 16)
        if width > 0 and height > 0:
            return int(width), int(height)
    return None


def _parent_of(rel: str) -> str:
    parent = Path(rel).parent.as_posix()
    return "" if parent == "." else parent


def _strip_trailing_base_token(prefix: str) -> str | None:
    """If prefix ends with a base-color token (_b/_d), return the shorter prefix."""
    m = re.search(r"[_-](b|d)$", prefix, re.I)
    if not m:
        return None
    shorter = prefix[: m.start()].rstrip("_- ")
    return shorter or None


def _regroup_supported_pairs(groups: list[TextureGroup]) -> list[TextureGroup]:
    """Join maps that filename prefixes split, only when the pairing is supported.

    1. A non-diffuse map whose prefix still ends in _b/_d (for example
       cuirass2_b_n) joins the shorter prefix when that shorter prefix has a
       BaseColor in the same directory and the longer prefix does not.
    2. A directory that contains exactly two textures, one BaseColor and one
       Normal, currently in different groups, joins them when the dimensions
       match and the normal prefix is a leading part of the diffuse stem
       followed by a digit or separator (guar_n with guar4-bandedguarcharger).
       Different sizes stay separate.
    """
    refs = [t for g in groups for t in g.textures]

    def basecolors_in(parent: str) -> list[TextureRef]:
        return [t for t in refs if t.role == "BaseColor" and _parent_of(t.relative) == parent]

    # Rule 1: redundant base-color token left in front of another role suffix.
    for t in list(refs):
        if t.role == "BaseColor":
            continue
        prefix = Path(t.group_key).name
        shorter = _strip_trailing_base_token(prefix)
        if not shorter:
            continue
        parent = _parent_of(t.relative)
        longer_has_base = any(
            role_and_prefix(Path(b.relative).stem)[1].lower() == prefix.lower()
            for b in basecolors_in(parent)
        )
        if longer_has_base:
            continue
        matches = [
            b
            for b in basecolors_in(parent)
            if role_and_prefix(Path(b.relative).stem)[1].lower() == shorter.lower()
            or Path(b.relative).stem.lower() == shorter.lower()
        ]
        if not matches:
            continue
        target_keys = {b.group_key for b in matches}
        if len(target_keys) != 1:
            continue
        size_t = _image_size(t.path)
        if size_t is None:
            continue
        if any(_image_size(b.path) != size_t for b in matches):
            continue
        t.group_key = next(iter(target_keys))

    # Rule 2: exactly two textures in one directory, diffuse + normal.
    by_dir: dict[str, list[TextureRef]] = {}
    for t in refs:
        by_dir.setdefault(_parent_of(t.relative), []).append(t)
    for _parent, items in by_dir.items():
        if len(items) != 2:
            continue
        bases = [t for t in items if t.role == "BaseColor"]
        normals = [t for t in items if t.role == "Normal"]
        if len(bases) != 1 or len(normals) != 1:
            continue
        base, normal = bases[0], normals[0]
        if base.group_key == normal.group_key:
            continue
        size_b = _image_size(base.path)
        size_n = _image_size(normal.path)
        if size_b is None or size_n is None or size_b != size_n:
            continue
        n_prefix = role_and_prefix(Path(normal.relative).stem)[1]
        d_stem = Path(base.relative).stem
        if len(n_prefix) < 3:
            continue
        if not d_stem.lower().startswith(n_prefix.lower()):
            continue
        rest = d_stem[len(n_prefix) :]
        if not rest or not (rest[0].isdigit() or rest[0] in "_-"):
            continue
        normal.group_key = base.group_key

    rebuilt: dict[str, TextureGroup] = {}
    for t in refs:
        name = t.group_key.replace("/", "_")
        if name not in rebuilt:
            rebuilt[name] = TextureGroup(name=name)
        rebuilt[name].textures.append(t)
    return [rebuilt[k] for k in sorted(rebuilt)]


class TextureNameError(ValueError):
    """Raised when textures in one group cannot be given distinct ntc-cli names."""


_UNSAFE_NAME_CHARS = set("/" + chr(92) + "|:*?" + chr(34) + "<>")


def _name_is_safe(name: str) -> bool:
    return bool(name) and not any(c in _UNSAFE_NAME_CHARS or ord(c) < 32 for c in name)


def assign_ntc_texture_names(textures: list[TextureRef]) -> dict[str, str]:
    """Choose the ntc-cli texture name for each texture in one group.

    ntc-cli names each decompressed output file after the texture name, and
    rejects duplicate names. The role is not unique (two textures can share a
    role), so the source file stem is used instead. If two stems in the group
    are equal (ignoring case), the relative path without extension is encoded
    with "__" in place of "/". If the names still cannot be made distinct and
    safe, raise TextureNameError instead of letting outputs collide.
    """
    stems = [Path(t.relative).stem for t in textures]
    lower = [s.lower() for s in stems]
    if len(set(lower)) == len(lower) and all(_name_is_safe(s) for s in stems):
        return {t.relative: s for t, s in zip(textures, stems)}
    encoded = ["__".join(Path(t.relative).with_suffix("").parts) for t in textures]
    lower = [e.lower() for e in encoded]
    if len(set(lower)) == len(lower) and all(_name_is_safe(e) for e in encoded):
        return {t.relative: e for t, e in zip(textures, encoded)}
    raise TextureNameError(
        "cannot assign distinct decompressed image names for textures "
        + ", ".join(t.relative for t in textures)
    )


def write_ntc_cli_manifest(group: TextureGroup, out_path: Path) -> Path:
    """Write an ntc-cli JSON image manifest for one material group.

    fileName paths are relative to the manifest file location (NTC Manifest.md).
    """
    ordered = sorted(
        group.textures,
        key=lambda t: (
            ROLE_PREFERRED_ORDER.index(t.role) if t.role in ROLE_PREFERRED_ORDER else 99,
            t.relative,
        ),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    man_dir = out_path.parent.resolve()
    textures_json = []
    names = assign_ntc_texture_names(group.textures)
    for t in ordered:
        try:
            rel_name = Path(os.path.relpath(t.path.resolve(), man_dir)).as_posix()
        except ValueError:
            rel_name = str(t.path.resolve())
        entry: dict = {
            "fileName": rel_name,
            "name": names[t.relative],
            "isSRGB": t.color_space == "srgb",
            "bcFormat": "BC7",
        }
        if t.role == "BaseColor":
            entry["channelSwizzle"] = "RGBA"
            entry["semantics"] = {"Albedo": "RGB"}
        elif t.role == "Normal":
            entry["channelSwizzle"] = "RGB"
            entry["semantics"] = {"Normal": "RGB"}
        elif t.role == "ORM":
            entry["channelSwizzle"] = "RGB"
            entry["semantics"] = {"Occlusion": "R", "Roughness": "G", "Metalness": "B"}
        elif t.role in ROLE_SEMANTICS:
            entry["semantics"] = ROLE_SEMANTICS[t.role]
        textures_json.append(entry)
    doc = {"textures": textures_json}
    out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return out_path

