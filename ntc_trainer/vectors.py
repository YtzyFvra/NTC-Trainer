"""Numeric test vectors: fixed texels of the decompressed NTC payload."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ntc_trainer.images import Image8, read_bmp

VECTOR_KIND = "decompressed_texel"
DEFAULT_ATOL = 2  # 8-bit levels; allows small differences between decompression runs or APIs
DEFAULT_RTOL = 0.0

# Fixed sample positions as fractions of (width - 1, height - 1).
SAMPLE_FRACTIONS: list[tuple[float, float]] = [
    (0.0, 0.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (0.5, 0.5),
    (0.25, 0.75),
]


def sample_positions(width: int, height: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for fx, fy in SAMPLE_FRACTIONS:
        x = int(round(fx * (width - 1)))
        y = int(round(fy * (height - 1)))
        if (x, y) not in out:
            out.append((x, y))
    return out


class ImageMatchError(ValueError):
    """Raised when decompressed images cannot be mapped uniquely to source textures."""


def map_decompressed_images(
    images: list[Path], textures: list[dict[str, Any]]
) -> dict[str, Path]:
    """Map each texture path to exactly one decompressed image.

    The primary key is the recorded ntc_texture_name (the name ntc-cli writes
    the output file after). Without it, the source file stem is used, and the
    role only as a last resort for older packages, and only when that role
    belongs to exactly one texture in the group. Any ambiguity, missing image,
    or image claimed by two textures raises ImageMatchError.
    """
    by_stem: dict[str, list[Path]] = {}
    for img in images:
        by_stem.setdefault(img.stem.lower(), []).append(img)

    role_counts: dict[str, int] = {}
    for t in textures:
        role = str(t.get("role") or t.get("texture_role") or "").lower()
        role_counts[role] = role_counts.get(role, 0) + 1

    mapping: dict[str, Path] = {}
    claimed: dict[Path, str] = {}
    for t in textures:
        path = str(t.get("path") or "")
        recorded = t.get("ntc_texture_name")
        stem = Path(path).stem
        role = str(t.get("role") or t.get("texture_role") or "")
        chosen: Path | None = None
        tried: list[str] = []
        if recorded:
            keys = [str(recorded)]
        else:
            keys = [stem]
            if role and role_counts.get(role.lower(), 0) == 1 and role.lower() != stem.lower():
                keys.append(role)
        for key in keys:
            tried.append(key)
            hits = by_stem.get(key.lower(), [])
            if len(hits) > 1:
                raise ImageMatchError(
                    f"several decompressed images are named {key!r}: {[h.name for h in hits]}"
                )
            if len(hits) == 1:
                chosen = hits[0]
                break
        if chosen is None:
            raise ImageMatchError(
                f"no decompressed image for texture {path!r} (tried names {tried}); "
                f"available: {sorted(p.name for p in images)}"
            )
        if chosen in claimed:
            raise ImageMatchError(
                f"decompressed image {chosen.name!r} would be used for both "
                f"{claimed[chosen]!r} and {path!r}; refusing to pair textures ambiguously"
            )
        claimed[chosen] = path
        mapping[path] = chosen
    return mapping


def _used_channels(img: Image8) -> list[int]:
    idx = [0, 1, 2] if len(img.channels) >= 3 else list(range(len(img.channels)))
    if "A" in img.channels:
        a = img.channels.index("A")
        if any(px[a] != 255 for row in img.pixels for px in row):
            idx.append(a)
    return idx


def make_numeric_vectors(
    *,
    group_name: str,
    package_file: str,
    textures: list[dict[str, Any]],
    images: list[Path],
    graphics_api: str,
) -> list[dict[str, Any]]:
    vectors: list[dict[str, Any]] = []
    image_map = map_decompressed_images(images, textures)
    for tex in textures:
        img = read_bmp(image_map[tex["path"]])
        ch_idx = _used_channels(img)
        ch_names = [img.channels[i] for i in ch_idx]
        for x, y in sample_positions(img.width, img.height):
            px = img.texel(x, y)
            vectors.append(
                {
                    "name": f"decompressed:{group_name}:{tex['path']}:{x},{y}",
                    "kind": VECTOR_KIND,
                    "group": group_name,
                    "package_file": package_file,
                    "texture": tex["path"],
                    "texture_role": tex.get("role"),
                    "decompressed_image": image_map[tex["path"]].name,
                    "mip": 0,
                    "x": x,
                    "y": y,
                    "width": img.width,
                    "height": img.height,
                    "channels": ch_names,
                    "expected": [px[i] for i in ch_idx],
                    "value_encoding": "unorm8",
                    "decompression": {
                        "backend": "ntc-cli",
                        "graphics_api": graphics_api,
                        "bc_format": "none",
                        "image_format": "bmp",
                    },
                    "atol": DEFAULT_ATOL,
                    "rtol": DEFAULT_RTOL,
                }
            )
    return vectors


def compare_texel(expected: list[float], actual: list[float], atol: float, rtol: float) -> tuple[bool, float]:
    if len(expected) != len(actual):
        return False, float("inf")
    worst = 0.0
    ok = True
    for e, a in zip(expected, actual):
        diff = abs(float(a) - float(e))
        worst = max(worst, diff)
        if diff > atol + rtol * abs(float(e)):
            ok = False
    return ok, worst
