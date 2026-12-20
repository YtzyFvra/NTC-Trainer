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


def find_decompressed_image(images: list[Path], texture: dict[str, Any]) -> Path:
    """Match a manifest texture to the BMP written by ntc-cli.

    ntc-cli names each output after the texture name in its manifest, which this
    tool sets to the texture role. Fall back to the source file stem.
    """
    by_stem = {p.stem.lower(): p for p in images}
    role = str(texture.get("role") or "")
    if role.lower() in by_stem:
        return by_stem[role.lower()]
    stem = Path(str(texture.get("path") or "")).stem
    if stem.lower() in by_stem:
        return by_stem[stem.lower()]
    raise FileNotFoundError(
        f"no decompressed image for texture {texture.get('path')!r} (role {role!r}); "
        f"got {[p.name for p in images]}"
    )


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
    for tex in textures:
        img = read_bmp(find_decompressed_image(images, tex))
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
