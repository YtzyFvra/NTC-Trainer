"""Minimal BMP reader (standard library only) for images written by ntc-cli."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path


class ImageReadError(ValueError):
    """Raised when a decompressed image cannot be parsed."""


@dataclass
class Image8:
    width: int
    height: int
    channels: list[str]
    # pixels[y][x] is a list of 8-bit channel values, top row first.
    pixels: list[list[list[int]]]

    def texel(self, x: int, y: int) -> list[int]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ImageReadError(f"texel ({x}, {y}) outside {self.width}x{self.height}")
        return list(self.pixels[y][x])


def _mask_shift_and_bits(mask: int) -> tuple[int, int]:
    if mask == 0:
        return 0, 0
    shift = (mask & -mask).bit_length() - 1
    bits = (mask >> shift).bit_length()
    return shift, bits


def _scale_to_8(value: int, bits: int) -> int:
    if bits <= 0:
        return 0
    if bits == 8:
        return value
    max_in = (1 << bits) - 1
    return (value * 255 + max_in // 2) // max_in


def read_bmp(path: Path) -> Image8:
    """Read an uncompressed 24-bit or 32-bit BMP into 8-bit channels."""
    data = Path(path).read_bytes()
    if len(data) < 54 or data[:2] != b"BM":
        raise ImageReadError(f"not a BMP file: {path}")
    pixel_offset = struct.unpack_from("<I", data, 10)[0]
    dib_size = struct.unpack_from("<I", data, 14)[0]
    if dib_size < 40:
        raise ImageReadError(f"unsupported BMP header size {dib_size}: {path}")
    width, height, planes, bpp, compression = struct.unpack_from("<iiHHI", data, 18)
    if planes != 1 or bpp not in (24, 32):
        raise ImageReadError(f"unsupported BMP layout planes={planes} bpp={bpp}: {path}")
    if compression not in (0, 3):
        raise ImageReadError(f"unsupported BMP compression {compression}: {path}")
    top_down = height < 0
    height = abs(height)
    if width <= 0 or height <= 0:
        raise ImageReadError(f"invalid BMP size {width}x{height}: {path}")

    if bpp == 32:
        if compression == 3:
            if dib_size >= 56 or (dib_size == 40 and len(data) >= 66):
                masks = struct.unpack_from("<IIII", data, 54)
            else:
                raise ImageReadError(f"BI_BITFIELDS BMP without masks: {path}")
            r_mask, g_mask, b_mask, a_mask = masks
        else:
            r_mask, g_mask, b_mask, a_mask = 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000
    else:
        if compression != 0:
            raise ImageReadError(f"unsupported 24-bit BMP compression {compression}: {path}")
        r_mask, g_mask, b_mask, a_mask = 0x00FF0000, 0x0000FF00, 0x000000FF, 0

    bytes_pp = bpp // 8
    stride = ((width * bytes_pp + 3) // 4) * 4
    if pixel_offset + stride * height > len(data):
        raise ImageReadError(f"truncated BMP pixel data: {path}")

    r_shift, r_bits = _mask_shift_and_bits(r_mask)
    g_shift, g_bits = _mask_shift_and_bits(g_mask)
    b_shift, b_bits = _mask_shift_and_bits(b_mask)
    a_shift, a_bits = _mask_shift_and_bits(a_mask)
    channels = ["R", "G", "B"] + (["A"] if a_mask else [])

    rows: list[list[list[int]]] = []
    for stored_row in range(height):
        base = pixel_offset + stored_row * stride
        row: list[list[int]] = []
        for x in range(width):
            off = base + x * bytes_pp
            raw = int.from_bytes(data[off : off + bytes_pp], "little")
            px = [
                _scale_to_8((raw & r_mask) >> r_shift, r_bits),
                _scale_to_8((raw & g_mask) >> g_shift, g_bits),
                _scale_to_8((raw & b_mask) >> b_shift, b_bits),
            ]
            if a_mask:
                px.append(_scale_to_8((raw & a_mask) >> a_shift, a_bits))
            row.append(px)
        rows.append(row)
    if not top_down:
        rows.reverse()
    return Image8(width=width, height=height, channels=channels, pixels=rows)
