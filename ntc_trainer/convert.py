"""Convert source textures into formats that external ntc-cli can read.

ntc-cli accepts PNG/TGA/JPG/JPEG/EXR as image inputs. Mod directories often ship
DDS (BC1/BC3/BC5/BC7 and similar). Conversion uses Pillow when it is installed.
If conversion is required and Pillow is missing or cannot decode a file, the
caller receives a clear error — never silent fake pixels.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ntc_trainer.discover import TextureGroup, TextureRef

# Formats ntc-cli documents as loadable image inputs (see ntc-cli --help).
NTC_CLI_IMAGE_EXTS = {".png", ".tga", ".jpg", ".jpeg", ".exr"}

# Formats this converter knows how to turn into PNG for ntc-cli.
CONVERTIBLE_EXTS = {".dds", ".bmp"}


class ConversionError(RuntimeError):
    """Raised when a source texture cannot be made readable for ntc-cli."""


def needs_conversion(path: Path) -> bool:
    return path.suffix.lower() not in NTC_CLI_IMAGE_EXTS


def _require_pillow():
    try:
        from PIL import Image  # type: ignore
    except ImportError as e:
        raise ConversionError(
            "Pillow (PIL) is required to convert DDS/BMP textures for ntc-cli. "
            "Install it with: pip install pillow. "
            "Refusing to invent pixel data."
        ) from e
    return Image


def convert_texture_to_png(src: Path, dst: Path) -> Path:
    """Decode src and write an 8-bit PNG to dst. dst parent is created as needed."""
    Image = _require_pillow()
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        raise ConversionError(f"source texture not found: {src}")
    try:
        with Image.open(src) as im:
            im.load()
            # ntc-cli expects ordinary color images; normalize mode.
            if im.mode in ("RGBA", "RGB"):
                out = im
            elif im.mode == "LA":
                out = im.convert("RGBA")
            elif im.mode == "L":
                out = im.convert("RGB")
            elif im.mode == "P":
                out = im.convert("RGBA" if "transparency" in im.info else "RGB")
            else:
                out = im.convert("RGBA")
            dst.parent.mkdir(parents=True, exist_ok=True)
            out.save(dst, format="PNG")
    except ConversionError:
        raise
    except Exception as e:
        raise ConversionError(
            f"failed to convert {src.name} ({src.suffix}) for ntc-cli: {type(e).__name__}: {e}. "
            "Install/upgrade Pillow with DDS support, or convert the file to PNG/TGA/EXR first. "
            "Refusing to invent pixel data."
        ) from e
    if not dst.is_file() or dst.stat().st_size <= 0:
        raise ConversionError(f"conversion produced no file for {src}")
    return dst


def materialize_group_for_backend(group: TextureGroup, work_dir: Path) -> TextureGroup:
    """Return a TextureGroup whose paths are readable by ntc-cli.

    Original TextureRef metadata (relative path, role, sha256 of the source file)
    is preserved. Only .path may point at a converted PNG under work_dir.
    """
    work_dir = Path(work_dir)
    inputs = work_dir / "inputs"
    out_textures: list[TextureRef] = []
    for t in group.textures:
        src = Path(t.path)
        ext = src.suffix.lower()
        if ext in NTC_CLI_IMAGE_EXTS:
            out_textures.append(t)
            continue
        if ext not in CONVERTIBLE_EXTS and needs_conversion(src):
            raise ConversionError(
                f"unsupported texture format for ntc-cli: {t.relative} "
                f"(extension {ext or '[none]'}). Convert to PNG/TGA/JPG/EXR first, "
                "or add a converter. Refusing to invent pixel data."
            )
        # Unique filename under inputs/ based on relative path.
        safe = "__".join(Path(t.relative).with_suffix("").parts) + ".png"
        dst = inputs / safe
        convert_texture_to_png(src, dst)
        out_textures.append(replace(t, path=dst))
    return TextureGroup(name=group.name, textures=out_textures)
