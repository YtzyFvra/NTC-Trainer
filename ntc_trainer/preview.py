"""Open the NTC-Trainer material preview through the in-repo Vulkan presenter.

Left: reference / ground truth. Middle: decompressed NTC (MLP) result.
Right: residual. A Settings panel shows loss metrics and editable
kPixelsPerBatch / training controls. Display goes through Vulkan.

The presenter binary is built from preview_vk/ (our code + Khronos headers).
This repository does not vendor NVIDIA SDK source or binaries. External
ntc-cli is used only as the compression/decompression backend.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from ntc_trainer.backends.ntc_cli import (
    DEFAULT_GRAPHICS_API,
    GRAPHICS_APIS,
    NtcCliBackend,
)
from ntc_trainer.convert import ConversionError, materialize_group_for_backend
from ntc_trainer.discover import TextureGroup, TextureRef
from ntc_trainer.options import (
    OptionError,
    add_compress_arguments,
    compress_options_from_args,
)
from ntc_trainer.preview_host import (
    PreviewHostError,
    find_preview_vk,
    launch_preview_vk,
)
from ntc_trainer.preview_ui import (
    compute_residual_rgb,
    mean_mse_loss,
    parse_training_progress,
    psnr_to_loss,
    update_metrics_from_psnr,
    PreviewMetrics,
)
from ntc_trainer.vectors import map_decompressed_images


def build_preview_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ntc-trainer preview",
        description=(
            "Open the NTC-Trainer Vulkan material preview: "
            "Reference | MLP decompress | Residual, with a Settings panel. "
            "Uses the in-repo presenter under preview_vk/ by default."
        ),
    )
    p.add_argument("--package", required=True, type=Path, help="Package directory with manifest.json")
    p.add_argument(
        "--mod-dir",
        required=True,
        type=Path,
        help="Original mod root (read-only) used to load reference textures",
    )
    p.add_argument("--group", type=str, default=None, help="Group name (default: first compressed group)")
    p.add_argument(
        "--texture",
        type=str,
        default=None,
        help="Texture path or role to feature in the three panes (default: first BaseColor/Albedo-like map)",
    )
    p.add_argument("--ntc-cli", type=str, default=None, help="Path to external ntc-cli (or set NTC_CLI)")
    p.add_argument(
        "--preview-vk",
        type=str,
        default=None,
        help="Override path to the Vulkan preview host (default: in-repo preview_vk/bin)",
    )
    p.add_argument(
        "--graphics-api",
        choices=GRAPHICS_APIS,
        default=DEFAULT_GRAPHICS_API,
        help="Must be vulkan for material preview (default vulkan)",
    )
    p.add_argument(
        "--residual-amp",
        type=float,
        default=8.0,
        help="Initial residual amplification (editable in the Settings panel)",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch directory for materialized inputs (default: <package>/_preview_work)",
    )
    p.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Capture the Vulkan window after settle (PNG)",
    )
    p.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Close the Vulkan preview host after N milliseconds",
    )
    add_compress_arguments(p)
    p.add_argument(
        "--language",
        choices=("en", "zh"),
        default="en",
        help="Interface language of the preview Setting panel: en (default) or zh",
    )
    return p


def _pick_group(doc: dict, group_name: str | None) -> dict:
    groups = list(doc.get("groups") or [])
    if not groups:
        raise SystemExit("error: package has no groups")
    if group_name:
        for g in groups:
            if g.get("name") == group_name:
                return g
        raise SystemExit(f"error: group not found: {group_name}")
    for g in groups:
        if g.get("package_file") and not (g.get("compression") or {}).get("is_packaging_test_only"):
            return g
    return groups[0]


def _texture_group_from_manifest(group: dict, mod_dir: Path) -> TextureGroup:
    textures: list[TextureRef] = []
    for t in group.get("textures") or []:
        rel = str(t.get("path") or "")
        src = mod_dir / rel
        if not src.is_file():
            raise SystemExit(f"error: reference texture not found under mod-dir: {rel}")
        textures.append(
            TextureRef(
                path=src,
                relative=rel,
                role=str(t.get("role") or "Unknown"),
                color_space=str(t.get("color_space") or "linear"),
                sha256=str(t.get("sha256") or ""),
                group_key=str(group.get("name") or ""),
            )
        )
    if not textures:
        raise SystemExit(f"error: group {group.get('name')} has no textures")
    return TextureGroup(name=str(group.get("name") or "group"), textures=textures)


_ROLE_EMBEDDED_SEMANTICS = {
    "BaseColor": (("Albedo", 0, 3),),
    "Normal": (("Normal", 0, 3),),
    "ORM": (("Metalness", 2, 1), ("Occlusion", 0, 1), ("Roughness", 1, 1)),
    "Roughness": (("Roughness", 0, 1),),
    "Metallic": (("Metalness", 0, 1),),
    "AO": (("Occlusion", 0, 1),),
    "Emissive": (("Emissive", 0, 3),),
    "Gloss": (("Glossiness", 0, 1),),
}


def _preview_texture_name(stem: str, role: str) -> str:
    # Keep names aligned with compressed semantic names when possible.
    return stem


def prepare_vulkan_material_dir(*, group: dict, mod_dir: Path, work_dir: Path) -> Path:
    """Materialize reference textures into a folder+manifest for ntc-cli / preview."""
    work_dir.mkdir(parents=True, exist_ok=True)
    mat_dir = work_dir / "material"
    if mat_dir.exists():
        shutil.rmtree(mat_dir)
    mat_dir.mkdir(parents=True, exist_ok=True)

    tg = _texture_group_from_manifest(group, mod_dir)
    try:
        backend_group = materialize_group_for_backend(tg, work_dir / "convert")
    except ConversionError as e:
        raise SystemExit(f"error: could not materialize reference textures: {e}") from e

    textures_json = []
    for t in backend_group.textures:
        src = Path(t.path)
        simple = f"{Path(t.relative).stem}.png"
        dst = mat_dir / simple
        shutil.copy2(src, dst)
        entry: dict = {
            "fileName": simple,
            "name": _preview_texture_name(Path(t.relative).stem, t.role),
            "isSRGB": t.color_space == "srgb",
            "bcFormat": "BC7",
        }
        if t.role == "BaseColor":
            entry["semantics"] = {"Albedo": "RGB"}
        elif t.role == "Normal":
            entry["semantics"] = {"Normal": "RGB"}
        elif t.role == "ORM":
            entry["semantics"] = {"Occlusion": "R", "Roughness": "G", "Metalness": "B"}
        textures_json.append(entry)

    man_path = mat_dir / "Manifest.json"
    man_path.write_text(json.dumps({"textures": textures_json}, indent=2), encoding="utf-8")
    return man_path


def _pick_featured_texture(group: dict, texture_arg: str | None) -> dict:
    textures = list(group.get("textures") or [])
    if not textures:
        raise SystemExit("error: group has no textures")
    if texture_arg:
        for t in textures:
            if t.get("path") == texture_arg or t.get("role") == texture_arg or t.get("ntc_texture_name") == texture_arg:
                return t
            if Path(str(t.get("path") or "")).name == texture_arg:
                return t
        raise SystemExit(f"error: texture not found in group: {texture_arg}")
    for prefer in ("BaseColor", "Albedo", "Diffuse"):
        for t in textures:
            if t.get("role") == prefer:
                return t
    return textures[0]


def _load_rgb_pixels(path: Path) -> list[list[list[int]]]:
    from PIL import Image  # type: ignore

    im = Image.open(path).convert("RGB")
    w, h = im.size
    raw = list(im.getdata())
    pixels: list[list[list[int]]] = []
    i = 0
    for _y in range(h):
        row: list[list[int]] = []
        for _x in range(w):
            r, g, b = raw[i]
            row.append([int(r), int(g), int(b)])
            i += 1
        pixels.append(row)
    return pixels


def _save_residual_png(path: Path, pixels: list[list[list[int]]]) -> None:
    from PIL import Image  # type: ignore

    h = len(pixels)
    w = len(pixels[0]) if h else 0
    im = Image.new("RGB", (w, h))
    flat = [tuple(px[:3]) for row in pixels for px in row]
    im.putdata(flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def _metrics_from_package(group: dict, recon_loss: float) -> tuple[PreviewMetrics, str]:
    """Build dashboard metrics for an already-compressed material.

    Training PSNR logs are not always stored in the package. When they are
    missing, Current Loss is the reconstruction MSE between reference and
    decompressed MLP images (not zero).
    """
    metrics = PreviewMetrics()
    opts = (group.get("compression") or {}).get("options") or {}
    steps = opts.get("training_steps")
    if isinstance(steps, int):
        metrics.step = steps
    lr = opts.get("network_learning_rate")
    if isinstance(lr, (int, float)):
        metrics.learning_rate = float(lr)

    note = (
        "Current Loss is reconstruction MSE (reference vs decompressed MLP). "
        "Training PSNR history was not stored in this package."
    )
    describe = (group.get("compression") or {}).get("describe") or {}
    train_stdout = ""
    if isinstance(describe, dict):
        train_stdout = str(describe.get("train_stdout") or "")
    if not train_stdout:
        # Some packages keep describe text on disk only.
        pass

    found = False
    for line in train_stdout.splitlines():
        got = parse_training_progress(line)
        if got:
            update_metrics_from_psnr(metrics, got[0], got[1])
            found = True
    if found:
        note = "Current/Min Loss derived from recorded ntc-cli intermediate PSNR lines."
    else:
        metrics.current_loss = float(recon_loss)
        metrics.min_loss = float(recon_loss)
        metrics.min_loss_step = int(metrics.step or 0)
        metrics.status = "Training OFF (viewing compressed material)"
    return metrics, note


def _build_session(
    *,
    group: dict,
    featured: dict,
    ref_png: Path,
    mlp_bmp: Path,
    residual_png: Path,
    metrics: PreviewMetrics,
    loss_note: str,
    opts_dict: dict,
    residual_amp: float,
    work_dir: Path,
    ntc_cli: Path | None,
    material_manifest: Path,
    ntc_path: Path,
    language: str = "en",
) -> Path:
    role = str(featured.get("role") or "texture")
    name = str(group.get("name") or "material")
    title = f"NTC-Trainer - {name} {role}: reference | MLP decompress | residual"
    session = {
        "title": title,
        "reference": str(ref_png.resolve()),
        "mlp": str(mlp_bmp.resolve()),
        "residual": str(residual_png.resolve()),
        "current_loss": metrics.current_loss if metrics.current_loss is not None else 0.0,
        "min_loss": metrics.min_loss if metrics.min_loss is not None else 0.0,
        "min_loss_step": metrics.min_loss_step if metrics.min_loss_step is not None else 0,
        "step": int(metrics.step or 0),
        "learning_rate": metrics.learning_rate,
        "residual_amp": float(residual_amp),
        "k_pixels_per_batch": opts_dict.get("k_pixels_per_batch"),
        "training_steps": opts_dict.get("training_steps"),
        "bits_per_pixel": opts_dict.get("bits_per_pixel", 5.0),
        "network_learning_rate": opts_dict.get("network_learning_rate"),
        "training": False,
        "loss_note": loss_note,
        "status": metrics.status or "Viewing compressed material",
        "work_dir": str(work_dir.resolve()),
        "settings_out": str((work_dir / "settings_out.json").resolve()),
        "material_manifest": str(material_manifest.resolve()),
        "output_ntc": str(ntc_path.resolve()),
        "ntc_cli": str(ntc_cli.resolve()) if ntc_cli is not None else "",
        "language": "zh" if language == "zh" else "en",
    }
    # JSON nulls for missing optional ints
    for key in ("k_pixels_per_batch", "training_steps", "network_learning_rate", "learning_rate"):
        if session[key] is None:
            pass
    path = work_dir / "preview_session.json"
    path.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_preview(argv: list[str] | None = None) -> int:
    args = build_preview_parser().parse_args(argv)
    try:
        opts = compress_options_from_args(args)
    except OptionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.graphics_api != "vulkan":
        print(
            "error: material preview display requires --graphics-api vulkan "
            "(Tkinter/CPU image windows are not used)",
            file=sys.stderr,
        )
        return 2

    package_dir: Path = args.package
    mod_dir: Path = args.mod_dir
    man_path = package_dir / "manifest.json"
    if not man_path.is_file():
        print(f"error: manifest not found: {man_path}", file=sys.stderr)
        return 2
    if not mod_dir.is_dir():
        print(f"error: mod dir not found: {mod_dir}", file=sys.stderr)
        return 2

    doc = json.loads(man_path.read_text(encoding="utf-8"))
    group = _pick_group(doc, args.group)
    package_file = group.get("package_file")
    if not package_file:
        print("error: selected group has no package_file (packaging-test-only?)", file=sys.stderr)
        return 2
    ntc_path = package_dir / str(package_file)
    if not ntc_path.is_file():
        print(f"error: compressed payload missing: {ntc_path}", file=sys.stderr)
        return 2

    exe = find_preview_vk(args.preview_vk)
    if exe is None:
        print(
            "error: in-repo Vulkan preview host not found. Build preview_vk/ "
            "(see preview_vk/build.bat) or pass --preview-vk. "
            "NTC-Trainer does not use a Tkinter window for material preview.",
            file=sys.stderr,
        )
        return 3

    work_dir = args.work_dir or (package_dir / "_preview_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    material_manifest = prepare_vulkan_material_dir(group=group, mod_dir=mod_dir, work_dir=work_dir)

    backend = NtcCliBackend(Path(args.ntc_cli) if args.ntc_cli else None, graphics_api="vulkan")
    if not backend.available():
        print(
            "error: ntc-cli unavailable; cannot decompress the .ntc for MLP preview. "
            "Set NTC_CLI or pass --ntc-cli.",
            file=sys.stderr,
        )
        return 3

    dec_dir = work_dir / "decompressed"
    if dec_dir.exists():
        shutil.rmtree(dec_dir)
    dec_dir.mkdir(parents=True, exist_ok=True)
    try:
        _cmd, images = backend.decompress_to_images(
            ntc_path=ntc_path, output_dir=dec_dir, work_dir=work_dir
        )
    except Exception as e:
        print(f"error: decompression failed: {e}", file=sys.stderr)
        return 4

    featured = _pick_featured_texture(group, args.texture)
    group_textures = [
        {
            "path": t.get("path"),
            "role": t.get("role"),
            "ntc_texture_name": t.get("ntc_texture_name"),
        }
        for t in (group.get("textures") or [])
    ]
    # map_decompressed_images expects Path list and texture dicts
    from ntc_trainer.images import read_bmp

    try:
        image_map = map_decompressed_images(images, group.get("textures") or [])
    except Exception as e:
        print(f"error: could not map decompressed images: {e}", file=sys.stderr)
        return 4

    mlp_bmp = None
    for key in (featured.get("path"), featured.get("ntc_texture_name")):
        if key and key in image_map:
            mlp_bmp = image_map[key]
            break
    if mlp_bmp is None:
        stem = Path(str(featured.get("path") or "")).stem
        for p in images:
            if stem and stem.lower() in p.stem.lower():
                mlp_bmp = p
                break
    if mlp_bmp is None:
        mlp_bmp = images[0]

    # Reference PNG from materialized material dir
    ref_name = f"{Path(str(featured.get('path') or 'tex')).stem}.png"
    ref_png = (work_dir / "material" / ref_name)
    if not ref_png.is_file():
        # try any matching
        candidates = list((work_dir / "material").glob("*.png"))
        if not candidates:
            print("error: materialized reference PNG missing", file=sys.stderr)
            return 4
        ref_png = candidates[0]

    ref_pixels = _load_rgb_pixels(ref_png)
    # BMP via PIL as well for size match
    from PIL import Image  # type: ignore

    mlp_im = Image.open(mlp_bmp).convert("RGB")
    mlp_png = work_dir / "mlp_preview.png"
    mlp_im.save(mlp_png)
    mlp_pixels = _load_rgb_pixels(mlp_png)
    residual_pixels = compute_residual_rgb(ref_pixels, mlp_pixels, amp=float(args.residual_amp))
    residual_png = work_dir / "residual_preview.png"
    _save_residual_png(residual_png, residual_pixels)
    recon_loss = mean_mse_loss(ref_pixels, mlp_pixels)
    metrics, loss_note = _metrics_from_package(group, recon_loss)

    recorded = (group.get("compression") or {}).get("options") or opts.as_public_dict()
    # Prefer recorded package options for panel defaults; CLI overrides when explicitly set.
    panel_opts = dict(recorded)
    for key, val in opts.as_public_dict().items():
        if val is not None and key in (
            "k_pixels_per_batch",
            "training_steps",
            "bits_per_pixel",
            "network_learning_rate",
            "grid_size_scale",
            "num_features",
        ):
            # keep recorded unless CLI provided non-default... simplest: merge recorded first
            pass
    if opts.k_pixels_per_batch is not None:
        panel_opts["k_pixels_per_batch"] = opts.k_pixels_per_batch
    if opts.training_steps is not None:
        panel_opts["training_steps"] = opts.training_steps
    if opts.bits_per_pixel is not None:
        panel_opts["bits_per_pixel"] = opts.bits_per_pixel
    if opts.network_learning_rate is not None:
        panel_opts["network_learning_rate"] = opts.network_learning_rate

    # Defaults if package omitted batch
    if panel_opts.get("k_pixels_per_batch") is None:
        panel_opts["k_pixels_per_batch"] = 64
    if panel_opts.get("training_steps") is None:
        # Match the ntc-cli default. A short panel default made Apply overwrite a fully trained package.
        panel_opts["training_steps"] = 100000

    session_path = _build_session(
        group=group,
        featured=featured,
        ref_png=ref_png,
        mlp_bmp=mlp_png,
        residual_png=residual_png,
        metrics=metrics,
        loss_note=loss_note,
        opts_dict=panel_opts,
        residual_amp=float(args.residual_amp),
        work_dir=work_dir,
        ntc_cli=backend.exe,
        material_manifest=material_manifest,
        ntc_path=ntc_path,
        language=getattr(args, "language", "en") or "en",
    )

    print(
        "opening in-repo Vulkan material preview "
        f"(group={group.get('name')}; texture={featured.get('role')}; "
        f"kPixelsPerBatch={panel_opts.get('k_pixels_per_batch')}; "
        f"host={exe})",
        file=sys.stderr,
    )

    cmd = [str(exe.resolve()), "--session", str(session_path.resolve())]
    if args.auto_close_ms is not None:
        cmd.extend(["--auto-close-ms", str(int(args.auto_close_ms))])
    try:
        return launch_preview_vk(
            cmd,
            work_dir=work_dir,
            screenshot=args.screenshot,
            auto_close_ms=args.auto_close_ms,
        )
    except PreviewHostError as e:
        print(f"error: {e}", file=sys.stderr)
        return 4


def main(argv: list[str] | None = None) -> int:
    return run_preview(argv)


if __name__ == "__main__":
    raise SystemExit(main())
