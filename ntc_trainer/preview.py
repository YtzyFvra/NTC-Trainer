"""Open an NTC-Trainer material preview for one package group."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ntc_trainer.backends import BackendError, NtcCliBackend
from ntc_trainer.backends.ntc_cli import DEFAULT_GRAPHICS_API, GRAPHICS_APIS
from ntc_trainer.convert import ConversionError, convert_texture_to_png
from ntc_trainer.options import (
    CompressOptions,
    OptionError,
    add_compress_arguments,
    compress_options_from_args,
)
from ntc_trainer.preview_ui import (
    PreviewApp,
    PreviewImages,
    PreviewMetrics,
    SettingsState,
    compute_residual_rgb,
    load_rgb_pixels,
    mean_mse_loss,
    save_rgb_png,
)
from ntc_trainer.vectors import ImageMatchError, map_decompressed_images


def build_preview_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ntc-trainer preview",
        description=(
            "Show a three-pane NTC material preview: reference, decompressed/MLP result, "
            "and residual, with a Settings panel. Decompression uses external ntc-cli "
            "with Vulkan by default."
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
        help="Texture path or role to display (default: first texture in the group)",
    )
    p.add_argument("--ntc-cli", type=str, default=None, help="Path to ntc-cli (or set NTC_CLI)")
    p.add_argument(
        "--graphics-api",
        choices=GRAPHICS_APIS,
        default=DEFAULT_GRAPHICS_API,
        help="Graphics API for decompression (default vulkan)",
    )
    p.add_argument(
        "--residual-amp",
        type=float,
        default=8.0,
        help="Residual amplification for the right pane (default 8)",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch directory for decompression (default: <package>/_preview_work)",
    )
    p.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Capture the preview window to this PNG via PrintWindow",
    )
    p.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Automatically close the preview window after N milliseconds",
    )
    add_compress_arguments(p)
    # bits-per-pixel is unused for view-only preview but kept for Settings display.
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


def _pick_texture(group: dict, texture: str | None) -> dict:
    textures = list(group.get("textures") or [])
    if not textures:
        raise SystemExit(f"error: group {group.get('name')} has no textures")
    if not texture:
        return textures[0]
    key = texture.lower()
    for t in textures:
        if str(t.get("path") or "").lower() == key:
            return t
        if str(t.get("role") or "").lower() == key:
            return t
        if Path(str(t.get("path") or "")).stem.lower() == key:
            return t
        if str(t.get("ntc_texture_name") or "").lower() == key:
            return t
    raise SystemExit(f"error: texture not found in group: {texture}")


def prepare_preview_images(
    *,
    package_dir: Path,
    mod_dir: Path,
    group: dict,
    texture: dict,
    backend: NtcCliBackend,
    work_dir: Path,
    residual_amp: float,
) -> tuple[PreviewImages, PreviewMetrics, Path]:
    package_file = group.get("package_file")
    if not package_file:
        raise SystemExit("error: selected group has no package_file (packaging-test-only?)")
    ntc_path = package_dir / str(package_file)
    if not ntc_path.is_file():
        raise SystemExit(f"error: compressed payload missing: {ntc_path}")

    work_dir.mkdir(parents=True, exist_ok=True)
    dec_dir = work_dir / "decompressed"
    if dec_dir.exists():
        for p in dec_dir.glob("*"):
            if p.is_file():
                p.unlink()
    else:
        dec_dir.mkdir(parents=True, exist_ok=True)

    backend.decompress_to_images(ntc_path=ntc_path, output_dir=dec_dir, work_dir=work_dir)
    images = sorted(p for p in dec_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bmp")
    try:
        mapping = map_decompressed_images(images, list(group.get("textures") or []))
    except ImageMatchError as e:
        raise SystemExit(f"error: could not match decompressed images: {e}") from e

    src_rel = str(texture["path"])
    src_path = mod_dir / src_rel
    if not src_path.is_file():
        raise SystemExit(f"error: reference texture not found under mod-dir: {src_rel}")

    ref_png = work_dir / "reference.png"
    dec_png = work_dir / "decompressed.png"
    res_png = work_dir / "residual.png"
    try:
        if src_path.suffix.lower() == ".png":
            _copy_png(src_path, ref_png)
        else:
            convert_texture_to_png(src_path, ref_png)
    except ConversionError as e:
        raise SystemExit(f"error: could not load reference texture: {e}") from e

    dec_bmp = mapping[src_rel]
    convert_texture_to_png(dec_bmp, dec_png)

    ref_px = load_rgb_pixels(ref_png)
    dec_px = load_rgb_pixels(dec_png)
    # Match sizes by cropping to overlap.
    h = min(len(ref_px), len(dec_px))
    w = min(len(ref_px[0]), len(dec_px[0])) if h else 0
    ref_px = [row[:w] for row in ref_px[:h]]
    dec_px = [row[:w] for row in dec_px[:h]]
    res_px = compute_residual_rgb(ref_px, dec_px, amp=residual_amp)
    save_rgb_png(res_png, res_px)

    loss = mean_mse_loss(ref_px, dec_px)
    metrics = PreviewMetrics(
        current_loss=loss,
        min_loss=loss,
        min_loss_step=0,
        step=0,
        status="package preview (Vulkan decompress)",
    )
    images_out = PreviewImages(
        reference_png=ref_png,
        decompressed_png=dec_png,
        residual_png=res_png,
        group_name=str(group.get("name") or ""),
        texture_label=str(texture.get("role") or Path(src_rel).name),
        title_suffix="Vulkan",
    )
    return images_out, metrics, work_dir


def _copy_png(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(Path(src).read_bytes())


def run_preview(argv: list[str] | None = None) -> int:
    args = build_preview_parser().parse_args(argv)
    try:
        opts = compress_options_from_args(args)
    except OptionError as e:
        print(f"error: {e}", file=sys.stderr)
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
    texture = _pick_texture(group, args.texture)

    if args.ntc_cli:
        backend = NtcCliBackend(Path(args.ntc_cli), auto_find=False, graphics_api=args.graphics_api)
    else:
        backend = NtcCliBackend(auto_find=True, graphics_api=args.graphics_api)
    if not backend.available():
        print(
            "error: ntc-cli unavailable for Vulkan decompression. Set NTC_CLI / --ntc-cli.",
            file=sys.stderr,
        )
        return 3

    work_dir = args.work_dir or (package_dir / "_preview_work")
    try:
        images, metrics, _ = prepare_preview_images(
            package_dir=package_dir,
            mod_dir=mod_dir,
            group=group,
            texture=texture,
            backend=backend,
            work_dir=work_dir,
            residual_amp=float(args.residual_amp),
        )
    except BackendError as e:
        print(f"error: decompression failed: {e}", file=sys.stderr)
        return 4

    metrics.learning_rate = opts.network_learning_rate
    settings = SettingsState(
        residual_amp=float(args.residual_amp),
        bits_per_pixel=opts.bits_per_pixel,
        k_pixels_per_batch=opts.k_pixels_per_batch,
        training_steps=opts.training_steps,
        grid_size_scale=opts.grid_size_scale,
        num_features=opts.num_features,
        grid_learning_rate=opts.grid_learning_rate,
        network_learning_rate=opts.network_learning_rate,
        batch_note=opts.as_public_dict()["batch_note"],
    )

    def on_apply(s: SettingsState) -> None:
        # Recompute residual with new amplification only (view-only mode).
        if images.reference_png and images.decompressed_png and images.residual_png:
            ref_px = load_rgb_pixels(images.reference_png)
            dec_px = load_rgb_pixels(images.decompressed_png)
            h = min(len(ref_px), len(dec_px))
            w = min(len(ref_px[0]), len(dec_px[0])) if h else 0
            ref_px = [row[:w] for row in ref_px[:h]]
            dec_px = [row[:w] for row in dec_px[:h]]
            save_rgb_png(images.residual_png, compute_residual_rgb(ref_px, dec_px, amp=s.residual_amp))
            app.set_images(images)

    app = PreviewApp(
        settings=settings,
        images=images,
        metrics=metrics,
        editable_settings=True,
        on_apply_settings=on_apply,
        screenshot_path=args.screenshot,
        auto_close_ms=args.auto_close_ms,
    )
    # Attach for closure above
    globals_app = {"app": app}

    def on_apply_bound(s: SettingsState) -> None:
        if images.reference_png and images.decompressed_png and images.residual_png:
            ref_px = load_rgb_pixels(images.reference_png)
            dec_px = load_rgb_pixels(images.decompressed_png)
            h = min(len(ref_px), len(dec_px))
            w = min(len(ref_px[0]), len(dec_px[0])) if h else 0
            ref_px = [row[:w] for row in ref_px[:h]]
            dec_px = [row[:w] for row in dec_px[:h]]
            save_rgb_png(images.residual_png, compute_residual_rgb(ref_px, dec_px, amp=s.residual_amp))
            globals_app["app"].set_images(images)

    app.on_apply_settings = on_apply_bound
    return app.run()


def main(argv: list[str] | None = None) -> int:
    return run_preview(argv)


if __name__ == "__main__":
    raise SystemExit(main())
