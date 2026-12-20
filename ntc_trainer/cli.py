"""Command-line entry: discover mod textures and write NTC packages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ntc_trainer import __version__
from ntc_trainer.backends import BackendError, NtcCliBackend
from ntc_trainer.backends.ntc_cli import DEFAULT_GRAPHICS_API, GRAPHICS_APIS
from ntc_trainer.check import check_package
from ntc_trainer.convert import ConversionError, materialize_group_for_backend
from ntc_trainer.discover import (
    TextureNameError,
    assign_ntc_texture_names,
    discover_groups,
    write_ntc_cli_manifest,
)
from ntc_trainer.images import ImageReadError
from ntc_trainer.options import (
    OptionError,
    add_compress_arguments,
    compress_options_from_args,
)
from ntc_trainer.package import new_manifest_skeleton, package_layout, write_manifest
from ntc_trainer.paths import find_absolute_paths, portable_command
from ntc_trainer.vectors import ImageMatchError, make_numeric_vectors


def _parse_describe_latent(raw: str) -> dict:
    info: dict = {
        "grid_shape": None,
        "base_bits_per_pixel": None,
        "dimensions": None,
        "channels": None,
        "mips": None,
    }
    for line in (raw or "").splitlines():
        s = line.strip()
        if s.startswith("Dimensions:"):
            info["dimensions"] = s.split(":", 1)[1].strip()
        if s.startswith("Base compression rate:"):
            info["base_bits_per_pixel"] = s.split(":", 1)[1].strip()
        if s.startswith("Latent shape:"):
            # e.g. --gridSizeScale 4 --numFeatures 16
            parts = s.split(":", 1)[1].strip()
            shape: dict = {"raw": parts}
            toks = parts.split()
            for i, tok in enumerate(toks):
                if tok == "--gridSizeScale" and i + 1 < len(toks):
                    shape["gridSizeScale"] = int(toks[i + 1])
                if tok == "--numFeatures" and i + 1 < len(toks):
                    shape["numFeatures"] = int(toks[i + 1])
            info["grid_shape"] = shape
    return info


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ntc-trainer",
        description=(
            "One-click NTC package builder: discover and group textures under a mod "
            "directory, convert DDS when needed, compress with an external NTC backend, "
            "write a runtime package, and verify test vectors."
        ),
    )
    p.add_argument("--mod-dir", required=True, type=Path, help="Mod root directory containing textures")
    p.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output package directory (never write into the mod directory)",
    )
    add_compress_arguments(p)
    p.add_argument("--ntc-cli", type=str, default=None, help="Path to ntc-cli (or set NTC_CLI)")
    p.add_argument(
        "--graphics-api",
        choices=GRAPHICS_APIS,
        default=DEFAULT_GRAPHICS_API,
        help="Graphics API passed to ntc-cli: vulkan (default, passes --vk) or dx12 (passes --dx12)",
    )
    p.add_argument(
        "--packaging-test-only",
        action="store_true",
        help="Only discover/group/write manifest + copy texture list; do NOT claim compression",
    )
    p.add_argument(
        "--dry-run-discover",
        action="store_true",
        help="Print discovered groups as JSON and exit (no package write)",
    )
    p.add_argument(
        "--skip-check",
        action="store_true",
        help="Do not run the package checker after a successful write (default is to check)",
    )
    p.add_argument(
        "--preview",
        action="store_true",
        help=(
            "After a successful pack, open the NTC-Trainer Vulkan material preview "
            "(Reference / MLP / Residual + Settings)."
        ),
    )
    p.add_argument("--preview-group", type=str, default=None, help="With --preview, group name to show")
    p.add_argument("--preview-texture", type=str, default=None, help="With --preview, texture path or role")
    p.add_argument("--preview-screenshot", type=Path, default=None, help="With --preview, PrintWindow PNG path")
    p.add_argument("--preview-auto-close-ms", type=int, default=None, help="With --preview, auto-close delay")
    p.add_argument(
        "--preview-vk",
        type=str,
        default=None,
        help="With --preview, path to the Vulkan preview host (or set NTC_PREVIEW_VK)",
    )
    p.add_argument(
        "--language",
        choices=("en", "zh"),
        default="en",
        help="With --preview, interface language of the preview and its Setting panel (default en)",
    )
    return p



def _maybe_open_preview(args, *, package_dir: Path, mod_dir: Path) -> None:
    if not getattr(args, "preview", False):
        return
    from ntc_trainer.preview import run_preview

    preview_argv = [
        "--package",
        str(package_dir),
        "--mod-dir",
        str(mod_dir),
        "--graphics-api",
        str(args.graphics_api),
        "--bits-per-pixel",
        str(args.bits_per_pixel),
    ]
    if args.ntc_cli:
        preview_argv.extend(["--ntc-cli", str(args.ntc_cli)])
    if args.preview_group:
        preview_argv.extend(["--group", str(args.preview_group)])
    if args.preview_texture:
        preview_argv.extend(["--texture", str(args.preview_texture)])
    if args.preview_screenshot:
        preview_argv.extend(["--screenshot", str(args.preview_screenshot)])
    if args.preview_auto_close_ms is not None:
        preview_argv.extend(["--auto-close-ms", str(args.preview_auto_close_ms)])
    if getattr(args, "k_pixels_per_batch", None) is not None:
        preview_argv.extend(["--k-pixels-per-batch", str(args.k_pixels_per_batch)])
    if getattr(args, "training_steps", None) is not None:
        preview_argv.extend(["--training-steps", str(args.training_steps)])
    if getattr(args, "grid_size_scale", None) is not None:
        preview_argv.extend(["--grid-size-scale", str(args.grid_size_scale)])
    if getattr(args, "num_features", None) is not None:
        preview_argv.extend(["--num-features", str(args.num_features)])
    if getattr(args, "network_learning_rate", None) is not None:
        preview_argv.extend(["--network-learning-rate", str(args.network_learning_rate)])
    if getattr(args, "preview_vk", None):
        preview_argv.extend(["--preview-vk", str(args.preview_vk)])
    if getattr(args, "language", "en") and args.language != "en":
        preview_argv.extend(["--language", str(args.language)])
    print("opening NTC-Trainer Vulkan material preview ...", file=sys.stderr)
    rc = run_preview(preview_argv)
    if rc != 0:
        print(f"warning: preview exited with code {rc}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        compress_opts = compress_options_from_args(args)
    except OptionError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    mod_dir: Path = args.mod_dir
    if not mod_dir.is_dir():
        print(f"error: mod dir not found: {mod_dir}", file=sys.stderr)
        return 2

    out_dir: Path = args.out_dir
    try:
        if out_dir.resolve() == mod_dir.resolve() or mod_dir.resolve() in out_dir.resolve().parents:
            print(
                "error: --out-dir must not be the mod directory or inside it "
                "(refusing to write into the mod tree)",
                file=sys.stderr,
            )
            return 2
    except OSError:
        pass

    print(f"discovering textures under {mod_dir} ...", file=sys.stderr)
    groups = discover_groups(mod_dir)
    if args.dry_run_discover:
        payload = {
            "mod_dir": str(mod_dir.resolve()),
            "groups": [
                {
                    "name": g.name,
                    "textures": [
                        {
                            "relative": t.relative,
                            "role": t.role,
                            "color_space": t.color_space,
                            "sha256": t.sha256,
                        }
                        for t in g.textures
                    ],
                }
                for g in groups
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not groups:
        print("error: no textures found", file=sys.stderr)
        return 2

    n_tex = sum(len(g.textures) for g in groups)
    print(f"found {len(groups)} group(s), {n_tex} texture(s)", file=sys.stderr)

    layout = package_layout(out_dir)
    layout.data_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    doc = new_manifest_skeleton("ntc-trainer", __version__)
    doc["packaging_test_only"] = bool(args.packaging_test_only)
    # Do not record mod_dir: it is a machine-specific absolute path.

    if args.ntc_cli:
        backend = NtcCliBackend(Path(args.ntc_cli), auto_find=False, graphics_api=args.graphics_api)
    else:
        backend = NtcCliBackend(auto_find=True, graphics_api=args.graphics_api)
    if not args.packaging_test_only and not backend.available():
        print(
            "error: NTC compression backend unavailable. "
            "Set NTC_CLI / --ntc-cli, or pass --packaging-test-only for discover/manifest tests. "
            "Refusing to write a fake compressed package.",
            file=sys.stderr,
        )
        return 3

    source_textures = []
    group_entries = []
    test_vectors = []

    for gi, g in enumerate(groups, start=1):
        print(f"[{gi}/{len(groups)}] group {g.name} ({len(g.textures)} texture(s))", file=sys.stderr)
        for t in g.textures:
            source_textures.append(
                {
                    "path": t.relative,
                    "role": t.role,
                    "color_space": t.color_space,
                    "sha256": t.sha256,
                    "group": g.name,
                }
            )
            test_vectors.append(
                {
                    "name": f"sha256:{t.relative}",
                    "kind": "content_hash",
                    "path": t.relative,
                    "expected_sha256": t.sha256,
                    "atol": 0,
                    "rtol": 0,
                }
            )

        try:
            ntc_names = assign_ntc_texture_names(g.textures)
        except TextureNameError as e:
            print(f"error: group {g.name}: {e}", file=sys.stderr)
            return 6
        entry: dict = {
            "name": g.name,
            "textures": [
                {
                    "path": t.relative,
                    "role": t.role,
                    "color_space": t.color_space,
                    "sha256": t.sha256,
                    "ntc_texture_name": ntc_names[t.relative],
                }
                for t in g.textures
            ],
            "latent": {
                "grid_shape": None,
                "notes": "Filled from ntc-cli --describe when real compression runs.",
            },
            "network": {
                "type": "ntc_decoder_mlp",
                "notes": "Weights live inside the .ntc binary; not duplicated in this manifest.",
            },
            "io": {
                "input": "UV + latent features for this material group",
                "output": "Reconstructed channels for listed textures",
            },
        }

        if args.packaging_test_only:
            entry["package_file"] = None
            entry["compression"] = {
                "backend": None,
                "backend_command": None,
                "bits_per_pixel": None,
                "is_real_compression": False,
                "is_packaging_test_only": True,
            }
        else:
            group_work = work_dir / g.name
            group_work.mkdir(parents=True, exist_ok=True)
            try:
                backend_group = materialize_group_for_backend(g, group_work)
            except ConversionError as e:
                print(f"error: conversion failed for group {g.name}: {e}", file=sys.stderr)
                return 8
            man_path = work_dir / f"{g.name}.manifest.json"
            write_ntc_cli_manifest(backend_group, man_path)
            ntc_path = layout.data_dir / f"{g.name}.ntc"
            try:
                result = backend.compress_group(
                    manifest_path=man_path,
                    output_ntc=ntc_path,
                    bits_per_pixel=float(compress_opts.bits_per_pixel),
                    work_dir=group_work,
                    compress_options=compress_opts,
                )
            except BackendError as e:
                print(f"error: compression failed for group {g.name}: {e}", file=sys.stderr)
                return 4
            entry["package_file"] = f"data/{g.name}.ntc"
            entry["compression"] = {
                "backend": result.backend_name,
                "backend_command": portable_command(result.command, layout.root, result.backend_name),
                "graphics_api": backend.graphics_api,
                "bits_per_pixel": result.bits_per_pixel,
                "options": compress_opts.as_public_dict(),
                "is_real_compression": True,
                "is_packaging_test_only": False,
                "describe": {
                    "bpp_lines": result.describe.get("bpp_lines"),
                    "exit": result.describe.get("exit"),
                },
            }
            # Keep raw describe in a sidecar to avoid huge manifests
            (layout.data_dir / f"{g.name}.describe.txt").write_text(
                str(result.describe.get("raw") or ""), encoding="utf-8"
            )
            parsed = _parse_describe_latent(str(result.describe.get("raw") or ""))
            entry["latent"]["grid_shape"] = parsed.get("grid_shape")
            entry["latent"]["dimensions"] = parsed.get("dimensions")
            entry["latent"]["base_bits_per_pixel"] = parsed.get("base_bits_per_pixel")
            entry["latent"]["notes"] = (
                f"See data/{g.name}.describe.txt for full ntc-cli --describe output."
            )

            # Numeric test vectors: decompress the payload and record fixed texels.
            dec_dir = group_work / "decompressed"
            try:
                backend.decompress_to_images(
                    ntc_path=ntc_path,
                    output_dir=dec_dir,
                    work_dir=group_work,
                )
                images = sorted(p for p in dec_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bmp")
                numeric = make_numeric_vectors(
                    group_name=g.name,
                    package_file=entry["package_file"],
                    textures=entry["textures"],
                    images=images,
                    graphics_api=backend.graphics_api,
                )
            except (BackendError, ImageReadError, ImageMatchError, FileNotFoundError, OSError) as e:
                print(
                    f"error: could not build numeric test vectors for group {g.name}: {e}\n"
                    "The package manifest was not written. Refusing to record fake decompressed values.",
                    file=sys.stderr,
                )
                return 5
            if not numeric:
                print(
                    f"error: no numeric test vectors produced for group {g.name}; manifest not written",
                    file=sys.stderr,
                )
                return 5
            test_vectors.extend(numeric)

        group_entries.append(entry)

    doc["source_textures"] = source_textures
    doc["groups"] = group_entries
    doc["test_vectors"] = test_vectors
    leaks = find_absolute_paths(doc)
    if leaks:
        print(
            "error: refusing to write a manifest containing machine-specific absolute paths: "
            + "; ".join(f"{where}={value!r}" for where, value in leaks),
            file=sys.stderr,
        )
        return 7
    write_manifest(layout.manifest, doc)

    print(f"wrote package: {layout.root}")
    print(f"  groups: {len(group_entries)}")
    print(f"  packaging_test_only: {doc['packaging_test_only']}")
    print(f"  numeric test vectors: {sum(1 for v in test_vectors if v.get('kind') == 'decompressed_texel')}")
    print(f"  manifest: {layout.manifest}")

    if args.skip_check or args.packaging_test_only:
        if args.packaging_test_only and not args.skip_check:
            # Still verify hashes for packaging-test packages.
            print("checking package ...")
            passed, failed, messages = check_package(
                layout.root,
                mod_dir,
                ntc_cli=args.ntc_cli,
                graphics_api=args.graphics_api,
            )
            for m in messages:
                print(m)
            print(f"check: passed={passed} failed={failed}")
            return 0 if failed == 0 else 9
        if args.skip_check and not args.packaging_test_only:
            _maybe_open_preview(args, package_dir=layout.root, mod_dir=mod_dir)
        return 0

    print("checking package ...")
    passed, failed, messages = check_package(
        layout.root,
        mod_dir,
        ntc_cli=args.ntc_cli,
        graphics_api=args.graphics_api,
    )
    for m in messages:
        print(m)
    print(f"check: passed={passed} failed={failed}")
    if failed:
        print(
            "error: package check failed after write; see messages above",
            file=sys.stderr,
        )
        return 9
    print("one-click pack+check succeeded")
    _maybe_open_preview(args, package_dir=layout.root, mod_dir=mod_dir)
    return 0


def dispatch(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "preview":
        from ntc_trainer.preview import main as preview_main

        return preview_main(argv[1:])
    return main(argv)


if __name__ == "__main__":
    raise SystemExit(dispatch())
