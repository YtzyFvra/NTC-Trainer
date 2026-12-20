"""Open the NTC-Trainer material preview through an external Vulkan presenter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ntc_trainer.backends.ntc_cli import DEFAULT_GRAPHICS_API, GRAPHICS_APIS
from ntc_trainer.convert import ConversionError, materialize_group_for_backend
from ntc_trainer.discover import TextureGroup, TextureRef
from ntc_trainer.options import (
    OptionError,
    add_compress_arguments,
    compress_options_from_args,
)
from ntc_trainer.preview_host import (
    PreviewHostError,
    build_preview_vk_command,
    find_preview_vk,
    launch_preview_vk,
)


def build_preview_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ntc-trainer preview",
        description=(
            "Open the NTC-Trainer material preview in an external Vulkan/ImGui presenter: "
            "Reference | MLP decompress | Residual, with a Settings panel. "
            "Compression training controls in that panel (including kPixelsPerBatch) apply "
            "to a new Vulkan compression inside the presenter. "
            "This repo does not vendor the presenter binary; set NTC_PREVIEW_VK / --preview-vk."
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
        help="Unused for Vulkan host selection (kept for CLI compatibility); the presenter shows all maps",
    )
    p.add_argument("--ntc-cli", type=str, default=None, help="Unused for Vulkan display (kept for compatibility)")
    p.add_argument(
        "--preview-vk",
        type=str,
        default=None,
        help="Path to the Vulkan preview host (or set NTC_PREVIEW_VK)",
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
        default=None,
        help="Ignored by the Vulkan host CLI (residual gain is edited in the Settings panel)",
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Scratch directory for materialized reference inputs (default: <package>/_preview_work)",
    )
    p.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Capture the Vulkan window to this PNG via PrintWindow",
    )
    p.add_argument(
        "--auto-close-ms",
        type=int,
        default=None,
        help="Close the Vulkan preview host after N milliseconds (only the process we started)",
    )
    add_compress_arguments(p)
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
    """Match the texture name stored in the compressed file.

    The compressor appends semantic bindings to the texture name, for example
    base|ntcsem:Albedo:0:3. The Vulkan preview host compares those stored names
    with the reference manifest names exactly.
    """
    semantics = _ROLE_EMBEDDED_SEMANTICS.get(role)
    if not semantics:
        return stem
    parts = ",".join(f"{name}:{first}:{count}" for name, first, count in semantics)
    return f"{stem}|ntcsem:{parts}"


def prepare_vulkan_material_dir(*, group: dict, mod_dir: Path, work_dir: Path) -> Path:
    """Materialize reference textures into a folder+manifest the Vulkan host can load.

    Returns the Manifest.json path. The Vulkan host must load that file, not the
    folder: loading a folder rewrites texture names by stripping a common prefix,
    which then no longer matches the names stored in the compressed file.
    """
    import shutil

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
    used = {
        "note": (
            "Training controls such as kPixelsPerBatch, trainingSteps, and learning rates "
            "are edited in the Vulkan Settings panel. Compress there runs a new Vulkan "
            "compression for the loaded material. CLI --k-pixels-per-batch affects "
            "one-click ntc-cli packaging, not this live panel."
        ),
        "group": group.get("name"),
        "package_file": group.get("package_file"),
        "compression_options_recorded": (group.get("compression") or {}).get("options"),
    }
    (work_dir / "preview_settings_note.json").write_text(
        json.dumps(used, indent=2), encoding="utf-8"
    )
    return man_path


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
            "error: Vulkan preview host unavailable. Install/build the external ntc-preview-vk "
            "presenter and set NTC_PREVIEW_VK or pass --preview-vk. "
            "NTC-Trainer does not vendor NVIDIA SDK binaries, and does not use a Tkinter window "
            "for material preview.",
            file=sys.stderr,
        )
        return 3

    work_dir = args.work_dir or (package_dir / "_preview_work")
    material_manifest = prepare_vulkan_material_dir(group=group, mod_dir=mod_dir, work_dir=work_dir)

    # Record CLI compress options that produced the package (read-only context for the user).
    recorded = (group.get("compression") or {}).get("options") or opts.as_public_dict()
    print(
        "opening Vulkan material preview "
        f"(group={group.get('name')}; recorded kPixelsPerBatch="
        f"{recorded.get('k_pixels_per_batch')}; trainingSteps="
        f"{recorded.get('training_steps')})",
        file=sys.stderr,
    )
    print(
        "Settings panel: edit kPixelsPerBatch / trainingSteps / learning rates there and run "
        "compression in the Vulkan presenter to apply them. "
        "CLI packaging flags do not silently change from the panel.",
        file=sys.stderr,
    )

    try:
        cmd = build_preview_vk_command(
            exe=exe,
            material_path=material_manifest,
            ntc_path=ntc_path,
            graphics_api="vulkan",
            adapter=opts.adapter,
        )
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
