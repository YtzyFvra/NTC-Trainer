"""Read an NTC package and verify test vectors (content hashes and decompressed texels)."""

from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
from pathlib import Path
from typing import Any

from ntc_trainer.backends.base import BackendError
from ntc_trainer.backends.ntc_cli import GRAPHICS_APIS, NtcCliBackend
from ntc_trainer.images import ImageReadError, read_bmp
from ntc_trainer.package import load_package
from ntc_trainer.vectors import VECTOR_KIND, ImageMatchError, compare_texel, map_decompressed_images


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _check_numeric_vectors(
    doc: dict[str, Any],
    layout_root: Path,
    vectors: list[dict[str, Any]],
    *,
    ntc_cli: str | None,
    graphics_api: str | None,
    messages: list[str],
) -> tuple[int, int]:
    passed = 0
    failed = 0
    by_file: dict[str, list[dict[str, Any]]] = {}
    for tv in vectors:
        by_file.setdefault(str(tv.get("package_file") or ""), []).append(tv)

    groups_by_file = {g.get("package_file"): g for g in doc.get("groups", []) if g.get("package_file")}

    for package_file, tvs in by_file.items():
        payload = layout_root / package_file if package_file else None
        if payload is None or not payload.is_file():
            failed += len(tvs)
            for tv in tvs:
                messages.append(f"FAIL {tv.get('name', '?')}: missing payload {package_file!r}")
            continue

        # Use the graphics API recorded at compression time unless overridden.
        group = groups_by_file.get(package_file) or {}
        recorded_api = (group.get("compression") or {}).get("graphics_api")
        api = graphics_api or (recorded_api if recorded_api in GRAPHICS_APIS else "vulkan")
        if ntc_cli:
            backend = NtcCliBackend(Path(ntc_cli), auto_find=False, graphics_api=api)
        else:
            backend = NtcCliBackend(auto_find=True, graphics_api=api)
        if not backend.available():
            failed += len(tvs)
            for tv in tvs:
                messages.append(
                    f"FAIL {tv.get('name', '?')}: ntc-cli unavailable, cannot decompress {package_file} "
                    "to recompute numeric test vectors (set NTC_CLI or pass --ntc-cli)"
                )
            continue

        with tempfile.TemporaryDirectory(prefix="ntc-check-") as tmp:
            tmp_dir = Path(tmp)
            try:
                backend.decompress_to_images(ntc_path=payload, output_dir=tmp_dir / "img", work_dir=tmp_dir)
            except BackendError as e:
                failed += len(tvs)
                for tv in tvs:
                    messages.append(f"FAIL {tv.get('name', '?')}: decompression failed: {e}")
                continue
            img_dir = tmp_dir / "img"
            images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bmp")
            cache: dict[str, Any] = {}
            group_textures = list(group.get("textures", []))
            image_map: dict[str, Path] | None = None
            map_error: str | None = None
            try:
                image_map = map_decompressed_images(images, group_textures)
            except ImageMatchError as e:
                map_error = str(e)
            textures_by_path = {t.get("path"): t for t in group_textures}
            for tv in vectors_in_order(tvs):
                name = tv.get("name", "?")
                tex_path = str(tv.get("texture") or "")
                try:
                    if tex_path not in cache:
                        if image_map is None:
                            raise ImageMatchError(map_error or "could not map decompressed images")
                        if tex_path not in image_map:
                            raise ImageMatchError(
                                f"texture {tex_path!r} is not listed in group {group.get('name')!r}"
                            )
                        cache[tex_path] = read_bmp(image_map[tex_path])
                    img = cache[tex_path]
                    x, y = int(tv["x"]), int(tv["y"])
                    if int(tv.get("width", img.width)) != img.width or int(tv.get("height", img.height)) != img.height:
                        raise ImageReadError(
                            f"size mismatch: vector {tv.get('width')}x{tv.get('height')}, "
                            f"decompressed {img.width}x{img.height}"
                        )
                    px = img.texel(x, y)
                    ch_names = list(tv.get("channels") or [])
                    expected = list(tv.get("expected") or [])
                    if not ch_names or len(ch_names) != len(expected):
                        raise ImageReadError("missing channels/expected or length mismatch")
                    actual = []
                    for ch in ch_names:
                        if ch not in img.channels:
                            raise ImageReadError(f"channel {ch} not in decompressed image {img.channels}")
                        actual.append(px[img.channels.index(ch)])
                    atol = float(tv.get("atol", 0))
                    rtol = float(tv.get("rtol", 0))
                    ok, worst = compare_texel(expected, actual, atol, rtol)
                except (KeyError, TypeError, ValueError, FileNotFoundError, ImageReadError, ImageMatchError) as e:
                    failed += 1
                    messages.append(f"FAIL {name}: {e}")
                    continue
                if ok:
                    passed += 1
                    messages.append(f"PASS {name}: expected={expected} actual={actual} max_diff={worst:g}")
                else:
                    failed += 1
                    messages.append(
                        f"FAIL {name}: expected={expected} actual={actual} max_diff={worst:g} "
                        f"atol={atol:g} rtol={rtol:g}"
                    )
    return passed, failed


def vectors_in_order(tvs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list(tvs)


def check_package(
    package_dir: Path,
    mod_dir: Path | None = None,
    *,
    ntc_cli: str | None = None,
    graphics_api: str | None = None,
) -> tuple[int, int, list[str]]:
    doc, layout = load_package(package_dir)
    passed = 0
    failed = 0
    messages: list[str] = []

    if doc.get("kind") != "ntc":
        messages.append(f"FAIL kind: expected ntc, got {doc.get('kind')}")
        return 0, 1, messages

    # Verify real-compression files exist when claimed
    real_groups = []
    for g in doc.get("groups", []):
        comp = g.get("compression") or {}
        pf = g.get("package_file")
        if comp.get("is_real_compression"):
            real_groups.append(g)
            if not pf:
                failed += 1
                messages.append(f"FAIL group {g.get('name')}: real compression but no package_file")
                continue
            path = layout.root / pf
            if not path.is_file():
                failed += 1
                messages.append(f"FAIL missing payload: {pf}")
            else:
                passed += 1
                messages.append(f"PASS payload exists: {pf}")
        elif comp.get("is_packaging_test_only") or doc.get("packaging_test_only"):
            passed += 1
            messages.append(f"PASS packaging_test_only group: {g.get('name')}")

    vectors = doc.get("test_vectors") or []
    numeric_vectors: list[dict[str, Any]] = []
    for tv in vectors:
        kind = tv.get("kind") or "content_hash"
        name = tv.get("name", "?")
        if kind == VECTOR_KIND:
            numeric_vectors.append(tv)
            continue
        if kind != "content_hash":
            failed += 1
            messages.append(f"FAIL {name}: unsupported vector kind {kind}")
            continue
        rel = tv.get("path")
        expected = tv.get("expected_sha256")
        if not rel or not expected:
            failed += 1
            messages.append(f"FAIL {name}: missing path/expected_sha256")
            continue
        # Resolve against mod_dir if provided, else against package root / sources
        candidates: list[Path] = []
        if mod_dir is not None:
            candidates.append(mod_dir / rel)
        candidates.append(layout.root / "sources" / rel)
        candidates.append(layout.root / rel)
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            # Hash is still recorded; without source file we can only check presence in manifest
            if any(t.get("sha256") == expected for t in doc.get("source_textures", [])):
                passed += 1
                messages.append(f"PASS {name}: sha256 recorded in manifest (source file not beside package)")
            else:
                failed += 1
                messages.append(f"FAIL {name}: source not found and hash not in source_textures")
            continue
        actual = sha256_file(found)
        if actual == expected:
            passed += 1
            messages.append(f"PASS {name}")
        else:
            failed += 1
            messages.append(f"FAIL {name}: hash mismatch")

    # A real compressed package must carry numeric vectors for every real group.
    if not doc.get("packaging_test_only"):
        covered = {tv.get("package_file") for tv in numeric_vectors}
        for g in real_groups:
            if g.get("package_file") and g.get("package_file") not in covered:
                failed += 1
                messages.append(
                    f"FAIL group {g.get('name')}: real compression but no decompressed_texel test vectors"
                )

    if numeric_vectors:
        p, f = _check_numeric_vectors(
            doc,
            layout.root,
            numeric_vectors,
            ntc_cli=ntc_cli,
            graphics_api=graphics_api,
            messages=messages,
        )
        passed += p
        failed += f

    return passed, failed, messages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ntc-check-package")
    p.add_argument("package_dir", type=Path)
    p.add_argument("--mod-dir", type=Path, default=None, help="Original mod dir for hash recompute")
    p.add_argument("--ntc-cli", type=str, default=None, help="Path to external ntc-cli used to decompress (or set NTC_CLI)")
    p.add_argument(
        "--graphics-api",
        choices=GRAPHICS_APIS,
        default=None,
        help="Graphics API for decompression; default is the API recorded in the package, else vulkan",
    )
    args = p.parse_args(argv)
    try:
        passed, failed, messages = check_package(
            args.package_dir,
            args.mod_dir,
            ntc_cli=args.ntc_cli,
            graphics_api=args.graphics_api,
        )
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for m in messages:
        print(m)
    print(f"summary: passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
