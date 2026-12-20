"""Read an NTC package and verify test vectors (content hashes)."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from ntc_trainer.package import load_package


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_package(package_dir: Path, mod_dir: Path | None = None) -> tuple[int, int, list[str]]:
    doc, layout = load_package(package_dir)
    passed = 0
    failed = 0
    messages: list[str] = []

    if doc.get("kind") != "ntc":
        messages.append(f"FAIL kind: expected ntc, got {doc.get('kind')}")
        return 0, 1, messages

    # Verify real-compression files exist when claimed
    for g in doc.get("groups", []):
        comp = g.get("compression") or {}
        pf = g.get("package_file")
        if comp.get("is_real_compression"):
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
    for tv in vectors:
        kind = tv.get("kind") or "content_hash"
        name = tv.get("name", "?")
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

    return passed, failed, messages


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ntc-check-package")
    p.add_argument("package_dir", type=Path)
    p.add_argument("--mod-dir", type=Path, default=None, help="Original mod dir for hash recompute")
    args = p.parse_args(argv)
    try:
        passed, failed, messages = check_package(args.package_dir, args.mod_dir)
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for m in messages:
        print(m)
    print(f"summary: passed={passed} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
