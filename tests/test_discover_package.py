"""CPU-only discovery / manifest / packaging roundtrip tests."""

from __future__ import annotations

import json
import struct
import unittest
import zlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ntc_trainer.discover import discover_groups
from ntc_trainer.cli import main as cli_main
from ntc_trainer.check import check_package
from ntc_trainer.package import load_package


def _png_rgb(path: Path, w: int, h: int, rgb: tuple[int, int, int]) -> None:
    """Write a tiny uncompressed-filter PNG without third-party deps."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def _wipe_dir(path: Path) -> None:
    if not path.exists():
        return
    for p in sorted(path.rglob("*"), reverse=True):
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            p.rmdir()
    if path.is_dir():
        path.rmdir()


class DiscoverPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fix = Path(__file__).resolve().parent / "fixtures" / "synthetic_mod"
        mat = cls.fix / "SomeMat"
        _png_rgb(mat / "SomeMat_BaseColor.png", 8, 8, (200, 40, 40))
        _png_rgb(mat / "SomeMat_Normal.png", 8, 8, (128, 128, 255))
        _png_rgb(mat / "SomeMat_ORM.png", 8, 8, (255, 128, 0))

    def test_discover_groups(self) -> None:
        groups = discover_groups(self.fix)
        self.assertEqual(len(groups), 1)
        g = groups[0]
        roles = sorted(t.role for t in g.textures)
        self.assertEqual(roles, ["BaseColor", "Normal", "ORM"])
        self.assertEqual(g.by_role("BaseColor").color_space, "srgb")
        self.assertEqual(g.by_role("Normal").color_space, "linear")

    def test_packaging_roundtrip(self) -> None:
        out = Path(__file__).resolve().parent / "_out_packaging_test"
        _wipe_dir(out)
        rc = cli_main(
            [
                "--mod-dir",
                str(self.fix),
                "--out-dir",
                str(out),
                "--packaging-test-only",
            ]
        )
        self.assertEqual(rc, 0)
        doc, layout = load_package(out)
        self.assertEqual(doc["kind"], "ntc")
        self.assertTrue(doc["packaging_test_only"])
        self.assertEqual(doc["format_version"], 1)
        self.assertTrue(layout.manifest.is_file())
        for g in doc["groups"]:
            self.assertTrue(g["compression"]["is_packaging_test_only"])
            self.assertFalse(g["compression"]["is_real_compression"])
            self.assertIsNone(g["package_file"])
        passed, failed, messages = check_package(out, self.fix)
        self.assertEqual(failed, 0, msg="\n".join(messages))
        self.assertGreater(passed, 0)

    def test_backend_missing_fails_closed(self) -> None:
        out = Path(__file__).resolve().parent / "_out_should_fail"
        _wipe_dir(out)
        out.mkdir(parents=True, exist_ok=True)
        rc = cli_main(
            [
                "--mod-dir",
                str(self.fix),
                "--out-dir",
                str(out),
                "--ntc-cli",
                str(out / "definitely-missing-ntc-cli.exe"),
            ]
        )
        self.assertEqual(rc, 3)
        man = out / "manifest.json"
        self.assertFalse(man.is_file(), "must not write a success manifest when backend missing")


if __name__ == "__main__":
    unittest.main()
