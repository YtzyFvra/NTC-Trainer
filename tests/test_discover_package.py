"""CPU-only discovery / manifest / packaging roundtrip tests."""

from __future__ import annotations

import json
import os
import struct
import unittest
import zlib
from pathlib import Path
from unittest import mock
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ntc_trainer.discover import discover_groups
from ntc_trainer.cli import main as cli_main
from ntc_trainer.check import check_package
from ntc_trainer.package import load_package
from ntc_trainer.images import read_bmp
from ntc_trainer.backends.ntc_cli import NtcCliBackend, graphics_api_args
from ntc_trainer.vectors import compare_texel, sample_positions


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


def _bmp32(path: Path, w: int, h: int, fn, *, top_down: bool = False) -> None:
    """Write a 32-bit BI_BITFIELDS BMP (BGRA), bottom-up by default."""
    stride = w * 4
    rows = []
    for y in range(h):
        rows.append(b"".join(bytes((fn(x, y)[2], fn(x, y)[1], fn(x, y)[0], 255)) for x in range(w)))
    stored = rows if top_down else list(reversed(rows))
    pixels = b"".join(stored)
    offset = 14 + 108
    header = b"BM" + struct.pack("<IHHI", offset + len(pixels), 0, 0, offset)
    dib = struct.pack("<IiiHHIIiiII", 108, w, -h if top_down else h, 1, 32, 3, len(pixels), 0, 0, 0, 0)
    dib += struct.pack("<IIII", 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    dib += b"\x00" * (108 - len(dib))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + dib + pixels)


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


class BmpAndVectorTests(unittest.TestCase):
    def test_bmp_bottom_up_and_top_down(self) -> None:
        out = Path(__file__).resolve().parent / "_out_bmp"
        fn = lambda x, y: (x * 10, y * 20, 7)
        for top_down in (False, True):
            p = out / f"img_{int(top_down)}.bmp"
            _bmp32(p, 4, 3, fn, top_down=top_down)
            img = read_bmp(p)
            self.assertEqual((img.width, img.height), (4, 3))
            self.assertEqual(img.channels, ["R", "G", "B", "A"])
            for y in range(3):
                for x in range(4):
                    self.assertEqual(img.texel(x, y), [x * 10, y * 20, 7, 255])

    def test_sample_positions_and_tolerance(self) -> None:
        self.assertEqual(sample_positions(64, 64), [(0, 0), (63, 0), (0, 63), (63, 63), (32, 32), (16, 47)])
        self.assertTrue(compare_texel([200, 40, 40], [199, 41, 40], 2, 0)[0])
        self.assertFalse(compare_texel([200, 40, 40], [197, 40, 40], 2, 0)[0])

    def test_graphics_api_is_explicit(self) -> None:
        self.assertEqual(graphics_api_args("vulkan"), ["--vk"])
        self.assertEqual(graphics_api_args("dx12"), ["--dx12"])
        with self.assertRaises(Exception):
            graphics_api_args("auto")


class _FakeProc:
    def __init__(self, returncode: int = 0):
        self.returncode = returncode
        self.stdout = ""
        self.stderr = ""


class GraphicsApiCommandTests(unittest.TestCase):
    """The executable path must not influence the graphics API."""

    def _commands(self, exe_name: str, graphics_api: str) -> list[list[str]]:
        out = Path(__file__).resolve().parent / "_out_api"
        _wipe_dir(out)
        out.mkdir(parents=True)
        exe = out / exe_name
        exe.write_bytes(b"")
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(list(cmd))
            for tok in cmd:
                if tok.startswith("--saveCompressed="):
                    Path(tok.split("=", 1)[1]).write_bytes(b"fake")
                if tok.startswith("--saveImages="):
                    d = Path(tok.split("=", 1)[1])
                    d.mkdir(parents=True, exist_ok=True)
                    _bmp32(d / "BaseColor.bmp", 2, 2, lambda x, y: (1, 2, 3))
            return _FakeProc(0)

        backend = NtcCliBackend(exe, auto_find=False, graphics_api=graphics_api)
        with mock.patch("ntc_trainer.backends.ntc_cli.subprocess.run", side_effect=fake_run):
            backend.compress_group(
                manifest_path=out / "m.json", output_ntc=out / "a.ntc", bits_per_pixel=5.0, work_dir=out / "w"
            )
            (out / "a.ntc").write_bytes(b"fake")
            backend.decompress_to_images(ntc_path=out / "a.ntc", output_dir=out / "d", work_dir=out / "w")
        return calls

    def test_default_is_vulkan_regardless_of_path(self) -> None:
        for name in ("ntc-cli-vk.exe", "ntc-cli.exe"):
            calls = self._commands(name, "vulkan")
            self.assertTrue(calls)
            for cmd in calls:
                if "--describe" in cmd:
                    continue
                self.assertIn("--vk", cmd)
                self.assertNotIn("--dx12", cmd)

    def test_dx12_only_when_requested(self) -> None:
        calls = self._commands("ntc-cli-vk.exe", "dx12")
        for cmd in calls:
            if "--describe" in cmd:
                continue
            self.assertIn("--dx12", cmd)
            self.assertNotIn("--vk", cmd)


class MissingDecompressorTests(unittest.TestCase):
    def test_numeric_vectors_fail_when_tool_missing(self) -> None:
        out = Path(__file__).resolve().parent / "_out_missing_decompressor"
        _wipe_dir(out)
        (out / "data").mkdir(parents=True)
        (out / "data" / "G.ntc").write_bytes(b"not a real payload")
        doc = {
            "format_version": 1,
            "kind": "ntc",
            "packaging_test_only": False,
            "source_textures": [],
            "groups": [
                {
                    "name": "G",
                    "package_file": "data/G.ntc",
                    "textures": [{"path": "G/G_BaseColor.png", "role": "BaseColor"}],
                    "compression": {"is_real_compression": True, "graphics_api": "vulkan"},
                }
            ],
            "test_vectors": [
                {
                    "name": "decompressed:G:G/G_BaseColor.png:0,0",
                    "kind": "decompressed_texel",
                    "group": "G",
                    "package_file": "data/G.ntc",
                    "texture": "G/G_BaseColor.png",
                    "texture_role": "BaseColor",
                    "mip": 0,
                    "x": 0,
                    "y": 0,
                    "width": 2,
                    "height": 2,
                    "channels": ["R", "G", "B"],
                    "expected": [1, 2, 3],
                    "atol": 2,
                    "rtol": 0,
                }
            ],
        }
        (out / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        with mock.patch.dict(os.environ, {"NTC_CLI": ""}, clear=False):
            passed, failed, messages = check_package(
                out, None, ntc_cli=str(out / "definitely-missing-ntc-cli.exe")
            )
        self.assertGreater(failed, 0, msg="\n".join(messages))
        self.assertTrue(any("ntc-cli unavailable" in m for m in messages), msg="\n".join(messages))

    def test_real_package_without_numeric_vectors_fails(self) -> None:
        out = Path(__file__).resolve().parent / "_out_no_numeric"
        _wipe_dir(out)
        (out / "data").mkdir(parents=True)
        (out / "data" / "G.ntc").write_bytes(b"not a real payload")
        doc = {
            "format_version": 1,
            "kind": "ntc",
            "packaging_test_only": False,
            "source_textures": [],
            "groups": [
                {
                    "name": "G",
                    "package_file": "data/G.ntc",
                    "textures": [],
                    "compression": {"is_real_compression": True},
                }
            ],
            "test_vectors": [],
        }
        (out / "manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        passed, failed, messages = check_package(out, None)
        self.assertGreater(failed, 0)
        self.assertTrue(any("no decompressed_texel" in m for m in messages), msg="\n".join(messages))


if __name__ == "__main__":
    unittest.main()
