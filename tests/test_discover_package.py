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


def _manifest_absolute_hits(package_dir: Path) -> list[str]:
    import re

    from ntc_trainer.paths import find_absolute_paths

    text = (package_dir / "manifest.json").read_text(encoding="utf-8")
    doc = json.loads(text)
    hits = [f"{where}={value}" for where, value in find_absolute_paths(doc)]
    # Also scan the raw text for drive letters and UNC prefixes.
    for m in re.finditer(r"[A-Za-z]:(?:\\\\|/)", text):
        hits.append("raw:" + text[max(0, m.start() - 20) : m.end() + 20])
    return hits


def _external_ntc_cli() -> str | None:
    import os
    import shutil

    env = os.environ.get("NTC_CLI")
    if env and Path(env).is_file():
        return env
    return shutil.which("ntc-cli") or shutil.which("ntc-cli.exe")


class ManifestPathTests(unittest.TestCase):
    def test_detector(self) -> None:
        from ntc_trainer.paths import looks_absolute, portable_command

        self.assertTrue(looks_absolute("Q:" + chr(92) + "mods" + chr(92) + "a.png"))
        self.assertTrue(looks_absolute("--loadManifest=Q:/mods/a.json"))
        self.assertTrue(looks_absolute(chr(92) * 2 + "server" + chr(92) + "share"))
        self.assertTrue(looks_absolute("/srv/mods/a.png"))
        self.assertFalse(looks_absolute("SomeMat/SomeMat_BaseColor.png"))
        self.assertFalse(looks_absolute("--bitsPerPixel=5.0"))
        self.assertFalse(looks_absolute("data/SomeMat.ntc"))
        root = Path(__file__).resolve().parent / "_out_portable_root"
        cmd = [str(root / "tools" / "ntc-cli.exe"), "--loadManifest=" + str(root / "_work" / "G.manifest.json"), "--vk"]
        self.assertEqual(
            portable_command(cmd, root),
            ["ntc-cli", "--loadManifest=_work/G.manifest.json", "--vk"],
        )

    def test_packaging_manifest_has_no_absolute_paths(self) -> None:
        fix = Path(__file__).resolve().parent / "fixtures" / "synthetic_mod"
        out = Path(__file__).resolve().parent / "_out_paths_packaging"
        _wipe_dir(out)
        rc = cli_main(["--mod-dir", str(fix.resolve()), "--out-dir", str(out.resolve()), "--packaging-test-only"])
        self.assertEqual(rc, 0)
        self.assertEqual(_manifest_absolute_hits(out), [])
        doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("mod_dir", doc)

    def test_real_manifest_has_no_absolute_paths(self) -> None:
        exe = _external_ntc_cli()
        if not exe:
            self.skipTest("external ntc-cli not available (set NTC_CLI)")
        fix = Path(__file__).resolve().parent / "fixtures" / "synthetic_mod64"
        out = Path(__file__).resolve().parent / "_out_paths_real"
        _wipe_dir(out)
        rc = cli_main(["--mod-dir", str(fix.resolve()), "--out-dir", str(out.resolve()), "--ntc-cli", exe])
        self.assertEqual(rc, 0)
        self.assertEqual(_manifest_absolute_hits(out), [])
        doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertNotIn("mod_dir", doc)
        cmd = doc["groups"][0]["compression"]["backend_command"]
        self.assertEqual(cmd[0], "ntc-cli")
        self.assertIn("--loadManifest=_work/SomeMat.manifest.json", cmd)
        self.assertIn("--saveCompressed=data/SomeMat.ntc", cmd)
        passed, failed, messages = check_package(out, fix, ntc_cli=exe)
        self.assertEqual(failed, 0, msg="\n".join(messages))


class SameRoleMatchingTests(unittest.TestCase):
    def _refs(self, rels: list[str]):
        from ntc_trainer.discover import TextureRef

        return [TextureRef(Path(r), r, "BaseColor", "srgb", "0" * 64, "g") for r in rels]

    def test_names_use_stem_not_role(self) -> None:
        from ntc_trainer.discover import assign_ntc_texture_names

        names = assign_ntc_texture_names(
            self._refs(["SomeMat/SomeMat_BaseColor.png", "SomeMat/SomeMat_Albedo.png", "SomeMat/SomeMat_Normal.png"])
        )
        self.assertEqual(
            names,
            {
                "SomeMat/SomeMat_BaseColor.png": "SomeMat_BaseColor",
                "SomeMat/SomeMat_Albedo.png": "SomeMat_Albedo",
                "SomeMat/SomeMat_Normal.png": "SomeMat_Normal",
            },
        )

    def test_duplicate_stems_use_relative_path(self) -> None:
        from ntc_trainer.discover import assign_ntc_texture_names

        names = assign_ntc_texture_names(self._refs(["A/Wood_BaseColor.png", "B/Wood_BaseColor.png"]))
        self.assertEqual(names["A/Wood_BaseColor.png"], "A__Wood_BaseColor")
        self.assertEqual(names["B/Wood_BaseColor.png"], "B__Wood_BaseColor")

    def test_same_role_maps_uniquely(self) -> None:
        from ntc_trainer.vectors import map_decompressed_images

        textures = [
            {"path": "SomeMat/SomeMat_BaseColor.png", "role": "BaseColor", "ntc_texture_name": "SomeMat_BaseColor"},
            {"path": "SomeMat/SomeMat_Albedo.png", "role": "BaseColor", "ntc_texture_name": "SomeMat_Albedo"},
        ]
        images = [Path("d/SomeMat_Albedo.bmp"), Path("d/SomeMat_BaseColor.bmp")]
        m = map_decompressed_images(images, textures)
        self.assertEqual(m["SomeMat/SomeMat_BaseColor.png"].name, "SomeMat_BaseColor.bmp")
        self.assertEqual(m["SomeMat/SomeMat_Albedo.png"].name, "SomeMat_Albedo.bmp")

    def test_same_role_without_distinct_names_fails(self) -> None:
        from ntc_trainer.vectors import ImageMatchError, map_decompressed_images

        # Older role-named output: one image called BaseColor for two BaseColor textures.
        textures = [
            {"path": "SomeMat/SomeMat_BaseColor.png", "role": "BaseColor"},
            {"path": "SomeMat/SomeMat_Albedo.png", "role": "BaseColor"},
        ]
        with self.assertRaises(ImageMatchError):
            map_decompressed_images([Path("d/BaseColor.bmp")], textures)
        # Two textures must never share one image.
        textures2 = [
            {"path": "SomeMat/SomeMat_BaseColor.png", "role": "BaseColor", "ntc_texture_name": "BaseColor"},
            {"path": "SomeMat/SomeMat_Albedo.png", "role": "BaseColor", "ntc_texture_name": "BaseColor"},
        ]
        with self.assertRaises(ImageMatchError):
            map_decompressed_images([Path("d/BaseColor.bmp")], textures2)

    def test_real_same_role_group(self) -> None:
        exe = _external_ntc_cli()
        if not exe:
            self.skipTest("external ntc-cli not available (set NTC_CLI)")
        base = Path(__file__).resolve().parent / "_out_same_role"
        _wipe_dir(base)
        mod = base / "mod" / "SomeMat"
        src64 = Path(__file__).resolve().parent / "fixtures" / "synthetic_mod64" / "SomeMat"
        mod.mkdir(parents=True)
        (mod / "SomeMat_BaseColor.png").write_bytes((src64 / "SomeMat_BaseColor.png").read_bytes())
        (mod / "SomeMat_Normal.png").write_bytes((src64 / "SomeMat_Normal.png").read_bytes())
        # Second BaseColor-role texture with a different constant color.
        _png_rgb(mod / "SomeMat_Albedo.png", 64, 64, (20, 220, 60))
        out = base / "pkg"
        rc = cli_main(["--mod-dir", str((base / "mod").resolve()), "--out-dir", str(out.resolve()), "--ntc-cli", exe])
        self.assertEqual(rc, 0)
        doc = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        names = {t["path"]: t["ntc_texture_name"] for t in doc["groups"][0]["textures"]}
        self.assertEqual(names["SomeMat/SomeMat_Albedo.png"], "SomeMat_Albedo")
        self.assertEqual(names["SomeMat/SomeMat_BaseColor.png"], "SomeMat_BaseColor")
        roles = [t["role"] for t in doc["groups"][0]["textures"]]
        self.assertEqual(roles.count("BaseColor"), 2)
        by_tex: dict[str, list[dict]] = {}
        for v in doc["test_vectors"]:
            if v.get("kind") == "decompressed_texel":
                by_tex.setdefault(v["texture"], []).append(v)
        self.assertEqual(by_tex["SomeMat/SomeMat_BaseColor.png"][0]["decompressed_image"], "SomeMat_BaseColor.bmp")
        self.assertEqual(by_tex["SomeMat/SomeMat_Albedo.png"][0]["decompressed_image"], "SomeMat_Albedo.bmp")
        # The two same-role textures must carry their own colors, not the same image.
        base_rgb = by_tex["SomeMat/SomeMat_BaseColor.png"][0]["expected"]
        alb_rgb = by_tex["SomeMat/SomeMat_Albedo.png"][0]["expected"]
        self.assertLessEqual(abs(base_rgb[0] - 200), 3)
        self.assertLessEqual(abs(alb_rgb[1] - 220), 3)
        self.assertNotEqual(base_rgb, alb_rgb)
        self.assertEqual(_manifest_absolute_hits(out), [])
        passed, failed, messages = check_package(out, base / "mod", ntc_cli=exe)
        self.assertEqual(failed, 0, msg="\n".join(messages))



class SkyrimRoleAndDdsTests(unittest.TestCase):
    def test_skyrim_short_suffixes(self) -> None:
        from ntc_trainer.discover import role_and_prefix

        cases = [
            ("AppleAle_B", "BaseColor", "AppleAle"),
            ("AppleAle_N", "Normal", "AppleAle"),
            ("AppleAle_EM", "Emissive", "AppleAle"),
            ("FireSaltsCocktail_G", "Gloss", "FireSaltsCocktail"),
            ("XelzazBugMusk_Low_BugMusk_BaseColor", "BaseColor", "XelzazBugMusk_Low_BugMusk"),
            ("XelzazBugMusk_Low_BugMusk_Metallic", "Metallic", "XelzazBugMusk_Low_BugMusk"),
            ("XelzazBugMusk_Low_BugMusk_Normal", "Normal", "XelzazBugMusk_Low_BugMusk"),
            ("RooviStand_Roovi_BaseColorDiffuse", "BaseColor", "RooviStand_Roovi"),
            ("RooviStand_Roovi_NormalCombined", "Normal", "RooviStand_Roovi"),
            ("RooviStand_Roovi_Metallic_e", "Metallic", "RooviStand_Roovi"),
            ("guar_n", "Normal", "guar"),
            ("cuirass2_b_n", "Normal", "cuirass2_b"),
            ("torch_d", "BaseColor", "torch"),
            ("torch_n", "Normal", "torch"),
            ("ore_iron_e", "Emissive", "ore_iron"),
            ("banner", "BaseColor", "banner"),
        ]
        for stem, role, prefix in cases:
            got_role, got_prefix = role_and_prefix(stem)
            self.assertEqual(got_role, role, msg=stem)
            self.assertEqual(got_prefix, prefix, msg=stem)

    def test_short_suffix_does_not_misclassify_plain_names(self) -> None:
        from ntc_trainer.discover import role_and_prefix

        # Unsuffixed Skyrim diffuse maps default to BaseColor.
        for stem in ("banner", "1", "guar4-bandedguarcharger", "dlc2banner03bbb", "head", "robe"):
            role, prefix = role_and_prefix(stem)
            self.assertEqual(role, "BaseColor", msg=stem)
            self.assertEqual(prefix, stem, msg=stem)
        # Single-letter short roles still require separator.
        self.assertEqual(role_and_prefix("textureB")[0], "BaseColor")
        self.assertEqual(role_and_prefix("textureN")[0], "BaseColor")

    def test_discover_dds_and_skyrim_grouping(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_skyrim_dds_mod"
        _wipe_dir(root)
        food = root / "textures" / "food"
        food.mkdir(parents=True)

        def write_dds(path: Path, rgb: tuple[int, int, int]) -> None:
            im = Image.new("RGBA", (8, 8), (*rgb, 255))
            path.parent.mkdir(parents=True, exist_ok=True)
            im.save(path, format="DDS")

        write_dds(food / "AppleAle_B.dds", (200, 40, 40))
        write_dds(food / "AppleAle_N.dds", (128, 128, 255))
        write_dds(food / "AppleAle_EM.dds", (10, 10, 10))
        write_dds(food / "Propylon_G.dds", (90, 90, 90))
        write_dds(food / "Propylon_B.dds", (20, 20, 20))
        # Plain name must stay Unknown and not join the AppleAle group by mistake.
        write_dds(food / "banner.dds", (1, 2, 3))

        groups = {g.name: g for g in discover_groups(root)}
        self.assertIn("textures_food_AppleAle", groups)
        apple = groups["textures_food_AppleAle"]
        roles = sorted(t.role for t in apple.textures)
        self.assertEqual(roles, ["BaseColor", "Emissive", "Normal"])
        self.assertIn("textures_food_Propylon", groups)
        prop = groups["textures_food_Propylon"]
        self.assertEqual(sorted(t.role for t in prop.textures), ["BaseColor", "Gloss"])
        self.assertIn("textures_food_banner", groups)
        self.assertEqual(groups["textures_food_banner"].textures[0].role, "BaseColor")

    def test_convert_dds_to_png_for_backend(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        from ntc_trainer.convert import materialize_group_for_backend
        from ntc_trainer.discover import TextureGroup, TextureRef

        root = Path(__file__).resolve().parent / "_out_convert_dds"
        _wipe_dir(root)
        src = root / "mod" / "Mat_B.dds"
        src.parent.mkdir(parents=True)
        Image.new("RGBA", (8, 8), (200, 40, 40, 255)).save(src, format="DDS")
        group = TextureGroup(
            name="Mat",
            textures=[
                TextureRef(src, "Mat_B.dds", "BaseColor", "srgb", "0" * 64, "Mat"),
            ],
        )
        prepared = materialize_group_for_backend(group, root / "work")
        self.assertEqual(prepared.textures[0].relative, "Mat_B.dds")
        self.assertEqual(prepared.textures[0].path.suffix.lower(), ".png")
        self.assertTrue(prepared.textures[0].path.is_file())
        im = Image.open(prepared.textures[0].path)
        im.load()
        self.assertEqual(im.size, (8, 8))

    def test_convert_fails_clearly_without_pillow(self) -> None:
        from ntc_trainer.convert import ConversionError, convert_texture_to_png

        root = Path(__file__).resolve().parent / "_out_convert_no_pil"
        _wipe_dir(root)
        src = root / "a.dds"
        src.parent.mkdir(parents=True)
        src.write_bytes(b"not a real dds")
        with mock.patch.dict(sys.modules, {"PIL": None, "PIL.Image": None}):
            # Force ImportError path inside convert by shadowing the import.
            import builtins

            real_import = builtins.__import__

            def fake_import(name, *args, **kwargs):
                if name == "PIL" or name.startswith("PIL."):
                    raise ImportError("mocked missing pillow")
                return real_import(name, *args, **kwargs)

            with mock.patch("builtins.__import__", side_effect=fake_import):
                with self.assertRaises(ConversionError) as ctx:
                    convert_texture_to_png(src, root / "a.png")
        self.assertIn("Pillow", str(ctx.exception))
        self.assertIn("Refusing", str(ctx.exception))




class SupportedRegroupTests(unittest.TestCase):
    def _dds(self, path: Path, size: tuple[int, int], rgb: tuple[int, int, int]) -> None:
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGBA", size, (*rgb, 255)).save(path, format="DDS")

    def test_trailing_b_before_normal_joins_matching_diffuse(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_cuirass_group"
        _wipe_dir(root)
        mount = root / "mount"
        self._dds(mount / "cuirass2.dds", (16, 16), (23, 18, 16))
        self._dds(mount / "cuirass2_b_n.dds", (16, 16), (130, 128, 252))
        groups = {g.name: g for g in discover_groups(root)}
        joined = [g for g in groups.values() if any(t.relative.endswith("cuirass2.dds") for t in g.textures)]
        self.assertEqual(len(joined), 1)
        names = sorted(Path(t.relative).name for t in joined[0].textures)
        self.assertEqual(names, ["cuirass2.dds", "cuirass2_b_n.dds"])
        roles = sorted(t.role for t in joined[0].textures)
        self.assertEqual(roles, ["BaseColor", "Normal"])
        self.assertFalse(any(g.name.endswith("cuirass2_b") for g in groups.values()))

    def test_b_before_normal_stays_when_b_diffuse_exists(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_cuirass_keep_b"
        _wipe_dir(root)
        mount = root / "mount"
        self._dds(mount / "cuirass2.dds", (16, 16), (23, 18, 16))
        self._dds(mount / "cuirass2_b.dds", (16, 16), (40, 40, 40))
        self._dds(mount / "cuirass2_b_n.dds", (16, 16), (130, 128, 252))
        groups = list(discover_groups(root))
        by_file = {}
        for g in groups:
            for tex in g.textures:
                by_file[Path(tex.relative).name] = g.name
        # cuirass2_b.dds is a BaseColor of prefix cuirass2, so the normal joins that group.
        self.assertEqual(by_file["cuirass2.dds"], by_file["cuirass2_b.dds"])
        self.assertEqual(by_file["cuirass2.dds"], by_file["cuirass2_b_n.dds"])

    def test_folder_pair_diffuse_and_normal_same_size(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_guar_pair"
        _wipe_dir(root)
        guar = root / "Guar"
        self._dds(guar / "guar4-bandedguarcharger.dds", (16, 16), (22, 17, 13))
        self._dds(guar / "guar_n.dds", (16, 16), (128, 128, 254))
        groups = discover_groups(root)
        self.assertEqual(len(groups), 1)
        names = sorted(Path(t.relative).name for t in groups[0].textures)
        self.assertEqual(names, ["guar4-bandedguarcharger.dds", "guar_n.dds"])

    def test_folder_pair_different_size_stays_split(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_hood_split"
        _wipe_dir(root)
        hood = root / "hood"
        self._dds(hood / "xelhood_variant1.dds", (32, 32), (39, 34, 29))
        self._dds(hood / "xelhood_n.dds", (16, 16), (112, 122, 218))
        groups = discover_groups(root)
        self.assertEqual(len(groups), 2)

    def test_shared_folder_does_not_merge_unrelated_maps(self) -> None:
        try:
            from PIL import Image  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        root = Path(__file__).resolve().parent / "_out_shared_folder"
        _wipe_dir(root)
        folder = root / "mount"
        self._dds(folder / "head.dds", (16, 16), (10, 10, 10))
        self._dds(folder / "head_n.dds", (16, 16), (128, 128, 255))
        self._dds(folder / "robe.dds", (16, 16), (20, 20, 20))
        self._dds(folder / "robe_n.dds", (16, 16), (128, 128, 255))
        groups = {g.name: sorted(Path(t.relative).name for t in g.textures) for g in discover_groups(root)}
        self.assertEqual(len(groups), 2)
        self.assertIn(["head.dds", "head_n.dds"], list(groups.values()))
        self.assertIn(["robe.dds", "robe_n.dds"], list(groups.values()))


class Bc5ConversionTests(unittest.TestCase):
    def test_synthetic_bc5_dds_converts_to_png(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        from ntc_trainer.convert import ConversionError, convert_texture_to_png

        root = Path(__file__).resolve().parent / "_out_bc5"
        _wipe_dir(root)
        src = root / "normal_bc5.dds"
        # Minimal BC5 (ATI2) DDS: one 4x4 block, two BC4 channels.
        # Each BC4 block: endpoint0, endpoint1, 16x3-bit indices.
        block = bytes([200, 10]) + bytes([0x00] * 6) + bytes([40, 220]) + bytes([0x00] * 6)
        header = bytearray(124)
        struct.pack_into("<I", header, 0, 124)
        struct.pack_into("<I", header, 4, 0x1 | 0x2 | 0x4 | 0x1000 | 0x80000)
        struct.pack_into("<I", header, 8, 4)
        struct.pack_into("<I", header, 12, 4)
        struct.pack_into("<I", header, 16, 16)
        struct.pack_into("<I", header, 72, 32)
        struct.pack_into("<I", header, 76, 0x4)  # DDPF_FOURCC
        header[80:84] = b"ATI2"
        struct.pack_into("<I", header, 104, 0x1000)
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_bytes(b"DDS " + bytes(header) + block)
        dst = root / "normal_bc5.png"
        try:
            convert_texture_to_png(src, dst)
        except ConversionError as e:
            self.fail(f"BC5 conversion failed: {e}")
        im = Image.open(dst)
        im.load()
        self.assertEqual(im.size, (4, 4))
        self.assertTrue(dst.is_file() and dst.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
