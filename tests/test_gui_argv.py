"""Tests for GUI argv builders and directory guards (no window required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ntc_trainer.gui import (
    DEFAULT_BITS_PER_PIXEL,
    DEFAULT_K_PIXELS_PER_BATCH,
    GuiError,
    GuiFormValues,
    build_pack_argv,
    build_preview_argv,
    ensure_out_not_in_mod,
)


def _values(**kwargs: object) -> GuiFormValues:
    base = dict(
        mod_dir="",
        out_dir="",
        package_dir="",
        bits_per_pixel=str(DEFAULT_BITS_PER_PIXEL),
        k_pixels_per_batch=str(DEFAULT_K_PIXELS_PER_BATCH),
        training_steps="",
        steps_per_iteration="",
        grid_size_scale="",
        num_features="",
        grid_learning_rate="",
        network_learning_rate="",
        adapter="",
        graphics_api="vulkan",
        ntc_cli="",
        open_preview_after_pack=False,
    )
    base.update(kwargs)
    return GuiFormValues(**base)  # type: ignore[arg-type]


class GuiArgvTests(unittest.TestCase):
    def test_pack_argv_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mod = Path(td) / "mod"
            out = Path(td) / "out"
            mod.mkdir()
            vals = _values(mod_dir=str(mod), out_dir=str(out))
            argv = build_pack_argv(vals)
            self.assertIn("--mod-dir", argv)
            self.assertIn("--out-dir", argv)
            self.assertIn("--bits-per-pixel", argv)
            self.assertIn("5.0", argv)
            self.assertIn("--k-pixels-per-batch", argv)
            self.assertIn("64", argv)
            self.assertIn("--graphics-api", argv)
            self.assertIn("vulkan", argv)
            self.assertNotIn("--preview", argv)

    def test_pack_refuses_out_inside_mod(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mod = Path(td) / "mod"
            mod.mkdir()
            nested = mod / "out"
            nested.mkdir()
            with self.assertRaises(GuiError):
                build_pack_argv(_values(mod_dir=str(mod), out_dir=str(nested)))

    def test_ensure_out_not_in_mod_same(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "mod"
            d.mkdir()
            with self.assertRaises(GuiError):
                ensure_out_not_in_mod(d, d)

    def test_preview_requires_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            pkg.mkdir()
            with self.assertRaises(GuiError):
                build_preview_argv(_values(package_dir=str(pkg)))
            (pkg / "manifest.json").write_text("{}", encoding="utf-8")
            argv = build_preview_argv(
                _values(package_dir=str(pkg), k_pixels_per_batch="32", open_preview_after_pack=False)
            )
            self.assertIn("--package", argv)
            self.assertIn("--k-pixels-per-batch", argv)
            self.assertIn("32", argv)


if __name__ == "__main__":
    unittest.main()
