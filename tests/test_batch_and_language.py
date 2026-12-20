"""Tests for default Chinese UI and batch mod traversal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ntc_trainer.gui import (
    DEFAULT_LANGUAGE,
    GuiFormValues,
    BatchModJob,
    build_batch_jobs,
    build_pack_argv,
    is_single_mod_directory,
    list_batch_mod_dirs,
    normalize_language,
    run_batch_jobs,
    sanitize_mod_dirname,
)


def _values(**kwargs: object) -> GuiFormValues:
    base = dict(
        mod_dir="",
        out_dir="",
        package_dir="",
        bits_per_pixel="5.0",
        k_pixels_per_batch="64",
        training_steps="32",
        steps_per_iteration="",
        grid_size_scale="",
        num_features="",
        grid_learning_rate="",
        network_learning_rate="",
        adapter="",
        graphics_api="vulkan",
        ntc_cli="",
        open_preview_after_pack=False,
        language=DEFAULT_LANGUAGE,
    )
    base.update(kwargs)
    return GuiFormValues(**base)  # type: ignore[arg-type]


class LanguageDefaultTests(unittest.TestCase):
    def test_default_language_is_en(self) -> None:
        self.assertEqual(DEFAULT_LANGUAGE, "en")
        self.assertEqual(normalize_language(None), "en")
        self.assertEqual(normalize_language(""), "en")
        self.assertEqual(normalize_language("zh"), "zh")


class BatchDetectionTests(unittest.TestCase):
    def test_textures_child_means_single_mod(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "textures").mkdir()
            (root / "textures" / "a.dds").write_bytes(b"x")
            self.assertTrue(is_single_mod_directory(root))
            self.assertEqual(list_batch_mod_dirs(root), [root.resolve()])

    def test_mo2_mods_root_lists_children(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "ModA"
            b = root / "ModB"
            a.mkdir()
            b.mkdir()
            (a / "textures").mkdir()
            (b / "meta.ini").write_text("[General]\n", encoding="utf-8")
            mods = list_batch_mod_dirs(root)
            self.assertEqual([p.name for p in mods], ["ModA", "ModB"])

    def test_single_mod_does_not_treat_textures_as_mods(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mod = Path(td) / "OneMod"
            tex = mod / "textures" / "actors"
            tex.mkdir(parents=True)
            (tex / "x.dds").write_bytes(b"x")
            (mod / "meta.ini").write_text("[General]\n", encoding="utf-8")
            mods = list_batch_mod_dirs(mod)
            self.assertEqual(mods, [mod.resolve()])
            self.assertNotIn(tex, mods)
            self.assertNotIn(tex.parent, mods)


class BatchJobsTests(unittest.TestCase):
    def test_outputs_are_subdirs_and_kpb_passed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mods_root = root / "mods"
            out = root / "out"
            mods_root.mkdir()
            out.mkdir()
            m1 = mods_root / "Alpha"
            m2 = mods_root / "中文模组"
            m1.mkdir()
            m2.mkdir()
            (m1 / "textures").mkdir()
            (m2 / "meta.ini").write_text("[General]\n", encoding="utf-8")
            jobs = build_batch_jobs(
                _values(
                    mod_dir=str(mods_root),
                    out_dir=str(out),
                    k_pixels_per_batch="48",
                    training_steps="16",
                )
            )
            self.assertEqual(len(jobs), 2)
            names = {j.display_name for j in jobs}
            self.assertEqual(names, {"Alpha", "中文模组"})
            for job in jobs:
                self.assertTrue(job.out_dir.resolve().parent.samefile(out))
                self.assertIn("--k-pixels-per-batch", job.argv)
                i = job.argv.index("--k-pixels-per-batch")
                self.assertEqual(job.argv[i + 1], "48")
                self.assertIn("--training-steps", job.argv)
                j = job.argv.index("--training-steps")
                self.assertEqual(job.argv[j + 1], "16")
                self.assertNotIn("--preview", job.argv)
                # never write into the mod
                mod_r = job.mod_dir.resolve()
                out_r = job.out_dir.resolve()
                self.assertNotEqual(out_r, mod_r)
                self.assertFalse(mod_r in out_r.parents or out_r == mod_r)

    def test_failure_does_not_stop_remaining(self) -> None:
        jobs = [
            BatchModJob(mod_dir=Path("a"), out_dir=Path("oa"), display_name="a", argv=["--mod-dir", "a"]),
            BatchModJob(mod_dir=Path("b"), out_dir=Path("ob"), display_name="b", argv=["--mod-dir", "b"]),
            BatchModJob(mod_dir=Path("c"), out_dir=Path("oc"), display_name="c", argv=["--mod-dir", "c"]),
        ]
        codes = {"a": 1, "b": 0, "c": 0}

        def runner(argv: list[str]) -> int:
            name = argv[argv.index("--mod-dir") + 1]
            return codes[name]

        results = run_batch_jobs(jobs, pack_runner=runner, lang="zh")
        self.assertEqual([r.code for r in results], [1, 0, 0])
        self.assertEqual(len(results), 3)

    def test_sanitize(self) -> None:
        self.assertEqual(sanitize_mod_dirname('a:b|c'), "a_b_c")


if __name__ == "__main__":
    unittest.main()
