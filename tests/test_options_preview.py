"""Tests for compress options and Vulkan preview host wiring (no GPU window required)."""

from __future__ import annotations

import argparse
import unittest
from pathlib import Path

from ntc_trainer.options import (
    CompressOptions,
    OptionError,
    add_compress_arguments,
    compress_options_from_args,
)
from ntc_trainer.preview_host import PreviewHostError, build_preview_vk_command, find_preview_vk
from ntc_trainer.preview_ui import (
    compute_residual_rgb,
    mean_mse_loss,
    parse_training_progress,
    psnr_to_loss,
    update_metrics_from_psnr,
    PreviewMetrics,
)


class CompressOptionsTests(unittest.TestCase):
    def test_defaults_omit_optional_flags(self) -> None:
        opts = CompressOptions()
        self.assertEqual(opts.to_cli_args(), [])

    def test_emits_k_pixels_and_steps(self) -> None:
        opts = CompressOptions(k_pixels_per_batch=2048, training_steps=1000, num_features=16)
        args = opts.to_cli_args()
        self.assertIn("--kPixelsPerBatch=2048", args)
        self.assertIn("--trainingSteps=1000", args)
        self.assertIn("--numFeatures=16", args)

    def test_rejects_non_positive_batch(self) -> None:
        with self.assertRaises(OptionError):
            CompressOptions(k_pixels_per_batch=0).validate()

    def test_rejects_huge_batch(self) -> None:
        with self.assertRaises(OptionError):
            CompressOptions(k_pixels_per_batch=5_000_000).validate()

    def test_argparse_roundtrip(self) -> None:
        p = argparse.ArgumentParser()
        add_compress_arguments(p)
        ns = p.parse_args(["--k-pixels-per-batch", "512", "--training-steps", "128"])
        opts = compress_options_from_args(ns)
        self.assertEqual(opts.k_pixels_per_batch, 512)
        self.assertEqual(opts.training_steps, 128)


class PreviewHostCommandTests(unittest.TestCase):
    def test_requires_vulkan(self) -> None:
        with self.assertRaises(PreviewHostError):
            build_preview_vk_command(
                exe=Path("ntc-trainer-preview-vk.exe"),
                material_path=Path("Manifest.json"),
                ntc_path=Path("a.ntc"),
                graphics_api="dx12",
            )

    def test_builds_vk_command(self) -> None:
        cmd = build_preview_vk_command(
            exe=Path("ntc-trainer-preview-vk.exe"),
            material_path=Path("work") / "Manifest.json",
            ntc_path=Path("pkg") / "data" / "g.ntc",
            graphics_api="vulkan",
            adapter=0,
        )
        self.assertEqual(cmd[0], str(Path("ntc-trainer-preview-vk.exe").resolve()))
        self.assertIn("--vk", cmd)
        self.assertIn("--ntc", cmd)
        self.assertIn("--adapter", cmd)
        self.assertIn("0", cmd)

    def test_finds_in_repo_presenter(self) -> None:
        found = find_preview_vk(None)
        self.assertIsNotNone(found)
        assert found is not None
        self.assertTrue(found.is_file())
        self.assertIn("ntc-trainer-preview-vk", found.name.lower())
        self.assertNotEqual(found.name.lower(), "ntc-preview-vk.exe")


class ProgressParseTests(unittest.TestCase):
    def test_parse_psnr_line(self) -> None:
        line = "Training: 64 steps, 0.0542 ms/step, intermediate PSNR: 41.25 dB"
        got = parse_training_progress(line)
        self.assertEqual(got, (64, 41.25))

    def test_parse_inf(self) -> None:
        line = "Training: 8 steps, 0.0684 ms/step, intermediate PSNR: inf dB"
        got = parse_training_progress(line)
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got[0], 8)
        self.assertEqual(got[1], float("inf"))

    def test_metrics_track_min_loss(self) -> None:
        m = PreviewMetrics()
        update_metrics_from_psnr(m, 10, 20.0)
        update_metrics_from_psnr(m, 20, 40.0)
        self.assertEqual(m.step, 20)
        self.assertAlmostEqual(m.min_loss or -1, psnr_to_loss(40.0) or -2)
        self.assertEqual(m.min_loss_step, 20)


class ResidualTests(unittest.TestCase):
    def test_residual_and_mse(self) -> None:
        ref = [[[10, 20, 30], [0, 0, 0]]]
        dec = [[[10, 20, 30], [2, 0, 0]]]
        res = compute_residual_rgb(ref, dec, amp=2.0)
        self.assertEqual(res[0][0], [0, 0, 0])
        self.assertEqual(res[0][1], [4, 0, 0])
        loss = mean_mse_loss(ref, dec)
        self.assertGreater(loss, 0.0)


if __name__ == "__main__":
    unittest.main()
