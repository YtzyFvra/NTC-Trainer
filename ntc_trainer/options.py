"""Compression / training options forwarded to an external ntc-cli.

These knobs exist so callers can limit work per step (and therefore video memory
pressure on the GPU path) without editing backend code. Values are validated
here; invalid input fails with a clear error instead of crashing inside ntc-cli.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any


class OptionError(ValueError):
    """Raised when a user-facing training/compression option is invalid."""


@dataclass(frozen=True)
class CompressOptions:
    """Optional ntc-cli compress controls. None means "omit; use ntc-cli default"."""

    bits_per_pixel: float = 5.0
    k_pixels_per_batch: int | None = None
    training_steps: int | None = None
    steps_per_iteration: int | None = None
    grid_size_scale: int | None = None
    num_features: int | None = None
    grid_learning_rate: float | None = None
    network_learning_rate: float | None = None
    adapter: int | None = None

    def validate(self) -> None:
        if not (0.1 <= float(self.bits_per_pixel) <= 40.0):
            raise OptionError(
                f"--bits-per-pixel must be in [0.1, 40], got {self.bits_per_pixel!r}"
            )
        _positive_int("k-pixels-per-batch", self.k_pixels_per_batch, maximum=1_000_000)
        _positive_int("training-steps", self.training_steps, maximum=10_000_000)
        _positive_int("steps-per-iteration", self.steps_per_iteration, maximum=1_000_000)
        _positive_int("grid-size-scale", self.grid_size_scale, maximum=64)
        _positive_int("num-features", self.num_features, maximum=256)
        _positive_float("grid-learning-rate", self.grid_learning_rate, maximum=1.0)
        _positive_float("network-learning-rate", self.network_learning_rate, maximum=1.0)
        if self.adapter is not None and int(self.adapter) < 0:
            raise OptionError(f"--adapter must be >= 0, got {self.adapter!r}")

    def to_cli_args(self) -> list[str]:
        """Build ntc-cli flags. bitsPerPixel is always included by the backend."""
        self.validate()
        args: list[str] = []
        if self.k_pixels_per_batch is not None:
            args.append(f"--kPixelsPerBatch={int(self.k_pixels_per_batch)}")
        if self.training_steps is not None:
            args.append(f"--trainingSteps={int(self.training_steps)}")
        if self.steps_per_iteration is not None:
            args.append(f"--stepsPerIteration={int(self.steps_per_iteration)}")
        if self.grid_size_scale is not None:
            args.append(f"--gridSizeScale={int(self.grid_size_scale)}")
        if self.num_features is not None:
            args.append(f"--numFeatures={int(self.num_features)}")
        if self.grid_learning_rate is not None:
            args.append(f"--gridLearningRate={float(self.grid_learning_rate)}")
        if self.network_learning_rate is not None:
            args.append(f"--networkLearningRate={float(self.network_learning_rate)}")
        if self.adapter is not None:
            args.append(f"--adapter={int(self.adapter)}")
        return args

    def as_public_dict(self) -> dict[str, Any]:
        return {
            "bits_per_pixel": float(self.bits_per_pixel),
            "k_pixels_per_batch": self.k_pixels_per_batch,
            "training_steps": self.training_steps,
            "steps_per_iteration": self.steps_per_iteration,
            "grid_size_scale": self.grid_size_scale,
            "num_features": self.num_features,
            "grid_learning_rate": self.grid_learning_rate,
            "network_learning_rate": self.network_learning_rate,
            "adapter": self.adapter,
            "batch_note": (
                "kPixelsPerBatch is kilopixels processed per training step on the "
                "GPU path used by ntc-cli (Vulkan/CUDA). Larger values use more "
                "video memory; reduce this if compression runs out of VRAM."
            ),
        }


def _positive_int(name: str, value: int | None, *, maximum: int) -> None:
    if value is None:
        return
    try:
        iv = int(value)
    except (TypeError, ValueError) as e:
        raise OptionError(f"--{name} must be an integer, got {value!r}") from e
    if iv <= 0:
        raise OptionError(f"--{name} must be > 0, got {value!r}")
    if iv > maximum:
        raise OptionError(
            f"--{name}={iv} is unreasonably large (max {maximum}); "
            "refusing to start a run that is likely to exhaust memory or hang"
        )


def _positive_float(name: str, value: float | None, *, maximum: float) -> None:
    if value is None:
        return
    try:
        fv = float(value)
    except (TypeError, ValueError) as e:
        raise OptionError(f"--{name} must be a number, got {value!r}") from e
    if not (0.0 < fv <= maximum):
        raise OptionError(f"--{name} must be in (0, {maximum}], got {value!r}")


def add_compress_arguments(parser: argparse.ArgumentParser) -> None:
    """Register shared compress/training flags on a pack or preview parser."""
    parser.add_argument(
        "--bits-per-pixel",
        type=float,
        default=5.0,
        help="Target bpp for ntc-cli (default 5)",
    )
    parser.add_argument(
        "--k-pixels-per-batch",
        type=int,
        default=None,
        help=(
            "Forwarded as ntc-cli --kPixelsPerBatch: kilopixels per training step "
            "on the GPU path (controls VRAM use). Omit to use the ntc-cli default."
        ),
    )
    parser.add_argument(
        "--training-steps",
        type=int,
        default=None,
        help="Forwarded as ntc-cli --trainingSteps. Omit to use the ntc-cli default.",
    )
    parser.add_argument(
        "--steps-per-iteration",
        type=int,
        default=None,
        help="Forwarded as ntc-cli --stepsPerIteration (progress report interval).",
    )
    parser.add_argument(
        "--grid-size-scale",
        type=int,
        default=None,
        help="Forwarded as ntc-cli --gridSizeScale (omit for automatic latent search).",
    )
    parser.add_argument(
        "--num-features",
        type=int,
        default=None,
        help="Forwarded as ntc-cli --numFeatures (omit for automatic latent search).",
    )
    parser.add_argument(
        "--grid-learning-rate",
        type=float,
        default=None,
        help="Forwarded as ntc-cli --gridLearningRate.",
    )
    parser.add_argument(
        "--network-learning-rate",
        type=float,
        default=None,
        help="Forwarded as ntc-cli --networkLearningRate.",
    )
    parser.add_argument(
        "--adapter",
        type=int,
        default=None,
        help="Forwarded as ntc-cli --adapter (graphics adapter index).",
    )


def compress_options_from_args(args: argparse.Namespace) -> CompressOptions:
    opts = CompressOptions(
        bits_per_pixel=float(getattr(args, "bits_per_pixel", 5.0)),
        k_pixels_per_batch=getattr(args, "k_pixels_per_batch", None),
        training_steps=getattr(args, "training_steps", None),
        steps_per_iteration=getattr(args, "steps_per_iteration", None),
        grid_size_scale=getattr(args, "grid_size_scale", None),
        num_features=getattr(args, "num_features", None),
        grid_learning_rate=getattr(args, "grid_learning_rate", None),
        network_learning_rate=getattr(args, "network_learning_rate", None),
        adapter=getattr(args, "adapter", None),
    )
    opts.validate()
    return opts
