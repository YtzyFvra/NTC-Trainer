"""Call an externally installed ntc-cli. Do not vendor NVIDIA SDK binaries."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ntc_trainer.backends.base import BackendError, CompressionResult
from ntc_trainer.options import CompressOptions

# Graphics API passed to ntc-cli. Selected explicitly, never guessed from the executable path.
GRAPHICS_APIS = ("vulkan", "dx12")
DEFAULT_GRAPHICS_API = "vulkan"

_GRAPHICS_API_ARGS = {
    "vulkan": ["--vk"],
    "dx12": ["--dx12"],
}


def graphics_api_args(graphics_api: str) -> list[str]:
    try:
        return list(_GRAPHICS_API_ARGS[graphics_api])
    except KeyError:
        raise BackendError(
            f"unknown graphics API {graphics_api!r}; expected one of {', '.join(GRAPHICS_APIS)}"
        ) from None


def _candidate_app_roots() -> list[Path]:
    """Roots next to a frozen GUI/CLI exe or the source checkout."""
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    # ntc_trainer/backends -> repo / release root
    roots.append(Path(__file__).resolve().parent.parent.parent)
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _sidecar_ntc_cli() -> Path | None:
    names = ("ntc-cli.exe", "ntc-cli")
    for root in _candidate_app_roots():
        for name in names:
            for candidate in (
                root / name,
                root / "bin" / name,
            ):
                if candidate.is_file():
                    return candidate
    return None


def find_ntc_cli(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env = os.environ.get("NTC_CLI")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    bundled = _sidecar_ntc_cli()
    if bundled is not None:
        return bundled
    which = shutil.which("ntc-cli") or shutil.which("ntc-cli.exe")
    if which:
        return Path(which)
    return None


def _run(cmd: list[str], work_dir: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        raise BackendError(f"could not start ntc-cli: {e}\ncommand: {' '.join(cmd)}") from e


class NtcCliBackend:
    name = "ntc-cli"

    def __init__(
        self,
        exe: Path | None = None,
        *,
        auto_find: bool = True,
        graphics_api: str = DEFAULT_GRAPHICS_API,
    ):
        """If auto_find is False, do not search the machine when exe is missing."""
        graphics_api_args(graphics_api)
        self.graphics_api = graphics_api
        if exe is not None:
            self.exe = exe if exe.is_file() else None
        elif auto_find:
            self.exe = find_ntc_cli()
        else:
            self.exe = None

    def available(self) -> bool:
        return self.exe is not None and self.exe.is_file()

    def _require(self, action: str) -> Path:
        if not self.available():
            raise BackendError(
                f"ntc-cli backend unavailable for {action}. Install NVIDIA NTC tools separately and set "
                "NTC_CLI to ntc-cli, or pass --ntc-cli. Refusing to write or check fake data."
            )
        assert self.exe is not None
        return self.exe

    def compress_group(
        self,
        *,
        manifest_path: Path,
        output_ntc: Path,
        bits_per_pixel: float,
        work_dir: Path,
        compress_options: CompressOptions | None = None,
    ) -> CompressionResult:
        exe = self._require("compression")
        # ntc-cli runs with cwd=work_dir, so relative paths from the caller would miss.
        manifest_path = manifest_path.resolve()
        output_ntc = output_ntc.resolve()
        work_dir = work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        output_ntc.parent.mkdir(parents=True, exist_ok=True)
        opts = compress_options or CompressOptions(bits_per_pixel=float(bits_per_pixel))
        # Prefer the explicit bits_per_pixel argument for backward compatibility.
        if compress_options is None:
            opts = CompressOptions(bits_per_pixel=float(bits_per_pixel))
        else:
            opts = CompressOptions(
                bits_per_pixel=float(bits_per_pixel),
                k_pixels_per_batch=compress_options.k_pixels_per_batch,
                training_steps=compress_options.training_steps,
                steps_per_iteration=compress_options.steps_per_iteration,
                grid_size_scale=compress_options.grid_size_scale,
                num_features=compress_options.num_features,
                grid_learning_rate=compress_options.grid_learning_rate,
                network_learning_rate=compress_options.network_learning_rate,
                adapter=compress_options.adapter,
            )
        try:
            extra = opts.to_cli_args()
        except Exception as e:
            raise BackendError(f"invalid compress options: {e}") from e
        cmd = [
            str(exe),
            f"--loadManifest={manifest_path}",
            "--compress",
            f"--bitsPerPixel={float(bits_per_pixel)}",
            "--generateMips",
            f"--saveCompressed={output_ntc}",
            *extra,
            *graphics_api_args(self.graphics_api),
        ]
        proc = _run(cmd, work_dir)
        if proc.returncode != 0 or not output_ntc.is_file():
            raise BackendError(
                "ntc-cli compression failed (refusing fake output).\n"
                f"command: {' '.join(cmd)}\n"
                f"exit: {proc.returncode}\n"
                f"stdout:\n{proc.stdout[-4000:]}\n"
                f"stderr:\n{proc.stderr[-4000:]}"
            )
        describe = self._describe(output_ntc, work_dir)
        describe["train_stdout"] = proc.stdout
        return CompressionResult(
            ntc_path=output_ntc,
            backend_name=self.name,
            command=cmd,
            bits_per_pixel=float(bits_per_pixel),
            describe=describe,
            is_real_compression=True,
        )

    def decompress_to_images(
        self,
        *,
        ntc_path: Path,
        output_dir: Path,
        work_dir: Path,
    ) -> tuple[list[str], list[Path]]:
        """Decompress mip 0 of a .ntc into 8-bit BMP files (no BCn re-encoding).

        Returns the command and the list of written image files.
        """
        exe = self._require("decompression")
        ntc_path = ntc_path.resolve()
        output_dir = output_dir.resolve()
        work_dir = work_dir.resolve()
        if not ntc_path.is_file():
            raise BackendError(f"compressed payload not found: {ntc_path}")
        output_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(exe),
            f"--loadCompressed={ntc_path}",
            "--decompress",
            f"--saveImages={output_dir}",
            "--bcFormat=none",
            "--imageFormat=bmp",
            *graphics_api_args(self.graphics_api),
        ]
        proc = _run(cmd, work_dir)
        images = sorted(p for p in output_dir.iterdir() if p.is_file() and p.suffix.lower() == ".bmp")
        if proc.returncode != 0 or not images:
            raise BackendError(
                "ntc-cli decompression failed (refusing fake values).\n"
                f"command: {' '.join(cmd)}\n"
                f"exit: {proc.returncode}\n"
                f"stdout:\n{proc.stdout[-4000:]}\n"
                f"stderr:\n{proc.stderr[-4000:]}"
            )
        return cmd, images

    def _describe(self, ntc_path: Path, work_dir: Path) -> dict[str, Any]:
        assert self.exe is not None
        cmd = [str(self.exe), f"--loadCompressed={ntc_path}", "--describe"]
        proc = _run(cmd, work_dir)
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        info: dict[str, Any] = {"raw": text.strip(), "command": cmd, "exit": proc.returncode}
        for line in text.splitlines():
            low = line.lower()
            if "bits per pixel" in low or "bpp" in low:
                info.setdefault("bpp_lines", []).append(line.strip())
        return info
