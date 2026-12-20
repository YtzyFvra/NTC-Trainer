"""Call an externally installed ntc-cli. Do not vendor NVIDIA SDK binaries."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ntc_trainer.backends.base import BackendError, CompressionResult

def find_ntc_cli(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env = os.environ.get("NTC_CLI")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    which = shutil.which("ntc-cli") or shutil.which("ntc-cli.exe")
    if which:
        return Path(which)
    return None


class NtcCliBackend:
    name = "ntc-cli"

    def __init__(self, exe: Path | None = None, *, auto_find: bool = True):
        """If auto_find is False, do not search the machine when exe is missing."""
        if exe is not None:
            self.exe = exe if exe.is_file() else None
        elif auto_find:
            self.exe = find_ntc_cli()
        else:
            self.exe = None

    def available(self) -> bool:
        return self.exe is not None and self.exe.is_file()

    def compress_group(
        self,
        *,
        manifest_path: Path,
        output_ntc: Path,
        bits_per_pixel: float,
        work_dir: Path,
    ) -> CompressionResult:
        if not self.available():
            raise BackendError(
                "ntc-cli backend unavailable. Install NVIDIA NTC tools separately and set "
                "NTC_CLI to ntc-cli.exe, or pass --ntc-cli. Refusing to write a fake .ntc."
            )
        assert self.exe is not None
        # ntc-cli runs with cwd=work_dir, so relative paths from the caller would miss.
        manifest_path = manifest_path.resolve()
        output_ntc = output_ntc.resolve()
        work_dir = work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
        output_ntc.parent.mkdir(parents=True, exist_ok=True)
        if "windows-x64-vk" in str(self.exe).lower():
            cmd = [
                str(self.exe),
                f"--loadManifest={manifest_path}",
                "--compress",
                f"--bitsPerPixel={bits_per_pixel}",
                "--generateMips",
                f"--saveCompressed={output_ntc}",
            ]
        else:
            cmd = [
                str(self.exe),
                f"--loadManifest={manifest_path}",
                "--compress",
                f"--bitsPerPixel={bits_per_pixel}",
                "--generateMips",
                f"--saveCompressed={output_ntc}",
                "--dx12",
                "--adapter=0",
            ]
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0 or not output_ntc.is_file():
            raise BackendError(
                "ntc-cli compression failed (refusing fake output).\n"
                f"command: {' '.join(cmd)}\n"
                f"exit: {proc.returncode}\n"
                f"stdout:\n{proc.stdout[-4000:]}\n"
                f"stderr:\n{proc.stderr[-4000:]}"
            )
        describe = self._describe(output_ntc, work_dir)
        return CompressionResult(
            ntc_path=output_ntc,
            backend_name=self.name,
            command=cmd,
            bits_per_pixel=bits_per_pixel,
            describe=describe,
            is_real_compression=True,
        )

    def _describe(self, ntc_path: Path, work_dir: Path) -> dict[str, Any]:
        assert self.exe is not None
        cmd = [str(self.exe), f"--loadCompressed={ntc_path}", "--describe"]
        proc = subprocess.run(
            cmd,
            cwd=str(work_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        info: dict[str, Any] = {"raw": text.strip(), "command": cmd, "exit": proc.returncode}
        for line in text.splitlines():
            low = line.lower()
            if "bits per pixel" in low or "bpp" in low:
                info.setdefault("bpp_lines", []).append(line.strip())
        return info
