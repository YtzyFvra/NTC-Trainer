"""Backend interface for real NTC compression."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


class BackendError(RuntimeError):
    """Raised when a compression backend is missing or fails. Never fabricate results."""


@dataclass
class CompressionResult:
    ntc_path: Path
    backend_name: str
    command: list[str]
    bits_per_pixel: float | None
    describe: dict[str, Any] = field(default_factory=dict)
    is_real_compression: bool = True


class CompressionBackend(Protocol):
    name: str

    def available(self) -> bool: ...

    def compress_group(
        self,
        *,
        manifest_path: Path,
        output_ntc: Path,
        bits_per_pixel: float,
        work_dir: Path,
    ) -> CompressionResult: ...
