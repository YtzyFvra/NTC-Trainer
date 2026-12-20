"""Pluggable NTC compression backends."""

from ntc_trainer.backends.base import BackendError, CompressionBackend, CompressionResult
from ntc_trainer.backends.ntc_cli import NtcCliBackend, find_ntc_cli

__all__ = [
    "BackendError",
    "CompressionBackend",
    "CompressionResult",
    "NtcCliBackend",
    "find_ntc_cli",
]
