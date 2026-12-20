"""Locate and launch the Vulkan material preview host.

Prefers the in-repo presenter built from preview_vk/ (ntc-trainer-preview-vk).
An external host can still be selected with NTC_PREVIEW_VK / --preview-vk.
This repository does not vendor NVIDIA SDK binaries.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


class PreviewHostError(RuntimeError):
    """Raised when the Vulkan preview host is missing or fails to start."""


def _candidate_app_roots() -> list[Path]:
    roots: list[Path] = []
    if getattr(sys, "frozen", False):
        roots.append(Path(sys.executable).resolve().parent)
    roots.append(Path(__file__).resolve().parent.parent)  # repo / release root
    out: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _repo_preview_vk() -> Path | None:
    """Return preview_vk/bin/ntc-trainer-preview-vk(.exe) next to the app or checkout."""
    names = ("ntc-trainer-preview-vk.exe", "ntc-trainer-preview-vk")
    for app_root in _candidate_app_roots():
        for name in names:
            for candidate in (
                app_root / "preview_vk" / "bin" / name,
                app_root / "bin" / name,
                app_root / name,
            ):
                if candidate.is_file():
                    return candidate
    return None


def find_preview_vk(explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    env = os.environ.get("NTC_PREVIEW_VK")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    bundled = _repo_preview_vk()
    if bundled is not None:
        return bundled
    which = shutil.which("ntc-trainer-preview-vk") or shutil.which("ntc-trainer-preview-vk.exe")
    if which:
        return Path(which)
    # Legacy external name still accepted if on PATH.
    which = shutil.which("ntc-preview-vk") or shutil.which("ntc-preview-vk.exe")
    if which:
        return Path(which)
    return None

def build_preview_vk_command(
    *,
    exe: Path,
    material_path: Path,
    ntc_path: Path | None,
    graphics_api: str = "vulkan",
    adapter: int | None = None,
) -> list[str]:
    """Legacy command shape for the older external host (material + optional ntc).

    The in-repo presenter uses --session instead; preview.py builds that command
    directly. This helper remains for unit tests and external-host overrides.
    """
    if graphics_api != "vulkan":
        raise PreviewHostError(
            f"NTC-Trainer material preview requires Vulkan display; got graphics_api={graphics_api!r}"
        )
    cmd = [str(exe.resolve()), "--vk"]
    if adapter is not None:
        cmd.extend(["--adapter", str(int(adapter))])
    if ntc_path is not None:
        cmd.extend(["--ntc", str(Path(ntc_path).resolve())])
    cmd.append(str(Path(material_path).resolve()))
    return cmd


def launch_preview_vk(
    cmd: list[str],
    *,
    work_dir: Path,
    screenshot: Path | None = None,
    auto_close_ms: int | None = None,
) -> int:
    """Start the Vulkan host. Optionally capture a screenshot and close our process."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    host_dir = Path(cmd[0]).resolve().parent
    stdout_path = work_dir / "preview_host.stdout.log"
    stderr_path = work_dir / "preview_host.stderr.log"
    stdout_f = stdout_path.open("w", encoding="utf-8", errors="replace")
    stderr_f = stderr_path.open("w", encoding="utf-8", errors="replace")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(host_dir),
            stdout=stdout_f,
            stderr=stderr_f,
            text=True,
        )
    except OSError as e:
        stdout_f.close()
        stderr_f.close()
        raise PreviewHostError(f"could not start Vulkan preview host: {e}\ncommand: {' '.join(cmd)}") from e

    settle_ms = 5000
    if screenshot is not None:
        settle_ms = max(settle_ms, 7000)
    if auto_close_ms is not None:
        settle_ms = min(max(settle_ms, 5000), max(1000, int(auto_close_ms) - 1000))

    deadline = time.time() + settle_ms / 1000.0
    while time.time() < deadline:
        if proc.poll() is not None:
            try:
                stdout_f.close()
                stderr_f.close()
            except Exception:
                pass
            out = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.is_file() else ""
            err = stderr_path.read_text(encoding="utf-8", errors="replace") if stderr_path.is_file() else ""
            raise PreviewHostError(
                "Vulkan preview host exited before the window was ready "
                f"(exit {proc.returncode}).\ncommand: {' '.join(cmd)}\n"
                f"stdout:\n{out[-2000:]}\nstderr:\n{err[-2000:]}"
            )
        time.sleep(0.2)

    if screenshot is not None:
        try:
            _screenshot_pid(proc.pid, Path(screenshot))
        except Exception as e:
            _terminate(proc)
            try:
                stdout_f.close()
                stderr_f.close()
            except Exception:
                pass
            raise PreviewHostError(f"Vulkan preview screenshot failed: {e}") from e

    if auto_close_ms is not None:
        remaining = max(0.0, (auto_close_ms / 1000.0) - settle_ms / 1000.0)
        end = time.time() + remaining
        while time.time() < end:
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        _terminate(proc)
        try:
            stdout_f.close()
            stderr_f.close()
        except Exception:
            pass
        return 0

    code = int(proc.wait())
    try:
        stdout_f.close()
        stderr_f.close()
    except Exception:
        pass
    return code


def _terminate(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    except OSError:
        pass


def _screenshot_pid(pid: int, dest: Path) -> None:
    """Capture the main window of our Vulkan host.

    Prefer Windows Graphics Capture helper when present; otherwise desktop BitBlt.
    """
    import sys

    if sys.platform != "win32":
        raise PreviewHostError("screenshot is only implemented on Windows")

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32

    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    found = ctypes.wintypes.HWND(0)

    def _cb(hwnd, _lparam):
        nonlocal found
        lpdw = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(lpdw))
        if int(lpdw.value) != int(pid):
            return True
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        found = hwnd
        return False

    for _ in range(40):
        found = ctypes.wintypes.HWND(0)
        user32.EnumWindows(EnumWindowsProc(_cb), 0)
        if found:
            break
        time.sleep(0.25)
    if not found:
        raise PreviewHostError(f"no visible window found for preview host pid={pid}")

    SW_SHOWNOACTIVATE = 4
    user32.ShowWindow(found, SW_SHOWNOACTIVATE)
    time.sleep(0.4)

    _bitblt_window(int(found), dest)


def _bitblt_window(hwnd: int, dest: Path) -> None:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    rect = RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise PreviewHostError("GetWindowRect failed")
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 1 or height <= 1:
        raise PreviewHostError(f"invalid window size {width}x{height}")

    hdc_screen = user32.GetDC(0)
    if not hdc_screen:
        raise PreviewHostError("GetDC(0) failed")
    try:
        mem_dc = gdi32.CreateCompatibleDC(hdc_screen)
        bmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
        old = gdi32.SelectObject(mem_dc, bmp)
        ok = gdi32.BitBlt(
            mem_dc,
            0,
            0,
            width,
            height,
            hdc_screen,
            int(rect.left),
            int(rect.top),
            0x00CC0020,
        )
        if not ok:
            raise PreviewHostError("BitBlt desktop capture failed")

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0
        buf_len = width * height * 4
        buf = (ctypes.c_ubyte * buf_len)()
        gdi32.GetDIBits(mem_dc, bmp, 0, height, ctypes.byref(buf), ctypes.byref(bmi), 0)
        gdi32.SelectObject(mem_dc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(mem_dc)
    finally:
        user32.ReleaseDC(0, hdc_screen)

    from PIL import Image  # type: ignore

    im = Image.frombuffer("RGB", (width, height), bytes(buf), "raw", "BGRX", 0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG")
