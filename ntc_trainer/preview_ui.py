"""Tkinter three-pane material preview for NTC-Trainer.

Left: reference / ground truth. Middle: decompressed NTC (MLP) result.
Right: residual. A Settings panel mirrors a small training dashboard.
Public UI strings are English. This module does not vendor NVIDIA SDK code.
"""

from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PSNR_LINE_RE = re.compile(
    r"Training:\s*(?P<step>\d+)\s+steps,.*?intermediate PSNR:\s*(?P<psnr>inf|nan|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
    re.IGNORECASE,
)


@dataclass
class PreviewMetrics:
    current_loss: float | None = None
    min_loss: float | None = None
    min_loss_step: int | None = None
    current_psnr: float | None = None
    best_psnr: float | None = None
    best_psnr_step: int | None = None
    step: int = 0
    learning_rate: float | None = None
    status: str = ""


@dataclass
class PreviewImages:
    reference_png: Path | None = None
    decompressed_png: Path | None = None
    residual_png: Path | None = None
    group_name: str = ""
    texture_label: str = ""
    title_suffix: str = ""


@dataclass
class SettingsState:
    residual_amp: float = 8.0
    bits_per_pixel: float = 5.0
    k_pixels_per_batch: int | None = None
    training_steps: int | None = None
    grid_size_scale: int | None = None
    num_features: int | None = None
    grid_learning_rate: float | None = None
    network_learning_rate: float | None = None
    batch_note: str = (
        "kPixelsPerBatch = kilopixels / training step on the GPU path "
        "(Vulkan/CUDA via ntc-cli). Raise carefully; lower it to reduce VRAM use."
    )


def psnr_to_loss(psnr: float | None) -> float | None:
    """Map PSNR (dB) to a loss-like MSE proxy in [0, 1] for MAX=1."""
    if psnr is None:
        return None
    if psnr != psnr:  # NaN
        return None
    if psnr == float("inf"):
        return 0.0
    # PSNR = -10 log10(MSE) for MAX=1 => MSE = 10^(-PSNR/10)
    return float(10.0 ** (-float(psnr) / 10.0))


def parse_training_progress(line: str) -> tuple[int, float] | None:
    m = PSNR_LINE_RE.search(line)
    if not m:
        return None
    step = int(m.group("step"))
    raw = m.group("psnr").lower()
    if raw == "inf":
        psnr = float("inf")
    elif raw == "nan":
        return None
    else:
        psnr = float(raw)
    return step, psnr


def update_metrics_from_psnr(metrics: PreviewMetrics, step: int, psnr: float) -> None:
    metrics.step = step
    metrics.current_psnr = psnr if psnr != float("inf") else float("inf")
    loss = psnr_to_loss(psnr)
    metrics.current_loss = loss
    if metrics.best_psnr is None or psnr > metrics.best_psnr:
        metrics.best_psnr = psnr
        metrics.best_psnr_step = step
    if loss is not None and (metrics.min_loss is None or loss < metrics.min_loss):
        metrics.min_loss = loss
        metrics.min_loss_step = step


def compute_residual_rgb(
    ref_pixels: list[list[list[int]]],
    dec_pixels: list[list[list[int]]],
    *,
    amp: float,
) -> list[list[list[int]]]:
    """Per-pixel abs diff * amp, clipped to 8-bit RGB."""
    h = min(len(ref_pixels), len(dec_pixels))
    w = min(len(ref_pixels[0]), len(dec_pixels[0])) if h else 0
    out: list[list[list[int]]] = []
    for y in range(h):
        row: list[list[int]] = []
        for x in range(w):
            a = ref_pixels[y][x]
            b = dec_pixels[y][x]
            n = min(3, len(a), len(b))
            rgb = []
            for i in range(n):
                v = int(round(abs(int(a[i]) - int(b[i])) * float(amp)))
                rgb.append(0 if v < 0 else 255 if v > 255 else v)
            while len(rgb) < 3:
                rgb.append(rgb[-1] if rgb else 0)
            row.append(rgb[:3])
        out.append(row)
    return out


def mean_mse_loss(
    ref_pixels: list[list[list[int]]],
    dec_pixels: list[list[list[int]]],
) -> float:
    h = min(len(ref_pixels), len(dec_pixels))
    w = min(len(ref_pixels[0]), len(dec_pixels[0])) if h else 0
    if h == 0 or w == 0:
        return 0.0
    acc = 0.0
    n = 0
    for y in range(h):
        for x in range(w):
            a = ref_pixels[y][x]
            b = dec_pixels[y][x]
            for i in range(min(3, len(a), len(b))):
                d = (int(a[i]) - int(b[i])) / 255.0
                acc += d * d
                n += 1
    return acc / max(n, 1)


def save_rgb_png(path: Path, pixels: list[list[list[int]]]) -> None:
    from PIL import Image  # type: ignore

    h = len(pixels)
    w = len(pixels[0]) if h else 0
    im = Image.new("RGB", (w, h))
    flat = [tuple(px[:3]) for row in pixels for px in row]
    im.putdata(flat)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def load_rgb_pixels(path: Path) -> list[list[list[int]]]:
    from PIL import Image  # type: ignore

    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        data = list(im.getdata())
    rows: list[list[list[int]]] = []
    for y in range(h):
        row = []
        for x in range(w):
            r, g, b = data[y * w + x]
            row.append([int(r), int(g), int(b)])
        rows.append(row)
    return rows


def capture_window_png(hwnd: int, dest: Path) -> None:
    """Capture a Win32 window client area via PrintWindow (no mouse input)."""
    if sys.platform != "win32":
        raise RuntimeError("window capture is only implemented on Windows")
    import ctypes
    from ctypes import wintypes

    from PIL import Image  # type: ignore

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
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetClientRect failed")
    width = int(rect.right - rect.left)
    height = int(rect.bottom - rect.top)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"invalid client size {width}x{height}")

    hwnd_dc = user32.GetDC(hwnd)
    if not hwnd_dc:
        raise RuntimeError("GetDC failed")
    try:
        mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
        old = gdi32.SelectObject(mem_dc, bmp)
        # PW_RENDERFULLCONTENT = 2
        ok = user32.PrintWindow(hwnd, mem_dc, 2)
        if not ok:
            # Fallback: BitBlt from window DC
            gdi32.BitBlt(mem_dc, 0, 0, width, height, hwnd_dc, 0, 0, 0x00CC0020)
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
        user32.ReleaseDC(hwnd, hwnd_dc)

    im = Image.frombuffer("RGB", (width, height), bytes(buf), "raw", "BGRX", 0, 1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, format="PNG")


class PreviewApp:
    """Dashboard-style NTC material preview window."""

    def __init__(
        self,
        *,
        settings: SettingsState,
        images: PreviewImages | None = None,
        metrics: PreviewMetrics | None = None,
        editable_settings: bool = True,
        on_apply_settings: Callable[[SettingsState], None] | None = None,
        screenshot_path: Path | None = None,
        auto_close_ms: int | None = None,
    ):
        self.settings = settings
        self.images = images or PreviewImages()
        self.metrics = metrics or PreviewMetrics()
        self.editable_settings = editable_settings
        self.on_apply_settings = on_apply_settings
        self.screenshot_path = Path(screenshot_path) if screenshot_path else None
        self.auto_close_ms = auto_close_ms
        self._root = None
        self._photo_refs: list[Any] = []
        self._labels: dict[str, Any] = {}
        self._entries: dict[str, Any] = {}
        self._pane_labels: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._closed = False

    def window_title(self) -> str:
        parts = ["NTC-Trainer — Material Preview"]
        if self.images.group_name or self.images.texture_label:
            parts.append(f"{self.images.group_name} / {self.images.texture_label}")
        if self.images.title_suffix:
            parts.append(self.images.title_suffix)
        return " — ".join(parts)

    def run(self) -> int:
        import tkinter as tk
        from tkinter import ttk

        root = tk.Tk()
        self._root = root
        root.title(self.window_title())
        root.geometry("1400x760")
        root.configure(bg="#1e1e1e")
        # Do not force topmost; avoid stealing focus aggressively.
        try:
            root.attributes("-topmost", False)
        except tk.TclError:
            pass

        style = ttk.Style(root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#1e1e1e")
        style.configure("TLabel", background="#1e1e1e", foreground="#e6e6e6")
        style.configure("Header.TLabel", background="#1e1e1e", foreground="#9cdcfe", font=("Segoe UI", 11, "bold"))
        style.configure("Pane.TLabel", background="#111111", foreground="#cccccc")
        style.configure("TButton", padding=4)
        style.configure("TEntry", fieldbackground="#2d2d2d", foreground="#ffffff")

        main = ttk.Frame(root)
        main.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        panes = ttk.Frame(main)
        panes.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        settings = ttk.Frame(main, width=360)
        settings.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        settings.pack_propagate(False)

        for key, title in (
            ("ref", "Reference (GT)"),
            ("dec", "Decompressed / MLP"),
            ("res", "Residual"),
        ):
            col = ttk.Frame(panes)
            col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4)
            ttk.Label(col, text=title, style="Header.TLabel").pack(anchor="w")
            holder = tk.Label(col, bg="#111111", fg="#888888", text="(no image)", compound=tk.TOP)
            holder.pack(fill=tk.BOTH, expand=True, pady=4)
            self._pane_labels[key] = holder

        ttk.Label(settings, text="Settings", style="Header.TLabel").pack(anchor="w", pady=(0, 8))
        for key, label in (
            ("current_loss", "Current Loss"),
            ("min_loss", "Min Loss @ step"),
            ("delta_loss", "Current − Min"),
            ("step", "Step"),
            ("lr", "Learning Rate"),
            ("psnr", "Current PSNR (dB)"),
            ("status", "Status"),
        ):
            row = ttk.Frame(settings)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
            val = tk.Label(row, text="—", bg="#1e1e1e", fg="#dcdcaa", anchor="w")
            val.pack(side=tk.LEFT, fill=tk.X, expand=True)
            self._labels[key] = val

        ttk.Separator(settings, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        ttk.Label(settings, text="View / Train controls", style="Header.TLabel").pack(anchor="w")

        def add_entry(key: str, label: str, value: str) -> None:
            row = ttk.Frame(settings)
            row.pack(fill=tk.X, pady=2)
            ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
            if self.editable_settings:
                ent = ttk.Entry(row)
                ent.insert(0, value)
                ent.pack(side=tk.LEFT, fill=tk.X, expand=True)
                self._entries[key] = ent
            else:
                ttk.Label(row, text=value or "default").pack(side=tk.LEFT)

        add_entry("residual_amp", "Residual amp", f"{self.settings.residual_amp:g}")
        add_entry("bits_per_pixel", "bitsPerPixel", f"{self.settings.bits_per_pixel:g}")
        add_entry(
            "k_pixels_per_batch",
            "kPixelsPerBatch",
            "" if self.settings.k_pixels_per_batch is None else str(self.settings.k_pixels_per_batch),
        )
        add_entry(
            "training_steps",
            "trainingSteps",
            "" if self.settings.training_steps is None else str(self.settings.training_steps),
        )
        add_entry(
            "grid_size_scale",
            "gridSizeScale",
            "" if self.settings.grid_size_scale is None else str(self.settings.grid_size_scale),
        )
        add_entry(
            "num_features",
            "numFeatures",
            "" if self.settings.num_features is None else str(self.settings.num_features),
        )
        add_entry(
            "network_learning_rate",
            "network LR",
            "" if self.settings.network_learning_rate is None else str(self.settings.network_learning_rate),
        )

        note = tk.Text(settings, height=5, wrap=tk.WORD, bg="#252526", fg="#ce9178", relief=tk.FLAT)
        note.insert("1.0", self.settings.batch_note)
        note.configure(state=tk.DISABLED)
        note.pack(fill=tk.X, pady=8)

        if self.editable_settings and self.on_apply_settings is not None:
            ttk.Button(settings, text="Apply settings", command=self._apply_clicked).pack(fill=tk.X, pady=4)

        self._refresh_images()
        self._refresh_metrics()

        # Ensure metrics/images paint before capture.
        root.after(100, self._refresh_images)
        root.after(120, self._refresh_metrics)
        if self.screenshot_path is not None:
            root.after(1200, self._take_screenshot)
        if self.auto_close_ms is not None:
            root.after(int(self.auto_close_ms), root.destroy)

        root.protocol("WM_DELETE_WINDOW", self._on_close)
        root.mainloop()
        self._closed = True
        return 0

    def _on_close(self) -> None:
        if self._root is not None:
            self._root.destroy()
        self._closed = True

    def _apply_clicked(self) -> None:
        if not self.editable_settings:
            return
        s = self.settings
        try:
            s.residual_amp = float(self._entries["residual_amp"].get().strip() or "8")
            s.bits_per_pixel = float(self._entries["bits_per_pixel"].get().strip() or "5")
            raw_k = self._entries["k_pixels_per_batch"].get().strip()
            s.k_pixels_per_batch = int(raw_k) if raw_k else None
            raw_t = self._entries["training_steps"].get().strip()
            s.training_steps = int(raw_t) if raw_t else None
            raw_g = self._entries["grid_size_scale"].get().strip()
            s.grid_size_scale = int(raw_g) if raw_g else None
            raw_f = self._entries["num_features"].get().strip()
            s.num_features = int(raw_f) if raw_f else None
            raw_lr = self._entries["network_learning_rate"].get().strip()
            s.network_learning_rate = float(raw_lr) if raw_lr else None
            if s.residual_amp <= 0 or s.residual_amp > 256:
                raise ValueError("residual amp must be in (0, 256]")
        except Exception as e:
            self.metrics.status = f"settings error: {e}"
            self._refresh_metrics()
            return
        if self.on_apply_settings is not None:
            self.on_apply_settings(s)
        self.metrics.status = "settings applied"
        self._refresh_metrics()

    def set_images(self, images: PreviewImages) -> None:
        with self._lock:
            self.images = images
        if self._root is not None:
            self._root.after(0, self._refresh_images)
            self._root.after(0, lambda: self._root.title(self.window_title()))

    def set_metrics(self, metrics: PreviewMetrics) -> None:
        with self._lock:
            self.metrics = metrics
        if self._root is not None:
            self._root.after(0, self._refresh_metrics)

    def _refresh_metrics(self) -> None:
        m = self.metrics
        def fmt(v: float | None, precision: int = 6) -> str:
            if v is None:
                return "—"
            if v == float("inf"):
                return "inf"
            return f"{v:.{precision}g}"

        cur = m.current_loss
        mn = m.min_loss
        delta = None if cur is None or mn is None else cur - mn
        self._labels["current_loss"].configure(text=fmt(cur))
        if mn is None:
            self._labels["min_loss"].configure(text="—")
        else:
            step = "?" if m.min_loss_step is None else str(m.min_loss_step)
            self._labels["min_loss"].configure(text=f"{fmt(mn)} @ {step}")
        self._labels["delta_loss"].configure(text=fmt(delta))
        self._labels["step"].configure(text=str(m.step))
        lr = m.learning_rate if m.learning_rate is not None else self.settings.network_learning_rate
        self._labels["lr"].configure(text="default" if lr is None else fmt(lr, 4))
        self._labels["psnr"].configure(text=fmt(m.current_psnr, 4))
        self._labels["status"].configure(text=m.status or "—")

    def _refresh_images(self) -> None:
        from PIL import Image, ImageTk  # type: ignore

        self._photo_refs.clear()
        mapping = {
            "ref": self.images.reference_png,
            "dec": self.images.decompressed_png,
            "res": self.images.residual_png,
        }
        for key, path in mapping.items():
            label = self._pane_labels[key]
            if path is None or not Path(path).is_file():
                label.configure(image="", text="(no image)")
                continue
            im = Image.open(path).convert("RGB")
            # Fit into pane roughly
            max_w, max_h = 360, 360
            im.thumbnail((max_w, max_h))
            photo = ImageTk.PhotoImage(im)
            self._photo_refs.append(photo)
            label.configure(image=photo, text=Path(path).name)

    def _take_screenshot(self) -> None:
        if self.screenshot_path is None or self._root is None:
            return
        try:
            self._root.update_idletasks()
            self._root.update()
            hwnd = int(self._root.winfo_id())
            # On Win32 Tk, winfo_id is the content HWND.
            capture_window_png(hwnd, self.screenshot_path)
            self.metrics.status = f"screenshot: {self.screenshot_path.name}"
            self._refresh_metrics()
        except Exception as e:
            self.metrics.status = f"screenshot failed: {e}"
            self._refresh_metrics()
