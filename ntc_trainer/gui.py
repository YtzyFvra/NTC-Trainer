"""Desktop GUI for NTC-Trainer pack and Vulkan preview.

Double-click the frozen Windows exe to browse directories, edit compress options
(especially kPixelsPerBatch for VRAM), run the same pack path as `python -m ntc_trainer`,
and open the three-pane material preview. This module does not vendor NVIDIA SDK binaries;
the release folder places ntc-cli next to the exe at install time.
"""

from __future__ import annotations

import io
import queue
import sys
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# Defaults shown in the form. Empty optional fields mean "omit; use ntc-cli default".
DEFAULT_BITS_PER_PIXEL = 5.0
DEFAULT_K_PIXELS_PER_BATCH = 64  # sensible VRAM-safe starting point on the GPU path
DEFAULT_GRAPHICS_API = "vulkan"


@dataclass(frozen=True)
class GuiFormValues:
    mod_dir: str
    out_dir: str
    package_dir: str
    bits_per_pixel: str
    k_pixels_per_batch: str
    training_steps: str
    steps_per_iteration: str
    grid_size_scale: str
    num_features: str
    grid_learning_rate: str
    network_learning_rate: str
    adapter: str
    graphics_api: str
    ntc_cli: str
    open_preview_after_pack: bool


class GuiError(ValueError):
    """User-facing validation error for the desktop form."""


def _blank(s: str) -> bool:
    return not (s or "").strip()


def parse_optional_int(label: str, raw: str) -> int | None:
    if _blank(raw):
        return None
    try:
        return int(str(raw).strip())
    except ValueError as e:
        raise GuiError(f"{label} must be an integer, got {raw!r}") from e


def parse_optional_float(label: str, raw: str) -> float | None:
    if _blank(raw):
        return None
    try:
        return float(str(raw).strip())
    except ValueError as e:
        raise GuiError(f"{label} must be a number, got {raw!r}") from e


def ensure_out_not_in_mod(mod_dir: Path, out_dir: Path) -> None:
    try:
        mod_r = mod_dir.resolve()
        out_r = out_dir.resolve()
    except OSError as e:
        raise GuiError(f"could not resolve directories: {e}") from e
    if out_r == mod_r or mod_r in out_r.parents:
        raise GuiError(
            "Output directory must not be the mod directory or inside it "
            "(refusing to write into the mod tree)."
        )


def build_pack_argv(values: GuiFormValues) -> list[str]:
    """Build argv for ntc_trainer.cli.main (same path as the CLI)."""
    if _blank(values.mod_dir):
        raise GuiError("Mod directory is required.")
    if _blank(values.out_dir):
        raise GuiError("Output directory is required.")
    mod_dir = Path(values.mod_dir.strip())
    out_dir = Path(values.out_dir.strip())
    if not mod_dir.is_dir():
        raise GuiError(f"Mod directory not found: {mod_dir}")
    ensure_out_not_in_mod(mod_dir, out_dir)

    bpp = parse_optional_float("Bits per pixel", values.bits_per_pixel)
    if bpp is None:
        bpp = DEFAULT_BITS_PER_PIXEL

    argv: list[str] = [
        "--mod-dir",
        str(mod_dir),
        "--out-dir",
        str(out_dir),
        "--bits-per-pixel",
        str(bpp),
        "--graphics-api",
        (values.graphics_api or DEFAULT_GRAPHICS_API).strip(),
    ]

    kpb = parse_optional_int("kPixelsPerBatch", values.k_pixels_per_batch)
    if kpb is not None:
        argv.extend(["--k-pixels-per-batch", str(kpb)])
    ts = parse_optional_int("Training steps", values.training_steps)
    if ts is not None:
        argv.extend(["--training-steps", str(ts)])
    spi = parse_optional_int("Steps per iteration", values.steps_per_iteration)
    if spi is not None:
        argv.extend(["--steps-per-iteration", str(spi)])
    gss = parse_optional_int("Grid size scale", values.grid_size_scale)
    if gss is not None:
        argv.extend(["--grid-size-scale", str(gss)])
    nf = parse_optional_int("Num features", values.num_features)
    if nf is not None:
        argv.extend(["--num-features", str(nf)])
    glr = parse_optional_float("Grid learning rate", values.grid_learning_rate)
    if glr is not None:
        argv.extend(["--grid-learning-rate", str(glr)])
    nlr = parse_optional_float("Network learning rate", values.network_learning_rate)
    if nlr is not None:
        argv.extend(["--network-learning-rate", str(nlr)])
    adapter = parse_optional_int("Adapter", values.adapter)
    if adapter is not None:
        argv.extend(["--adapter", str(adapter)])
    if not _blank(values.ntc_cli):
        argv.extend(["--ntc-cli", values.ntc_cli.strip()])
    if values.open_preview_after_pack:
        argv.append("--preview")
        if kpb is not None:
            pass  # already on pack argv; cli forwards to preview
    return argv


def build_preview_argv(values: GuiFormValues) -> list[str]:
    """Build argv for ntc_trainer.preview.run_preview for an existing package."""
    if _blank(values.package_dir):
        raise GuiError("Package directory is required for preview.")
    package = Path(values.package_dir.strip())
    if not package.is_dir():
        raise GuiError(f"Package directory not found: {package}")
    manifest = package / "manifest.json"
    if not manifest.is_file():
        raise GuiError(f"manifest.json not found in package: {package}")

    argv: list[str] = ["--package", str(package)]
    if not _blank(values.mod_dir):
        argv.extend(["--mod-dir", values.mod_dir.strip()])
    api = (values.graphics_api or DEFAULT_GRAPHICS_API).strip()
    argv.extend(["--graphics-api", api])
    kpb = parse_optional_int("kPixelsPerBatch", values.k_pixels_per_batch)
    if kpb is not None:
        argv.extend(["--k-pixels-per-batch", str(kpb)])
    ts = parse_optional_int("Training steps", values.training_steps)
    if ts is not None:
        argv.extend(["--training-steps", str(ts)])
    if not _blank(values.ntc_cli):
        argv.extend(["--ntc-cli", values.ntc_cli.strip()])
    adapter = parse_optional_int("Adapter", values.adapter)
    if adapter is not None:
        argv.extend(["--adapter", str(adapter)])
    return argv


class _QueueWriter(io.TextIOBase):
    def __init__(self, q: queue.Queue[str], fallback: io.TextIOBase | None = None):
        self._q = q
        self._fallback = fallback

    def write(self, s: str) -> int:  # type: ignore[override]
        if s:
            self._q.put(s)
            if self._fallback is not None:
                try:
                    self._fallback.write(s)
                except Exception:
                    pass
        return len(s) if s else 0

    def flush(self) -> None:
        if self._fallback is not None:
            try:
                self._fallback.flush()
            except Exception:
                pass


def run_pack_job(argv: list[str], log_q: queue.Queue[str]) -> int:
    from ntc_trainer.cli import main as cli_main

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _QueueWriter(log_q, old_out)  # type: ignore[assignment]
    sys.stderr = _QueueWriter(log_q, old_err)  # type: ignore[assignment]
    try:
        return int(cli_main(argv))
    except SystemExit as e:
        code = e.code
        return int(code) if isinstance(code, int) else (1 if code else 0)
    except Exception:
        log_q.put(traceback.format_exc())
        return 1
    finally:
        sys.stdout = old_out
        sys.stderr = old_err


def run_preview_job(argv: list[str], log_q: queue.Queue[str]) -> int:
    from ntc_trainer.preview import run_preview

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _QueueWriter(log_q, old_out)  # type: ignore[assignment]
    sys.stderr = _QueueWriter(log_q, old_err)  # type: ignore[assignment]
    try:
        return int(run_preview(argv))
    except SystemExit as e:
        code = e.code
        return int(code) if isinstance(code, int) else (1 if code else 0)
    except Exception:
        log_q.put(traceback.format_exc())
        return 1
    finally:
        sys.stdout = old_out
        sys.stderr = old_err


def launch_gui() -> None:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("NTC-Trainer")
    root.minsize(720, 560)
    root.geometry("860x640")

    log_q: queue.Queue[str] = queue.Queue()
    busy = {"flag": False}

    main = ttk.Frame(root, padding=10)
    main.pack(fill=tk.BOTH, expand=True)

    def row_dir(parent: ttk.Frame, label: str, row: int) -> ttk.Entry:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=3)
        entry = ttk.Entry(parent, width=72)
        entry.grid(row=row, column=1, sticky=tk.EW, padx=6, pady=3)

        def browse() -> None:
            path = filedialog.askdirectory(title=label)
            if path:
                entry.delete(0, tk.END)
                entry.insert(0, path)

        ttk.Button(parent, text="Browse...", command=browse).grid(row=row, column=2, pady=3)
        return entry

    dirs = ttk.LabelFrame(main, text="Directories", padding=8)
    dirs.pack(fill=tk.X)
    dirs.columnconfigure(1, weight=1)
    ent_mod = row_dir(dirs, "Mod directory", 0)
    ent_out = row_dir(dirs, "Output directory", 1)
    ent_pkg = row_dir(dirs, "Existing package (preview)", 2)

    opts = ttk.LabelFrame(main, text="Compress options", padding=8)
    opts.pack(fill=tk.X, pady=(8, 0))
    for c in range(4):
        opts.columnconfigure(c, weight=1 if c % 2 == 1 else 0)

    def add_field(r: int, c: int, label: str, default: str = "") -> ttk.Entry:
        ttk.Label(opts, text=label).grid(row=r, column=c * 2, sticky=tk.W, padx=(0, 4), pady=3)
        e = ttk.Entry(opts, width=16)
        if default:
            e.insert(0, default)
        e.grid(row=r, column=c * 2 + 1, sticky=tk.EW, padx=(0, 12), pady=3)
        return e

    ent_bpp = add_field(0, 0, "Bits per pixel", str(DEFAULT_BITS_PER_PIXEL))
    ent_kpb = add_field(0, 1, "kPixelsPerBatch", str(DEFAULT_K_PIXELS_PER_BATCH))
    ent_ts = add_field(1, 0, "Training steps", "")
    ent_spi = add_field(1, 1, "Steps per iteration", "")
    ent_gss = add_field(2, 0, "Grid size scale", "")
    ent_nf = add_field(2, 1, "Num features", "")
    ent_glr = add_field(3, 0, "Grid learning rate", "")
    ent_nlr = add_field(3, 1, "Network learning rate", "")
    ent_adapter = add_field(4, 0, "Adapter index", "")

    ttk.Label(opts, text="Graphics API").grid(row=4, column=2, sticky=tk.W, padx=(0, 4), pady=3)
    api_var = tk.StringVar(value=DEFAULT_GRAPHICS_API)
    api_box = ttk.Combobox(opts, textvariable=api_var, values=("vulkan", "dx12"), width=14, state="readonly")
    api_box.grid(row=4, column=3, sticky=tk.EW, padx=(0, 12), pady=3)

    ttk.Label(opts, text="ntc-cli (optional)").grid(row=5, column=0, sticky=tk.W, pady=3)
    ent_cli = ttk.Entry(opts, width=48)
    ent_cli.grid(row=5, column=1, columnspan=2, sticky=tk.EW, padx=6, pady=3)

    def browse_cli() -> None:
        path = filedialog.askopenfilename(
            title="ntc-cli",
            filetypes=[("Executable", "*.exe"), ("All files", "*.*")],
        )
        if path:
            ent_cli.delete(0, tk.END)
            ent_cli.insert(0, path)

    ttk.Button(opts, text="Browse...", command=browse_cli).grid(row=5, column=3, sticky=tk.W, pady=3)

    hint = (
        "Empty optional fields use the ntc-cli default. "
        "Lower kPixelsPerBatch if compression runs out of VRAM. "
        "Output must not be written into the mod directory. "
        "Default graphics API is Vulkan. ntc-cli is resolved from bin/ next to this exe when left blank."
    )
    ttk.Label(main, text=hint, wraplength=820, justify=tk.LEFT).pack(anchor=tk.W, pady=(6, 0))

    preview_after = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        main,
        text="Open three-pane preview after successful pack",
        variable=preview_after,
    ).pack(anchor=tk.W, pady=(6, 0))

    buttons = ttk.Frame(main)
    buttons.pack(fill=tk.X, pady=(8, 0))
    status_var = tk.StringVar(value="Ready.")
    ttk.Label(main, textvariable=status_var).pack(anchor=tk.W, pady=(4, 0))

    log_frame = ttk.LabelFrame(main, text="Log", padding=4)
    log_frame.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
    log_text = tk.Text(log_frame, height=16, wrap=tk.WORD)
    log_scroll = ttk.Scrollbar(log_frame, command=log_text.yview)
    log_text.configure(yscrollcommand=log_scroll.set)
    log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    log_scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def append_log(s: str) -> None:
        log_text.insert(tk.END, s)
        log_text.see(tk.END)

    def drain_log() -> None:
        try:
            while True:
                append_log(log_q.get_nowait())
        except queue.Empty:
            pass
        root.after(100, drain_log)

    def form_values() -> GuiFormValues:
        return GuiFormValues(
            mod_dir=ent_mod.get(),
            out_dir=ent_out.get(),
            package_dir=ent_pkg.get(),
            bits_per_pixel=ent_bpp.get(),
            k_pixels_per_batch=ent_kpb.get(),
            training_steps=ent_ts.get(),
            steps_per_iteration=ent_spi.get(),
            grid_size_scale=ent_gss.get(),
            num_features=ent_nf.get(),
            grid_learning_rate=ent_glr.get(),
            network_learning_rate=ent_nlr.get(),
            adapter=ent_adapter.get(),
            graphics_api=api_var.get(),
            ntc_cli=ent_cli.get(),
            open_preview_after_pack=bool(preview_after.get()),
        )

    def set_busy(flag: bool, status: str) -> None:
        busy["flag"] = flag
        status_var.set(status)
        state = tk.DISABLED if flag else tk.NORMAL
        for child in buttons.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass

    def start_job(kind: str) -> None:
        if busy["flag"]:
            messagebox.showinfo("NTC-Trainer", "A job is already running.")
            return
        values = form_values()
        try:
            if kind == "pack":
                argv = build_pack_argv(values)
            else:
                argv = build_preview_argv(values)
        except GuiError as e:
            messagebox.showerror("NTC-Trainer", str(e))
            return

        set_busy(True, "Running..." if kind == "pack" else "Opening preview...")
        append_log(f"\n=== {kind} ===\n")
        append_log("argv: " + " ".join(argv) + "\n")

        def worker() -> None:
            try:
                if kind == "pack":
                    code = run_pack_job(argv, log_q)
                else:
                    code = run_preview_job(argv, log_q)
            except Exception:
                log_q.put(traceback.format_exc())
                code = 1

            def done() -> None:
                if code == 0:
                    set_busy(False, "Finished successfully." if kind == "pack" else "Preview closed.")
                    if kind == "pack" and values.open_preview_after_pack:
                        # cli already opened preview when --preview was passed
                        pass
                    elif kind == "pack":
                        ent_pkg.delete(0, tk.END)
                        ent_pkg.insert(0, values.out_dir.strip())
                else:
                    set_busy(False, f"Failed (exit {code}).")
                    messagebox.showerror("NTC-Trainer", f"Job failed with exit code {code}. See the log.")

            root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    ttk.Button(buttons, text="Start compress", command=lambda: start_job("pack")).pack(side=tk.LEFT, padx=(0, 8))
    ttk.Button(buttons, text="Open preview", command=lambda: start_job("preview")).pack(side=tk.LEFT, padx=(0, 8))

    def clear_log() -> None:
        log_text.delete("1.0", tk.END)

    ttk.Button(buttons, text="Clear log", command=clear_log).pack(side=tk.LEFT)

    # Show resolved tools for reassurance
    try:
        from ntc_trainer.backends.ntc_cli import find_ntc_cli
        from ntc_trainer.preview_host import find_preview_vk

        cli = find_ntc_cli(None)
        prev = find_preview_vk(None)
        append_log(f"Resolved ntc-cli: {cli}\n")
        append_log(f"Resolved preview host: {prev}\n")
    except Exception as e:
        append_log(f"Tool discovery note: {e}\n")

    drain_log()
    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    _ = argv
    launch_gui()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
