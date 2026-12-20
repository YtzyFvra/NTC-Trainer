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


# Interface language. English is the default; Chinese is optional.
LANGUAGES = ("en", "zh")
LANGUAGE_CHOICES = (("en", "English"), ("zh", "中文"))

_TEXT: dict[str, dict[str, str]] = {
    "en": {
        "directories": "Directories",
        "mod_dir": "Mod directory",
        "out_dir": "Output directory",
        "package_dir": "Existing package (preview)",
        "browse": "Browse...",
        "options": "Compress options",
        "bpp": "Bits per pixel",
        "kpb": "kPixelsPerBatch",
        "steps": "Training steps",
        "spi": "Steps per iteration",
        "gss": "Grid size scale",
        "nf": "Num features",
        "glr": "Grid learning rate",
        "nlr": "Network learning rate",
        "adapter": "Adapter index",
        "api": "Graphics API",
        "cli": "ntc-cli (optional)",
        "language": "Language",
        "hint": (
            "Empty optional fields use the ntc-cli default. "
            "Lower kPixelsPerBatch if compression runs out of VRAM. "
            "Output must not be written into the mod directory. "
            "Default graphics API is Vulkan. ntc-cli is resolved from bin/ next to this exe when left blank."
        ),
        "preview_after": "Open three-pane preview after successful pack",
        "start": "Start compress",
        "open_preview": "Open preview",
        "clear_log": "Clear log",
        "log": "Log",
        "ready": "Ready.",
        "running": "Running...",
        "opening": "Opening preview...",
        "done_pack": "Finished successfully.",
        "done_preview": "Preview closed.",
        "failed": "Failed (exit {code}).",
        "busy": "A job is already running.",
        "failed_box": "Job failed with exit code {code}. See the log.",
        "job_pack": "compress",
        "job_preview": "preview",
        "argv": "arguments",
        "resolved_cli": "Resolved ntc-cli: {path}",
        "resolved_prev": "Resolved preview host: {path}",
        "discovery": "Tool discovery note: {err}",
        "err_int": "{label} must be an integer, got {value!r}",
        "err_float": "{label} must be a number, got {value!r}",
        "err_mod_required": "Mod directory is required.",
        "err_out_required": "Output directory is required.",
        "err_mod_missing": "Mod directory not found: {path}",
        "err_out_in_mod": (
            "Output directory must not be the mod directory or inside it "
            "(refusing to write into the mod tree)."
        ),
        "err_pkg_required": "Package directory is required for preview.",
        "err_pkg_missing": "Package directory not found: {path}",
        "err_manifest_missing": "manifest.json not found in package: {path}",
    },
    "zh": {
        "directories": "目录",
        "mod_dir": "模组目录",
        "out_dir": "输出目录",
        "package_dir": "已有压缩包（预览）",
        "browse": "浏览...",
        "options": "压缩参数",
        "bpp": "每像素位数",
        "kpb": "kPixelsPerBatch",
        "steps": "训练步数",
        "spi": "每次迭代步数",
        "gss": "网格尺寸缩放",
        "nf": "特征数量",
        "glr": "网格学习率",
        "nlr": "网络学习率",
        "adapter": "显卡序号",
        "api": "图形 API",
        "cli": "ntc-cli（可选）",
        "language": "语言",
        "hint": (
            "可选参数留空时使用 ntc-cli 默认值。"
            "如果压缩时显存不足，请调低 kPixelsPerBatch。"
            "输出不能写入模组目录。"
            "默认图形 API 为 Vulkan。ntc-cli 留空时会在本程序旁边的 bin/ 目录中查找。"
        ),
        "preview_after": "压缩成功后打开三栏预览",
        "start": "开始压缩",
        "open_preview": "打开预览",
        "clear_log": "清空日志",
        "log": "日志",
        "ready": "就绪。",
        "running": "正在运行...",
        "opening": "正在打开预览...",
        "done_pack": "已成功完成。",
        "done_preview": "预览已关闭。",
        "failed": "失败（退出码 {code}）。",
        "busy": "已有任务正在运行。",
        "failed_box": "任务失败，退出码 {code}。请查看日志。",
        "job_pack": "压缩",
        "job_preview": "预览",
        "argv": "参数",
        "resolved_cli": "已找到 ntc-cli：{path}",
        "resolved_prev": "已找到预览程序：{path}",
        "discovery": "工具查找提示：{err}",
        "err_int": "{label} 必须是整数，当前为 {value!r}",
        "err_float": "{label} 必须是数字，当前为 {value!r}",
        "err_mod_required": "必须选择模组目录。",
        "err_out_required": "必须选择输出目录。",
        "err_mod_missing": "找不到模组目录：{path}",
        "err_out_in_mod": "输出目录不能是模组目录，也不能位于模组目录内部（不会写入模组目录）。",
        "err_pkg_required": "预览需要选择压缩包目录。",
        "err_pkg_missing": "找不到压缩包目录：{path}",
        "err_manifest_missing": "压缩包中找不到 manifest.json：{path}",
    },
}


def tr(lang: str, key: str, **fmt: object) -> str:
    table = _TEXT.get(lang) or _TEXT["en"]
    text = table.get(key) or _TEXT["en"][key]
    return text.format(**fmt) if fmt else text


def normalize_language(lang: str | None) -> str:
    lang = (lang or "en").strip().lower()
    return lang if lang in LANGUAGES else "en"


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
    language: str = "en"


class GuiError(ValueError):
    """User-facing validation error for the desktop form."""


def _blank(s: str) -> bool:
    return not (s or "").strip()


def parse_optional_int(label: str, raw: str, lang: str = "en") -> int | None:
    if _blank(raw):
        return None
    try:
        return int(str(raw).strip())
    except ValueError as e:
        raise GuiError(tr(lang, "err_int", label=label, value=raw)) from e


def parse_optional_float(label: str, raw: str, lang: str = "en") -> float | None:
    if _blank(raw):
        return None
    try:
        return float(str(raw).strip())
    except ValueError as e:
        raise GuiError(tr(lang, "err_float", label=label, value=raw)) from e


def ensure_out_not_in_mod(mod_dir: Path, out_dir: Path, lang: str = "en") -> None:
    try:
        mod_r = mod_dir.resolve()
        out_r = out_dir.resolve()
    except OSError as e:
        raise GuiError(f"could not resolve directories: {e}") from e
    if out_r == mod_r or mod_r in out_r.parents:
        raise GuiError(tr(lang, "err_out_in_mod"))


def build_pack_argv(values: GuiFormValues) -> list[str]:
    """Build argv for ntc_trainer.cli.main (same path as the CLI)."""
    lang = normalize_language(values.language)
    if _blank(values.mod_dir):
        raise GuiError(tr(lang, "err_mod_required"))
    if _blank(values.out_dir):
        raise GuiError(tr(lang, "err_out_required"))
    mod_dir = Path(values.mod_dir.strip())
    out_dir = Path(values.out_dir.strip())
    if not mod_dir.is_dir():
        raise GuiError(tr(lang, "err_mod_missing", path=mod_dir))
    ensure_out_not_in_mod(mod_dir, out_dir, lang)

    bpp = parse_optional_float("Bits per pixel", values.bits_per_pixel, lang)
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

    kpb = parse_optional_int("kPixelsPerBatch", values.k_pixels_per_batch, lang)
    if kpb is not None:
        argv.extend(["--k-pixels-per-batch", str(kpb)])
    ts = parse_optional_int("Training steps", values.training_steps, lang)
    if ts is not None:
        argv.extend(["--training-steps", str(ts)])
    spi = parse_optional_int("Steps per iteration", values.steps_per_iteration, lang)
    if spi is not None:
        argv.extend(["--steps-per-iteration", str(spi)])
    gss = parse_optional_int("Grid size scale", values.grid_size_scale, lang)
    if gss is not None:
        argv.extend(["--grid-size-scale", str(gss)])
    nf = parse_optional_int("Num features", values.num_features, lang)
    if nf is not None:
        argv.extend(["--num-features", str(nf)])
    glr = parse_optional_float("Grid learning rate", values.grid_learning_rate, lang)
    if glr is not None:
        argv.extend(["--grid-learning-rate", str(glr)])
    nlr = parse_optional_float("Network learning rate", values.network_learning_rate, lang)
    if nlr is not None:
        argv.extend(["--network-learning-rate", str(nlr)])
    adapter = parse_optional_int("Adapter", values.adapter, lang)
    if adapter is not None:
        argv.extend(["--adapter", str(adapter)])
    if not _blank(values.ntc_cli):
        argv.extend(["--ntc-cli", values.ntc_cli.strip()])
    if values.open_preview_after_pack:
        argv.append("--preview")
        argv.extend(["--language", lang])
        if kpb is not None:
            pass  # already on pack argv; cli forwards to preview
    return argv


def build_preview_argv(values: GuiFormValues) -> list[str]:
    """Build argv for ntc_trainer.preview.run_preview for an existing package."""
    lang = normalize_language(values.language)
    if _blank(values.package_dir):
        raise GuiError(tr(lang, "err_pkg_required"))
    package = Path(values.package_dir.strip())
    if not package.is_dir():
        raise GuiError(tr(lang, "err_pkg_missing", path=package))
    manifest = package / "manifest.json"
    if not manifest.is_file():
        raise GuiError(tr(lang, "err_manifest_missing", path=package))

    argv: list[str] = ["--package", str(package)]
    if not _blank(values.mod_dir):
        argv.extend(["--mod-dir", values.mod_dir.strip()])
    api = (values.graphics_api or DEFAULT_GRAPHICS_API).strip()
    argv.extend(["--graphics-api", api])
    kpb = parse_optional_int("kPixelsPerBatch", values.k_pixels_per_batch, lang)
    if kpb is not None:
        argv.extend(["--k-pixels-per-batch", str(kpb)])
    ts = parse_optional_int("Training steps", values.training_steps, lang)
    if ts is not None:
        argv.extend(["--training-steps", str(ts)])
    if not _blank(values.ntc_cli):
        argv.extend(["--ntc-cli", values.ntc_cli.strip()])
    adapter = parse_optional_int("Adapter", values.adapter, lang)
    if adapter is not None:
        argv.extend(["--adapter", str(adapter)])
    argv.extend(["--language", lang])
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


def launch_gui(initial_language: str = "en") -> None:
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

    labels: dict[str, object] = {}
    browse_buttons: list[object] = []
    lang_state = {"lang": normalize_language(initial_language)}

    def row_dir(parent: ttk.Frame, key: str, row: int) -> ttk.Entry:
        lab = ttk.Label(parent, text=tr("en", key))
        lab.grid(row=row, column=0, sticky=tk.W, pady=3)
        labels[key] = lab
        entry = ttk.Entry(parent, width=72)
        entry.grid(row=row, column=1, sticky=tk.EW, padx=6, pady=3)

        def browse() -> None:
            path = filedialog.askdirectory(title=label)
            if path:
                entry.delete(0, tk.END)
                entry.insert(0, path)

        btn = ttk.Button(parent, text=tr("en", "browse"), command=browse)
        btn.grid(row=row, column=2, pady=3)
        browse_buttons.append(btn)
        return entry

    dirs = ttk.LabelFrame(main, text="Directories", padding=8)
    dirs.pack(fill=tk.X)
    dirs.columnconfigure(1, weight=1)
    ent_mod = row_dir(dirs, "mod_dir", 0)
    ent_out = row_dir(dirs, "out_dir", 1)
    ent_pkg = row_dir(dirs, "package_dir", 2)

    # Language selector in the header row of the Directories box.
    lang_var = tk.StringVar(value=dict(LANGUAGE_CHOICES)[lang_state["lang"]])

    opts = ttk.LabelFrame(main, text="Compress options", padding=8)
    opts.pack(fill=tk.X, pady=(8, 0))
    for c in range(4):
        opts.columnconfigure(c, weight=1 if c % 2 == 1 else 0)

    def add_field(r: int, c: int, key: str, default: str = "") -> ttk.Entry:
        lab = ttk.Label(opts, text=tr("en", key))
        lab.grid(row=r, column=c * 2, sticky=tk.W, padx=(0, 4), pady=3)
        labels[key] = lab
        e = ttk.Entry(opts, width=16)
        if default:
            e.insert(0, default)
        e.grid(row=r, column=c * 2 + 1, sticky=tk.EW, padx=(0, 12), pady=3)
        return e

    ent_bpp = add_field(0, 0, "bpp", str(DEFAULT_BITS_PER_PIXEL))
    ent_kpb = add_field(0, 1, "kpb", str(DEFAULT_K_PIXELS_PER_BATCH))
    ent_ts = add_field(1, 0, "steps", "")
    ent_spi = add_field(1, 1, "spi", "")
    ent_gss = add_field(2, 0, "gss", "")
    ent_nf = add_field(2, 1, "nf", "")
    ent_glr = add_field(3, 0, "glr", "")
    ent_nlr = add_field(3, 1, "nlr", "")
    ent_adapter = add_field(4, 0, "adapter", "")

    labels["api"] = ttk.Label(opts, text=tr("en", "api"))
    labels["api"].grid(row=4, column=2, sticky=tk.W, padx=(0, 4), pady=3)
    api_var = tk.StringVar(value=DEFAULT_GRAPHICS_API)
    api_box = ttk.Combobox(opts, textvariable=api_var, values=("vulkan", "dx12"), width=14, state="readonly")
    api_box.grid(row=4, column=3, sticky=tk.EW, padx=(0, 12), pady=3)

    labels["cli"] = ttk.Label(opts, text=tr("en", "cli"))
    labels["cli"].grid(row=5, column=0, sticky=tk.W, pady=3)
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

    btn_cli = ttk.Button(opts, text=tr("en", "browse"), command=browse_cli)
    btn_cli.grid(row=5, column=3, sticky=tk.W, pady=3)
    browse_buttons.append(btn_cli)

    labels["language"] = ttk.Label(opts, text=tr("en", "language"))
    labels["language"].grid(row=6, column=0, sticky=tk.W, pady=3)
    lang_box = ttk.Combobox(
        opts,
        textvariable=lang_var,
        values=tuple(name for _code, name in LANGUAGE_CHOICES),
        width=14,
        state="readonly",
    )
    lang_box.grid(row=6, column=1, sticky=tk.W, padx=6, pady=3)

    hint_label = ttk.Label(main, text=tr("en", "hint"), wraplength=820, justify=tk.LEFT)
    hint_label.pack(anchor=tk.W, pady=(6, 0))

    preview_after = tk.BooleanVar(value=True)
    chk_preview = ttk.Checkbutton(main, text=tr("en", "preview_after"), variable=preview_after)
    chk_preview.pack(anchor=tk.W, pady=(6, 0))

    buttons = ttk.Frame(main)
    buttons.pack(fill=tk.X, pady=(8, 0))
    status_var = tk.StringVar(value=tr("en", "ready"))
    status_key = {"key": "ready", "fmt": {}}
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
            language=lang_state["lang"],
            ntc_cli=ent_cli.get(),
            open_preview_after_pack=bool(preview_after.get()),
        )

    def set_status(key: str, **fmt: object) -> None:
        status_key["key"] = key
        status_key["fmt"] = fmt
        status_var.set(tr(lang_state["lang"], key, **fmt))

    def set_busy(flag: bool, key: str, **fmt: object) -> None:
        busy["flag"] = flag
        set_status(key, **fmt)
        state = tk.DISABLED if flag else tk.NORMAL
        for child in buttons.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass

    def start_job(kind: str) -> None:
        if busy["flag"]:
            messagebox.showinfo("NTC-Trainer", tr(lang_state["lang"], "busy"))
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

        lang = lang_state["lang"]
        set_busy(True, "running" if kind == "pack" else "opening")
        append_log("\n=== " + tr(lang, "job_pack" if kind == "pack" else "job_preview") + " ===\n")
        append_log(tr(lang, "argv") + ": " + " ".join(argv) + "\n")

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
                    set_busy(False, "done_pack" if kind == "pack" else "done_preview")
                    if kind == "pack" and values.open_preview_after_pack:
                        # cli already opened preview when --preview was passed
                        pass
                    elif kind == "pack":
                        ent_pkg.delete(0, tk.END)
                        ent_pkg.insert(0, values.out_dir.strip())
                else:
                    set_busy(False, "failed", code=code)
                    messagebox.showerror(
                        "NTC-Trainer", tr(lang_state["lang"], "failed_box", code=code)
                    )

            root.after(0, done)

        threading.Thread(target=worker, daemon=True).start()

    btn_start = ttk.Button(buttons, text=tr("en", "start"), command=lambda: start_job("pack"))
    btn_start.pack(side=tk.LEFT, padx=(0, 8))
    btn_preview = ttk.Button(buttons, text=tr("en", "open_preview"), command=lambda: start_job("preview"))
    btn_preview.pack(side=tk.LEFT, padx=(0, 8))

    def clear_log() -> None:
        log_text.delete("1.0", tk.END)

    btn_clear = ttk.Button(buttons, text=tr("en", "clear_log"), command=clear_log)
    btn_clear.pack(side=tk.LEFT)

    # Show resolved tools for reassurance
    try:
        from ntc_trainer.backends.ntc_cli import find_ntc_cli
        from ntc_trainer.preview_host import find_preview_vk

        cli = find_ntc_cli(None)
        prev = find_preview_vk(None)
        append_log(tr(lang_state["lang"], "resolved_cli", path=cli) + "\n")
        append_log(tr(lang_state["lang"], "resolved_prev", path=prev) + "\n")
    except Exception as e:
        append_log(tr(lang_state["lang"], "discovery", err=e) + "\n")

    def apply_language(_event: object = None) -> None:
        chosen = lang_var.get()
        lang = "en"
        for code, name in LANGUAGE_CHOICES:
            if name == chosen:
                lang = code
        lang_state["lang"] = lang
        dirs.configure(text=tr(lang, "directories"))
        opts.configure(text=tr(lang, "options"))
        log_frame.configure(text=tr(lang, "log"))
        for key, widget in labels.items():
            widget.configure(text=tr(lang, key))  # type: ignore[attr-defined]
        for btn in browse_buttons:
            btn.configure(text=tr(lang, "browse"))  # type: ignore[attr-defined]
        hint_label.configure(text=tr(lang, "hint"))
        chk_preview.configure(text=tr(lang, "preview_after"))
        btn_start.configure(text=tr(lang, "start"))
        btn_preview.configure(text=tr(lang, "open_preview"))
        btn_clear.configure(text=tr(lang, "clear_log"))
        status_var.set(tr(lang, str(status_key["key"]), **status_key["fmt"]))  # type: ignore[arg-type]

    lang_box.bind("<<ComboboxSelected>>", apply_language)
    apply_language()

    drain_log()
    root.mainloop()


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    initial = "en"
    if "--language" in args:
        i = args.index("--language")
        if i + 1 < len(args):
            initial = args[i + 1]
    launch_gui(initial)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
