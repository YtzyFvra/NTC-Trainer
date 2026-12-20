# NTC-Trainer

A simple one-command Python tool for players and developers. Point it at a mod directory. It discovers and groups the textures (including DDS), converts formats that `ntc-cli` cannot read, calls an externally installed NTC training tool such as `ntc-cli`, writes an **NTC neural package**, and verifies content hashes plus decompressed mip-0 test vectors.

This repository covers the package format and the training/export step.

## Requirements

- Python 3.10+
- For **DDS / BMP sources**: [Pillow](https://pypi.org/project/pillow/) (`pip install pillow`). If a mod contains DDS and Pillow is missing or cannot decode a file, the command fails with a clear error and does not invent pixel data.
- For **real compression** and for **checking numeric test vectors**: an installed NVIDIA NTC command-line tool `ntc-cli`. Do not copy the SDK into this repository.
  - Set the path with the environment variable `NTC_CLI` or the `--ntc-cli` option, or put `ntc-cli` on `PATH`.

## One-click usage

One command discovers textures under a mod directory, groups them, converts DDS when needed, compresses with Vulkan by default, writes the package to `--out-dir` (never into the mod tree), and runs the package checker:

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\MyMod-ntc" --bits-per-pixel 5
```

With an explicit `ntc-cli` path:

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\MyMod-ntc" --ntc-cli "C:\Tools\ntc\ntc-cli.exe" --graphics-api vulkan
```

After a successful write the checker runs automatically. Pass `--skip-check` only if you want to defer verification. If conversion, compression, vector capture, or the checker fails, the command exits with a non-zero code. On compression failure the manifest is not written; the tool never records fake decompressed values.

### Graphics API

The graphics API is chosen explicitly with `--graphics-api`:

- `vulkan` (default): passes `--vk` to `ntc-cli`.
- `dx12`: passes `--dx12` to `ntc-cli`.

The API is never guessed from the path of the executable, and DX12 is never selected silently. The chosen API is recorded per group as `compression.graphics_api`.

Discovery only (does not write a package):

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\unused" --dry-run-discover
```

If the backend is unavailable and you only want to exercise discovery, the manifest, and a packaging round trip (**explicitly marked as a packaging test, not a compression result**):

```bat
python -m ntc_trainer --mod-dir ".\tests\fixtures\synthetic_mod" --out-dir ".\out-packaging-test" --packaging-test-only
```

Check a package separately:

```bat
python -m ntc_trainer.check .\out-packaging-test --mod-dir .\tests\fixtures\synthetic_mod
```

Check a real compressed package, including numeric test vectors (needs `ntc-cli`):

```bat
python -m ntc_trainer.check "D:\Out\MyMod-ntc" --mod-dir "D:\Mods\MyMod" --ntc-cli "C:\Tools\ntc\ntc-cli.exe"
```

The checker verifies the source content hashes and, for `decompressed_texel` vectors, decompresses each `.ntc` payload again and compares the sampled texels with the recorded values within `atol`/`rtol`. If a package has numeric vectors and `ntc-cli` is not available, the check **fails**. A real compressed group without numeric vectors also fails.

## Texture discovery and grouping

Supported source extensions: `.png`, `.tga`, `.jpg`, `.jpeg`, `.exr`, `.bmp`, `.dds`.

Textures are grouped by relative directory plus filename prefix. The suffix identifies the role, for example:

- `SomeMat_BaseColor.png` -> group `SomeMat`, role BaseColor (sRGB)
- `SomeMat_Normal.png` -> Normal (linear)
- `SomeMat_ORM.png` -> ORM (linear)
- Skyrim-style short suffixes: `_B` / `_D` (BaseColor), `_N` (Normal), `_EM` / `_E` (Emissive), `_G` (Gloss)
- Also recognized: `BaseColorDiffuse`, `NormalCombined`, `Metallic` / `Metallic_e`, and common long names (`albedo`, `roughness`, …)

Single-letter Skyrim suffixes require a separator (`_` or `-`) before the letter so `bannerN` is not treated as Normal. Plain unsuffixed names such as `banner` or `1` default to BaseColor (classic Skyrim diffuse).

Two extra joins are applied only when the pairing is supported:

- A map such as `cuirass2_b_n` joins `cuirass2` when that diffuse is in the same directory and the image sizes match.
- A directory that contains exactly two textures, one BaseColor and one Normal, joins them when the sizes match and the normal prefix is a leading part of the diffuse name followed by a digit or separator, for example `guar_n` with `guar4-bandedguarcharger`. Different sizes, such as `xelhood_n` and `xelhood_variant1`, stay separate. Textures are not merged merely because they share a folder.

DDS (including common BC1/BC3/BC5/BC7) is decoded with Pillow and written as PNG under the package work directory before `ntc-cli` runs. Source hashes in the package still refer to the original files.

An unrecognized suffix is recorded as `Unknown` and still enters the group.

## Package format

See [docs/package-format.md](docs/package-format.md). The manifest uses `kind=ntc`, and shares the same manifest approach as `kind=ns` in the NS repository.

## Backend policy

Training/compression is a **replaceable backend**. The first version includes an `ntc-cli` backend:

- If the backend is unavailable, the command **fails** with a non-zero exit code.
- It **never** writes a fake result as a real compressed package.
- It **never** records fake decompressed values.
- On success, the manifest records `backend`, the full command line, `graphics_api`, and `bits_per_pixel`.

The generated `manifest.json` contains no machine-specific absolute paths: the mod directory is not recorded, and `backend_command` stores the tool name `ntc-cli` with paths relative to the package root.

Each texture gets a unique `ntc_texture_name` based on its source file name, so two textures with the same role in one group stay distinguishable in the decompressed output.

## Training controls (VRAM / batch)

These flags are forwarded to external `ntc-cli` when set. Omit them to keep the tool defaults.

| Flag | ntc-cli option | Meaning |
|------|----------------|---------|
| `--k-pixels-per-batch` | `--kPixelsPerBatch` | Kilopixels per training step on the GPU path. Larger values use more video memory; lower this if compression runs out of VRAM. |
| `--training-steps` | `--trainingSteps` | Total training steps |
| `--steps-per-iteration` | `--stepsPerIteration` | Steps between progress reports |
| `--grid-size-scale` | `--gridSizeScale` | Latent grid scale (omit for automatic search) |
| `--num-features` | `--numFeatures` | Latent feature count (omit for automatic search) |
| `--grid-learning-rate` | `--gridLearningRate` | Feature-grid learning rate |
| `--network-learning-rate` | `--networkLearningRate` | MLP learning rate |
| `--adapter` | `--adapter` | Graphics adapter index |

Invalid or unreasonably large values fail with a clear error before compression starts.

## Material preview (Vulkan)

The material preview window is built in this repository under `preview_vk/`. `python -m ntc_trainer preview` launches `preview_vk/bin/ntc-trainer-preview-vk.exe`, a Win32 + Vulkan presenter. It does not open a Tkinter window, and it does not need a separate preview program.

The window has three panes: reference, MLP decompressed output, and residual. The Settings panel shows Current Loss, Min Loss, step, and training state, and it lets you change `kPixelsPerBatch` and the other compression fields. **Apply / Recompress** runs external `ntc-cli` with the panel values, including `--kPixelsPerBatch`.

When the package does not store a training loss history, Current Loss is the reconstruction MSE between the reference texture and the decompressed MLP result. Viewing an already compressed material leaves Training OFF.

```bat
set NTC_CLI=C:\path\to\ntc-cli.exe
python -m ntc_trainer preview --package OUT_DIR --mod-dir MOD_DIR --ntc-cli %NTC_CLI%
```

Optional: `--group`, `--texture`, `--screenshot PATH`, `--auto-close-ms N`. `--preview-vk PATH` or `NTC_PREVIEW_VK` can override the bundled presenter; leave them unset to use the one in this repository.

Or pack and then preview:

```bat
python -m ntc_trainer --mod-dir MOD_DIR --out-dir OUT_DIR --preview
```

To rebuild the presenter on Windows, install Visual Studio with the C++ toolset and run `preview_vk\build.bat`. The script uses the Khronos Vulkan headers in `preview_vk/third_party` and the system `vulkan-1.dll`. CLI flags such as `--k-pixels-per-batch` still control one-click `ntc-cli` packaging. This repository does not vendor NVIDIA SDK source or binaries.

## Tests (no GPU required for most)

```bat
python -m unittest discover -s tests -v
```

Tests use the synthetic textures under `tests/fixtures/synthetic_mod`. They do not include game or mod assets. Real compression and numeric-vector checks need a GPU and an external `ntc-cli`. DDS conversion tests need Pillow.

Local experiment outputs can go under `runs/` (gitignored).


## Desktop GUI (Windows)

A tkinter GUI is included for users who prefer not to use the command line:

```bash
python -m ntc_trainer gui
```

Or build a double-clickable Windows executable (requires PyInstaller):

```bash
python tools/build_gui.py
```

The GUI lets you browse the mod directory and output directory, edit compress
options (including kPixelsPerBatch for VRAM control), start packing with the
same pipeline as `python -m ntc_trainer`, and open the Vulkan three-pane preview
for a finished package. Defaults match the CLI where applicable; kPixelsPerBatch
defaults to 64 in the form as a practical VRAM starting point.

The build does **not** bundle NVIDIA ntc-cli or its DLLs. For a local release
folder, place ntc-cli.exe (and libntc.dll, dstorage.dll, dstoragecore.dll)
in a bin/ directory next to the GUI exe, and place ntc-trainer-preview-vk.exe
under preview_vk/bin/. The GUI resolves those sidecars automatically when the
optional ntc-cli path field is left blank.

## License

GPL-3.0 (see `LICENSE`). Do not add NVIDIA SDK source or binaries to this repository.
