# NTC-Trainer

A simple one-command Python tool for players and developers. Point it at a mod directory. It discovers and groups the textures, calls an externally installed NTC training tool such as `ntc-cli`, and writes an **NTC neural package** that a runtime can load.

This repository covers the package format and the training/export step.

## Requirements

- Python 3.10+ (standard library only; no required third-party packages)
- For **real compression** and for **checking numeric test vectors**: an installed NVIDIA NTC command-line tool `ntc-cli`. Do not copy the SDK into this repository.
  - Set the path with the environment variable `NTC_CLI` or the `--ntc-cli` option, or put `ntc-cli` on `PATH`.

## One command

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\MyMod-ntc" --bits-per-pixel 5
```

After compression, each group payload is decompressed again with `ntc-cli` and numeric test vectors are recorded for fixed texels. If decompression fails, the command exits with a non-zero code and does not write the manifest.

### Graphics API

The graphics API is chosen explicitly with `--graphics-api`:

- `vulkan` (default): passes `--vk` to `ntc-cli`.
- `dx12`: passes `--dx12` to `ntc-cli`.

The API is never guessed from the path of the executable, and DX12 is never selected silently. The chosen API is recorded per group as `compression.graphics_api`.

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\MyMod-ntc" --ntc-cli "C:\Tools\ntc\ntc-cli.exe" --graphics-api vulkan
```

Discovery only (does not write a package):

```bat
python -m ntc_trainer --mod-dir "D:\Mods\MyMod" --out-dir "D:\Out\unused" --dry-run-discover
```

If the backend is unavailable and you only want to exercise discovery, the manifest, and a packaging round trip (**explicitly marked as a packaging test, not a compression result**):

```bat
python -m ntc_trainer --mod-dir ".\tests\fixtures\synthetic_mod" --out-dir ".\out-packaging-test" --packaging-test-only
```

Check a package:

```bat
python -m ntc_trainer.check .\out-packaging-test --mod-dir .\tests\fixtures\synthetic_mod
```

Check a real compressed package, including numeric test vectors (needs `ntc-cli`):

```bat
python -m ntc_trainer.check "D:\Out\MyMod-ntc" --mod-dir "D:\Mods\MyMod" --ntc-cli "C:\Tools\ntc\ntc-cli.exe"
```

The checker verifies the source content hashes and, for `decompressed_texel` vectors, decompresses each `.ntc` payload again and compares the sampled texels with the recorded values within `atol`/`rtol`. If a package has numeric vectors and `ntc-cli` is not available, the check **fails**. A real compressed group without numeric vectors also fails.

## Texture grouping (first version)

Textures are grouped by relative directory plus filename prefix. The suffix identifies the role, for example:

- `SomeMat_BaseColor.png` -> group `SomeMat`, role BaseColor (sRGB)
- `SomeMat_Normal.png` -> Normal (linear)
- `SomeMat_ORM.png` -> ORM (linear)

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

## Tests (no GPU required)

```bat
python -m unittest discover -s tests -v
```

Tests use the synthetic textures under `tests/fixtures/synthetic_mod`. They do not include game or mod assets. Real compression and numeric-vector checks need a GPU and an external `ntc-cli`.

## License

GPL-3.0 (see `LICENSE`). Do not add NVIDIA SDK source or binaries to this repository.
