# NTC neural package format (format_version = 1)

## Overview

An **NTC package** is a directory that contains at least:

- `manifest.json`: the manifest (human-readable JSON)
- `data/*.ntc`: the real compressed payload written by an external NTC training tool such as `ntc-cli` (present only when real compression succeeds)

The `kind` field is fixed to `"ntc"`, and shares the same manifest approach as an NS package (`kind=ns`).

## Manifest fields

| Field | Meaning |
|------|------|
| `format_version` | Currently `1` |
| `kind` | Must be `"ntc"` |
| `created_utc` | UTC timestamp |
| `tool` | Name and version of the tool that wrote the package |
| `packaging_test_only` | `true` means discovery/manifest/packaging round-trip only, **not** a neural compression result |
| `source_textures[]` | Source textures being replaced: relative path, role, color space, `sha256` |
| `groups[]` | Grouped by material; each group may correspond to one `.ntc` |
| `io` | Input and output meaning (UV/latent -> reconstructed channels) |
| `test_vectors[]` | Vectors the checker can recompute: source content hashes and, for real compression, decompressed texels |

### groups[] fields

- `name`: group name
- `textures[]`: source textures in this group
- `package_file`: `.ntc` path relative to the package root; may be `null` for a packaging test
- `latent`: latent grid shape (filled from `ntc-cli --describe` after real compression)
- `network`: decode-network description (the weights are inside the `.ntc`)
- `compression`:
  - `backend` / `backend_command`
  - `graphics_api`: `vulkan` or `dx12`, the API explicitly passed to `ntc-cli`
  - `bits_per_pixel`
  - `is_real_compression`
  - `is_packaging_test_only`

## Test vectors

### `kind = content_hash`

The checker recomputes SHA-256 of the source files and compares it with the manifest. The tolerance fields `atol`/`rtol` do not apply to hashes and are recorded as 0.

### `kind = decompressed_texel`

Written for every group after real compression. The tool decompresses the group payload with the external `ntc-cli`:

```text
ntc-cli --loadCompressed=<group>.ntc --decompress --saveImages=<dir> --bcFormat=none --imageFormat=bmp --vk
```

(`--dx12` instead of `--vk` when `--graphics-api dx12` was selected.) `--bcFormat=none` saves the neural reconstruction without a second BCn encoding step.

For each texture in the group, fixed texels of mip level 0 are sampled at these positions, given as fractions of `(width - 1, height - 1)`: `(0, 0)`, `(1, 0)`, `(0, 1)`, `(1, 1)`, `(0.5, 0.5)`, `(0.25, 0.75)`. Duplicate positions on very small textures are dropped.

| Field | Meaning |
|------|------|
| `name` | `decompressed:<group>:<texture path>:<x>,<y>` |
| `group` | Group name |
| `package_file` | Payload to decompress, relative to the package root |
| `texture` | Source texture path, identifies which decompressed image to read |
| `texture_role` | Role used as the decompressed image name |
| `mip` | Always `0` |
| `x`, `y` | Texel coordinates, origin at the top-left |
| `width`, `height` | Decompressed image size |
| `channels` | Channel names of `expected`, for example `["R", "G", "B"]`; `A` is included only if alpha is not 255 everywhere |
| `expected` | Decompressed 8-bit channel values, integers 0..255 |
| `value_encoding` | `"unorm8"` |
| `decompression` | Backend, graphics API, BCn format and image format used to produce the values |
| `atol` | Absolute tolerance in 8-bit levels (default `2`) |
| `rtol` | Relative tolerance (default `0`) |

The checker decompresses the payload again into a temporary directory, reads the same texel, and passes the vector when every channel satisfies `abs(actual - expected) <= atol + rtol * abs(expected)`.

Failure cases:

- `ntc-cli` cannot be found: every numeric vector of that payload fails.
- Decompression fails or the payload is missing: the numeric vectors fail.
- A group with `is_real_compression = true` has no `decompressed_texel` vectors: the check fails.

Packaging-test packages (`packaging_test_only = true`) contain only content-hash vectors and need no decompression tool.

## Prohibited

- Do not write a fake `.ntc` when the backend is unavailable.
- Do not record fake decompressed values when decompression is unavailable.
- Do not put NVIDIA RTXNTC SDK source or binaries in this repository; call only an installed `ntc-cli`.
