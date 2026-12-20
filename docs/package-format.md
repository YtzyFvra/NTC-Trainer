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
| `test_vectors[]` | Vectors the checker can recompute (in this version, mainly content hashes) |

### groups[] fields

- `name`: group name
- `textures[]`: source textures in this group
- `package_file`: `.ntc` path relative to the package root; may be `null` for a packaging test
- `latent`: latent grid shape (filled from `ntc-cli --describe` after real compression)
- `network`: decode-network description (the weights are inside the `.ntc`)
- `compression`:
  - `backend` / `backend_command`
  - `bits_per_pixel`
  - `is_real_compression`
  - `is_packaging_test_only`

## Test vectors

In this version, `test_vectors` mainly use `kind=content_hash`: the checker recomputes SHA-256 of the source files and compares it with the manifest. The tolerance fields `atol`/`rtol` do not apply to hashes and are recorded as 0.

## Prohibited

- Do not write a fake `.ntc` when the backend is unavailable.
- Do not put NVIDIA RTXNTC SDK source or binaries in this repository; call only an installed `ntc-cli`.
