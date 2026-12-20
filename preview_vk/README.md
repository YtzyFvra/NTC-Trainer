# In-repo Vulkan material preview

Builds `bin/ntc-trainer-preview-vk.exe`, a small Win32 + Vulkan presenter used by
`python -m ntc_trainer preview`.

## What it shows

- Left: reference / ground-truth texture
- Middle: decompressed NTC (MLP) result from external `ntc-cli`
- Right: residual (amplified absolute difference)
- Settings panel: current/min loss, step, learning rate, residual amp,
  `kPixelsPerBatch`, `trainingSteps`, `bitsPerPixel`, network LR

## Build (Windows)

Requirements: MSVC, system `vulkan-1.dll` (GPU driver), and a `vulkan-1.lib`
import library on the linker path (Khronos / Vulkan SDK style).

```bat
preview_vk\build.bat
```

## Notes

- Third-party: Khronos Vulkan-Headers (Apache-2.0) under `third_party/vulkan-headers`,
  and `stb_image.h` (public domain / MIT).
- This tree does **not** include NVIDIA NTC SDK source or binaries.
- Compression and decompression still use an externally installed `ntc-cli`.
