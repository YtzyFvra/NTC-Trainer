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

Requirements: Visual Studio with the C++ toolset, and the system `vulkan-1.dll` from a GPU driver. If `VULKAN_SDK` points at a Vulkan SDK, the script links that `vulkan-1.lib`. Otherwise it builds an import library from the system `vulkan-1.dll`.

```bat
preview_vk\build.bat
```

## Notes

- Third-party: Khronos Vulkan-Headers (Apache-2.0) under `third_party/vulkan-headers`,
  and `stb_image.h` (public domain / MIT).
- This tree does **not** include NVIDIA NTC SDK source or binaries.
- Compression and decompression still use an externally installed `ntc-cli`.
