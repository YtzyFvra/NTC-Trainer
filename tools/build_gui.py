"""Build the Windows GUI executable with PyInstaller (onedir).

Run from the repository root on a machine that has PyInstaller and tkinter:

    python tools/build_gui.py

The script writes dist/NTC-Trainer-GUI/. It does NOT copy NVIDIA ntc-cli binaries;
the release packaging step places those next to the exe on the local machine only.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    dist = root / "dist" / "NTC-Trainer-GUI"
    work = root / "build" / "pyinstaller-gui"
    if dist.exists():
        shutil.rmtree(dist)
    if work.exists():
        shutil.rmtree(work)

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "NTC-Trainer-GUI",
        "--distpath",
        str(root / "dist"),
        "--workpath",
        str(work),
        "--specpath",
        str(work),
        "--collect-all",
        "ntc_trainer",
        str(root / "ntc_trainer" / "gui.py"),
    ]
    print("running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(root))
    if proc.returncode != 0:
        return int(proc.returncode)

    exe = dist / "NTC-Trainer-GUI.exe"
    if not exe.is_file():
        # onedir layout: dist/NTC-Trainer-GUI/NTC-Trainer-GUI.exe
        exe = root / "dist" / "NTC-Trainer-GUI" / "NTC-Trainer-GUI.exe"
    if not exe.is_file():
        print("error: GUI exe not found after PyInstaller", file=sys.stderr)
        return 1
    print(f"built: {exe}", flush=True)
    readme = exe.parent / "README-GUI.txt"
    readme.write_text(
        "NTC-Trainer GUI\n"
        "================\n"
        "\n"
        "1. Place NVIDIA ntc-cli.exe (and its DLLs) in the bin\\ folder next to this exe.\n"
        "2. Place ntc-trainer-preview-vk.exe under preview_vk\\bin\\.\n"
        "3. Double-click NTC-Trainer-GUI.exe.\n"
        "\n"
        "This repository does not redistribute NVIDIA SDK binaries.\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
