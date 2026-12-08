"""Phase 0 environment verification script for NEXUS-LLM.

Checks Python environment, virtual environment status, disk/RAM capacity,
PyTorch CUDA availability (with a real GPU tensor test), and audio I/O devices.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import sys


def check_memory_and_disk() -> None:
    """Print available RAM and disk space on the workspace drive."""
    disk = shutil.disk_usage(".")
    print(f"Workspace     : {os.getcwd()}")
    print(f"Disk Free     : {disk.free / 1e9:.2f} GB / {disk.total / 1e9:.2f} GB")

    if platform.system() == "Windows":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(MemoryStatusEx)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        print(
            f"System RAM    : {mem.ullAvailPhys / 1024**3:.2f} GiB free / "
            f"{mem.ullTotalPhys / 1024**3:.2f} GiB total ({mem.dwMemoryLoad}% load)"
        )


def check_python() -> None:
    """Print Python version and whether running inside a virtual environment."""
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"OS            : {platform.platform()}")
    print(f"Python        : {platform.python_version()} ({sys.executable})")
    print(f"In venv       : {in_venv}")


def check_pytorch() -> bool:
    """Check PyTorch installation and execute a small CUDA tensor operation."""
    try:
        import torch
    except ImportError:
        print("PyTorch       : NOT INSTALLED")
        return False

    print(f"PyTorch       : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available: {cuda_ok}")
    if not cuda_ok:
        return False

    print(f"CUDA device   : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch CUDA  : {torch.version.cuda}")

    # Run a real GPU tensor matmul to confirm the kernel executes without error.
    a = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    b = torch.randn((512, 512), device="cuda", dtype=torch.float32)
    c = a @ b
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated() / 1024**2
    print(f"GPU tensor OK : result shape={tuple(c.shape)}, peak_allocated={peak_mb:.2f} MiB")
    return True


def check_audio() -> bool:
    """Check sounddevice installation and list available audio devices."""
    try:
        import sounddevice as sd
    except ImportError:
        print("Audio (sd)    : sounddevice NOT INSTALLED")
        if platform.system() == "Windows":
            in_devs = ctypes.windll.winmm.waveInGetNumDevs()
            out_devs = ctypes.windll.winmm.waveOutGetNumDevs()
            print(f"WinMM fallback: {in_devs} input(s), {out_devs} output(s) detected")
        return False

    devices = sd.query_devices()
    input_devs = [d for d in devices if d["max_input_channels"] > 0]
    output_devs = [d for d in devices if d["max_output_channels"] > 0]
    print(f"Audio (sd)    : {len(input_devs)} input(s), {len(output_devs)} output(s)")
    default_in, default_out = sd.default.device
    print(f"Default I/O   : input index={default_in}, output index={default_out}")
    return len(input_devs) > 0 and len(output_devs) > 0


def main() -> int:
    print("=== NEXUS-LLM Phase 0 Environment Verification ===")
    check_python()
    check_memory_and_disk()
    gpu_ok = check_pytorch()
    audio_ok = check_audio()
    print("==================================================")
    if not gpu_ok or not audio_ok:
        print("STATUS: Incomplete — install missing dependencies and re-run.")
        return 1
    print("STATUS: Phase 0 checks PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
