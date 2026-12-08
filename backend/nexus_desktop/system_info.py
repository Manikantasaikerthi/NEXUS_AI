"""Tier 0 read-only local system metrics (CPU, RAM, battery, GPU VRAM)."""

from __future__ import annotations

from typing import Any

import psutil
import torch


def get_system_status() -> dict[str, Any]:
    """Return read-only CPU, RAM, battery, and optional CUDA VRAM metrics."""
    vm = psutil.virtual_memory()
    cpu_pct = psutil.cpu_percent(interval=0.1)
    battery = psutil.sensors_battery()

    status: dict[str, Any] = {
        "cpu_percent": round(cpu_pct, 1),
        "ram_used_gib": round(vm.used / 1024**3, 2),
        "ram_total_gib": round(vm.total / 1024**3, 2),
        "ram_percent": round(vm.percent, 1),
        "battery_percent": round(battery.percent, 1) if battery else None,
        "power_plugged": bool(battery.power_plugged) if battery else None,
    }

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        status["gpu_name"] = torch.cuda.get_device_name(0)
        status["vram_free_gib"] = round(free_b / 1024**3, 2)
        status["vram_total_gib"] = round(total_b / 1024**3, 2)

    return status
