#!/usr/bin/env python3
"""Return live NVIDIA GPU telemetry as JSON for AI agents."""
import json
import sys

try:
    import pynvml
except ImportError:
    print(json.dumps({"error": "nvidia-ml-py not installed"}))
    sys.exit(1)


def get_gpu_status() -> dict:
    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        gpus = []
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            gpus.append(
                {
                    "index": idx,
                    "name": name,
                    "vram_total_gb": round(mem.total / (1024**3), 2),
                    "vram_used_gb": round(mem.used / (1024**3), 2),
                    "vram_free_gb": round(mem.free / (1024**3), 2),
                    "gpu_util_pct": util.gpu,
                    "temp_c": temp,
                }
            )
        return {"gpu_count": count, "gpus": gpus}
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    print(json.dumps(get_gpu_status(), indent=2))
