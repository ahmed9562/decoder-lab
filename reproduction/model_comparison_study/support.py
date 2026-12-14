"""Process cleanup and sampled GPU telemetry; shared measurement helpers."""

import csv
import os
import signal
import subprocess
import time
from pathlib import Path


def stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=15)


def telemetry(path, stop):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "unix_time",
                "index",
                "uuid",
                "memory_used_mib",
                "memory_total_mib",
                "utilization_gpu_percent",
                "sm_clock_mhz",
            ]
        )
        while not stop.is_set():
            try:
                sample = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if sample.returncode == 0:
                    for row in csv.reader(sample.stdout.splitlines()):
                        writer.writerow([time.time(), *[item.strip() for item in row]])
                    stream.flush()
            except (OSError, subprocess.TimeoutExpired):
                pass
            stop.wait(1)
