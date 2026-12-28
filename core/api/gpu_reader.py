"""How busy this machine's NVIDIA GPUs are, asked of `nvidia-smi`; nothing on a machine without it."""

import shutil
import threading
import subprocess
from time import monotonic

from core.api.api_schema import GpuStatus

FIELDS = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
TIMEOUT_SECONDS = 5
REUSE_SECONDS = 5


def number(text: str) -> float | None:
    """nvidia-smi writes `[N/A]` for what a device does not measure."""
    try:
        return float(text)
    except ValueError:
        return None


class GpuReader:
    """Keeps the last answer for a few seconds, so several open pages cost one call."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.asked: float | None = None
        self.answer: list[GpuStatus] = []

    def read(self) -> list[GpuStatus]:
        with self.lock:
            if self.asked is None or monotonic() - self.asked >= REUSE_SECONDS:
                self.answer, self.asked = self._ask(), monotonic()
            return self.answer

    def _ask(self) -> list[GpuStatus]:
        program = shutil.which("nvidia-smi")
        if program is None:
            return []
        try:
            answer = subprocess.run([program, f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=TIMEOUT_SECONDS, check=True)
        except (subprocess.SubprocessError, OSError):
            return []
        rows = [[cell.strip() for cell in line.split(",")] for line in answer.stdout.splitlines() if line.strip()]
        return [GpuStatus(index=int(row[0]), name=row[1], utilization=number(row[2]), memory_used_mib=number(row[3]),
                          memory_total_mib=number(row[4]), temperature=number(row[5]), power_watts=number(row[6]),
                          power_limit_watts=number(row[7])) for row in rows]
