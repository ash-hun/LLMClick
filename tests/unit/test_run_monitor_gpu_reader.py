"""`run_monitor`: GPU figures from nvidia-smi, which is never really called here."""

import subprocess
from typing import Any

import pytest

from core.api.gpu_reader import GpuReader
from core.api import gpu_reader


def test_figures_missing_values_and_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def answer(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "0, NVIDIA A100-SXM4-80GB, 97, 62669, 81920, 64, 310.25, 400.00\n1, Orin, [N/A], 10, 20, 40, [N/A], [N/A]\n", "")

    monkeypatch.setattr(gpu_reader.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(gpu_reader.subprocess, "run", answer)
    reader = GpuReader()
    first, second = reader.read()
    assert (first.name, first.utilization, first.memory_total_mib, first.power_watts) == ("NVIDIA A100-SXM4-80GB", 97, 81920, 310.25)
    assert second.utilization is None and second.power_limit_watts is None and second.temperature == 40
    reader.read()
    assert len(calls) == 1


def test_no_program_or_no_answer_is_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    def hang(command: list[str], **options: Any) -> None:
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(gpu_reader.shutil, "which", lambda name: None)
    assert GpuReader().read() == []
    monkeypatch.setattr(gpu_reader.shutil, "which", lambda name: name)
    monkeypatch.setattr(gpu_reader.subprocess, "run", hang)
    assert GpuReader().read() == []
