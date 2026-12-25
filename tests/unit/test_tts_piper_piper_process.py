"""`tts_piper` modeling/tts/piper_process.py: the command each Piper call runs, and the error a failed one raises."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from modeling.tts import piper_process


@pytest.fixture
def interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piper_process, "get_settings", lambda: SimpleNamespace(PIPER_PYTHON=sys.executable))


def test_code_replaces_the_module_and_gets_its_arguments(interpreter: None, tmp_path: Path) -> None:
    piper_process.run(["some.module", "--flag", "x"], tmp_path / "log", code="import sys; print(sys.argv[1:])")
    assert (tmp_path / "log").read_text().strip() == "['--flag', 'x']"


def test_export_selects_the_older_onnx_exporter(interpreter: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    train = tmp_path / "piper" / "train"
    train.mkdir(parents=True)
    (tmp_path / "piper" / "__init__.py").touch()
    (train / "__init__.py").touch()
    (train / "export_onnx.py").write_text("import sys, torch\nassert __name__ == '__main__'\n"
                                          "open(sys.argv[sys.argv.index('--output-file') + 1], 'w').write(str(torch.onnx.export()))\n")
    (tmp_path / "torch.py").write_text("from types import SimpleNamespace\nonnx = SimpleNamespace(export=lambda **options: options)\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    piper_process.export(tmp_path / "model.ckpt", tmp_path / "voice.onnx", tmp_path / "log")
    assert (tmp_path / "voice.onnx").read_text() == "{'dynamo': False}"


def test_a_failed_run_quotes_its_log(interpreter: None, tmp_path: Path) -> None:
    with pytest.raises(piper_process.PiperFailed, match="no_such_module exited with 1"):
        piper_process.run(["no_such_module"], tmp_path / "log")
