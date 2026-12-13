"""`data_synthetic` data/teacher_client.py: the Ollama, OpenAI-format, Anthropic and command line teachers speak their protocols and price calls."""

import io
import json
from typing import Any

import pytest

from data.teacher_client import Completion


def test_ollama_and_openai_teachers_speak_their_protocols(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    sent: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        sent.append((url, body, headers))
        if "/api/chat" in url:
            return {"message": {"content": "ollama says hi"}, "prompt_eval_count": 7, "eval_count": 3}
        return {"choices": [{"message": {"content": "openai says hi"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}

    monkeypatch.setattr(teacher_client, "post_json", fake_post)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    ollama = teacher_client.Ollama({"model": "qwen3.5:0.8b", "keep_alive": "5m"})
    done = ollama.complete([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.5, seed=1)
    assert done == Completion("ollama says hi", 7, 3, 0.0)
    assert sent[0][0] == "http://localhost:11434/api/chat" and sent[0][1]["options"] == {"temperature": 0.5, "num_predict": 10, "seed": 1}
    assert sent[0][1]["think"] is False and sent[0][1]["keep_alive"] == "5m"
    openai = teacher_client.OpenAIFormat({"model": "gpt-x", "base_url": "http://vllm:8000/v1/", "price": [1, 2]})
    done = openai.complete([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.5, seed=1)
    assert done.text == "openai says hi" and done.cost_usd == pytest.approx((7 * 1 + 3 * 2) / 1_000_000)
    assert sent[1][0] == "http://vllm:8000/v1/chat/completions" and sent[1][2]["authorization"] == "Bearer k"
    assert openai.identity() == {"name": "openai", "model": "gpt-x"}  # keys and prices are not identity
    assert sent[1][1]["max_tokens"] == 10 and sent[1][1]["temperature"] == 0.5
    reasoning = teacher_client.OpenAIFormat({"model": "gpt-r", "reasoning_effort": "low"})
    reasoning.complete([{"role": "user", "content": "hi"}], max_tokens=10, temperature=0.5, seed=1)
    assert sent[-1][1]["max_completion_tokens"] == 10 and sent[-1][1]["reasoning_effort"] == "low"
    assert "temperature" not in sent[-1][1] and "max_tokens" not in sent[-1][1]
    assert reasoning.identity() == {"name": "openai", "model": "gpt-r", "reasoning_effort": "low"}
    teacher_client.Ollama({"model": "m", "think": True}).complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0)
    assert sent[-1][1]["think"] is True and teacher_client.Ollama({"model": "m"}).identity() == {"name": "ollama", "model": "m", "think": False}


def test_teachers_return_the_reasoning_only_when_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    def fake_post(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
        if "/api/chat" in url:
            return {"message": {"content": "4", "thinking": "2 and 2"}, "prompt_eval_count": 1, "eval_count": 1}
        return {"choices": [{"message": {"content": "4", "reasoning_content": "two twos"}}], "usage": {}}

    monkeypatch.setattr(teacher_client, "post_json", fake_post)
    ask = {"max_tokens": 9, "temperature": 0.0, "seed": 0}
    ollama, openai = teacher_client.Ollama({"model": "m", "think": True}), teacher_client.OpenAIFormat({"model": "m"})
    assert ollama.complete([], **ask, reasoning=True).reasoning == "2 and 2" and ollama.complete([], **ask).reasoning == ""
    assert openai.complete([], **ask, reasoning=True).reasoning == "two twos" and openai.complete([], **ask).reasoning == ""
    with pytest.raises(ValueError, match="summarized thinking"):
        teacher_client.Claude({}).complete([], **ask, reasoning=True)


def test_the_local_teacher_splits_its_thinking_block(tiny_model: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    local = teacher_client.Local({"name": str(tiny_model), "architecture": "transformer", "device": "cpu"})
    backbone = local.load()
    monkeypatch.setattr(backbone, "generate", lambda *a, **k: [[backbone.token_ids("<think> 2 and 2 </think> 4")]])
    split = local.complete([{"role": "user", "content": "hi"}], max_tokens=9, temperature=0.0, seed=0, reasoning=True)
    assert (split.reasoning, split.text) == ("2 and 2", "4")
    assert local.complete([{"role": "user", "content": "hi"}], max_tokens=9, temperature=0.0, seed=0).reasoning == ""


def test_the_anthropic_teacher_uses_the_sdk_and_prices_the_call(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    class Usage:
        input_tokens, output_tokens = 100, 50

    class Block:
        type, text = "text", "claude says hi"

    class Response:
        stop_reason, content, usage = "end_turn", [Block()], Usage()

    class Messages:
        def create(self, **keys: Any) -> Response:
            assert keys["model"] == "claude-opus-5-5" and keys["system"] == "be brief" and keys["messages"][0]["role"] == "user"
            return Response()

    class Client:
        messages = Messages()

    teacher = teacher_client.Claude({})
    teacher.client = Client()
    done = teacher.complete([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], max_tokens=10, temperature=0.5, seed=1)
    assert done.text == "claude says hi" and done.cost_usd == pytest.approx(100 * 4 / 1_000_000 + 50 * 20 / 1_000_000)
    monkeypatch.setattr(io, "BytesIO", io.BytesIO)  # keep the import used


class Ran:
    """A fake `subprocess.run`: records the command and its input, answers with what the test queued."""

    def __init__(self, stdout: str, returncode: int = 0, stderr: str = "") -> None:
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr
        self.calls: list[tuple[list[str], str, dict[str, Any]]] = []

    def __call__(self, args: list[str], **keys: Any) -> Any:
        self.calls.append((args, keys.pop("input"), keys))
        return type("Done", (), {"returncode": self.returncode, "stdout": self.stdout, "stderr": self.stderr})()


def test_the_claude_cli_teacher_runs_one_tool_free_turn_and_reads_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    ran = Ran(json.dumps({"type": "result", "subtype": "success", "is_error": False, "result": "{\"task\": \"coding\"}", "total_cost_usd": 0.0025,
                          "usage": {"input_tokens": 2, "cache_creation_input_tokens": 599, "cache_read_input_tokens": 100, "output_tokens": 9}}))
    monkeypatch.setattr(teacher_client.subprocess, "run", ran)
    teacher = teacher_client.ClaudeCLI({"model": "opus", "effort": "low", "timeout": 30, "cwd": "/tmp/x"})
    done = teacher.complete([{"role": "system", "content": "JSON only."}, {"role": "user", "content": "label it"}], max_tokens=10, temperature=0.5, seed=1)
    assert done == Completion("{\"task\": \"coding\"}", 701, 9, 0.0025)
    args, prompt, keys = ran.calls[0]
    assert args[:4] == ["claude", "-p", "--output-format", "json"] and ("--model", "opus") == tuple(args[4:6]) and prompt == "label it"
    assert args[args.index("--tools") + 1] == "" and args[args.index("--system-prompt") + 1] == "JSON only." and "--effort" in args
    assert {"--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"} <= set(args) and args[args.index("--setting-sources") + 1] == ""
    assert keys["timeout"] == 30.0 and keys["cwd"] == "/tmp/x" and "shell" not in keys
    assert teacher.identity() == {"name": "claude_cli", "model": "opus", "effort": "low"}
    priced = teacher_client.ClaudeCLI({"model": "opus", "price": [4.0, 20.0]})
    assert priced.complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0).cost_usd == pytest.approx((701 * 4 + 9 * 20) / 1_000_000)
    with pytest.raises(ValueError, match="answer only"):
        teacher.complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0, reasoning=True)


def test_a_command_line_teacher_runs_in_an_empty_directory_of_its_own(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import os

    from data import teacher_client

    ran = Ran(json.dumps({"subtype": "success", "is_error": False, "result": "ok", "usage": {}}))
    monkeypatch.setattr(teacher_client.subprocess, "run", ran)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "CLAUDE.md").write_text("rules")
    teacher = teacher_client.ClaudeCLI({"model": "sonnet"})
    for _ in range(2):
        teacher.complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0)
    first, second = (call[2]["cwd"] for call in ran.calls)
    assert first == second and os.path.isdir(first) and os.listdir(first) == [] and first != str(tmp_path)
    assert teacher_client.CodexCLI({"model": "m"}).cwd() != first


def test_a_failing_claude_cli_call_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    monkeypatch.setattr(teacher_client.subprocess, "run", Ran(json.dumps({"subtype": "error_max_turns", "is_error": True, "result": "stopped"})))
    with pytest.raises(RuntimeError, match="error_max_turns"):
        teacher_client.ClaudeCLI({}).complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0)
    monkeypatch.setattr(teacher_client.subprocess, "run", Ran("", returncode=1, stderr="not logged in"))
    with pytest.raises(RuntimeError, match="exited with 1: not logged in"):
        teacher_client.ClaudeCLI({}).complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0)


def test_the_codex_cli_teacher_reads_the_last_message_and_the_usage_from_the_events(monkeypatch: pytest.MonkeyPatch) -> None:
    from data import teacher_client

    events = [{"type": "thread.started"}, {"type": "item.completed", "item": {"type": "reasoning", "text": "hmm"}},
              {"type": "item.completed", "item": {"type": "agent_message", "text": "direct"}},
              {"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 10, "output_tokens": 5}}]
    ran = Ran("\n".join(json.dumps(event) for event in events) + "\nnot json\n")
    monkeypatch.setattr(teacher_client.subprocess, "run", ran)
    teacher = teacher_client.CodexCLI({"model": "gpt-x", "reasoning_effort": "low", "price": [2.0, 10.0]})
    done = teacher.complete([{"role": "system", "content": "One word."}, {"role": "user", "content": "route it"}], max_tokens=10, temperature=0.5, seed=1)
    assert (done.text, done.input_tokens, done.output_tokens) == ("direct", 50, 5)
    assert done.cost_usd == pytest.approx((40 * 2 + 10 * 2 * 0.1 + 5 * 10) / 1_000_000)  # cached input at a tenth
    args, prompt, _ = ran.calls[0]
    assert args[0] in (teacher_client.CHATGPT_CODEX, "codex") or args[0].endswith("/codex")
    assert args[1:3] == ["exec", "--json"] and args[-1] == "-" and "read-only" in args and 'model_reasoning_effort="low"' in args
    assert "--ephemeral" in args and "--ignore-user-config" in args and 'approval_policy="never"' in args
    assert prompt == "One word.\n\nroute it" and teacher.identity() == {"name": "codex_cli", "model": "gpt-x", "reasoning_effort": "low"}
    monkeypatch.setattr(teacher_client.shutil, "which", lambda name: None)
    assert teacher_client.codex_command() == teacher_client.CHATGPT_CODEX
    assert teacher_client.CodexCLI({"command": "/opt/codex"}).identity() == {"name": "codex_cli", "model": ""}
    for failure in ({"type": "error", "message": "quota"}, {"type": "turn.failed", "error": {"message": "quota"}}):
        monkeypatch.setattr(teacher_client.subprocess, "run", Ran(json.dumps(failure)))
        with pytest.raises(RuntimeError, match="quota"):
            teacher.complete([{"role": "user", "content": "hi"}], max_tokens=1, temperature=0, seed=0)
