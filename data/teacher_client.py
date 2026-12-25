"""The models that write rows: six providers behind one `complete`, each reporting tokens and cost."""

import os
import json
import shutil
import tempfile
import threading
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.request import Request, urlopen

from core.recipe_registry import Registry

if TYPE_CHECKING:
    from evaluation.source_model import SourceExperiment

TEACHERS = Registry("teacher")
Message = dict[str, str]
MILLION = 1_000_000
CLI_LOCAL = {"command", "timeout", "cwd", "price"}  # where and how a command line tool runs: not what it answers
CHATGPT_CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"  # the ChatGPT desktop app's copy
CACHED_SHARE = 0.1  # what a cached input token costs against a fresh one on OpenAI's price list
# USD per million tokens (input, output) for the models a config is likely to name; others need `price` in the params.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-4-5": (1.0, 5.0),
}


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    reasoning: str = ""  # the model's thinking before `text`, when the caller asked for it and the provider returns it


class Teacher:
    """One provider. `identity` is what makes its output differ (it joins the stage fingerprints); `complete`
    is the only call that leaves the process."""
    name: ClassVar[str]

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params
        self.model = str(params.get("model", ""))
        price = params.get("price") or PRICES.get(self.model) or (0.0, 0.0)
        self.price = (float(price[0]), float(price[1]))

    def identity(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model, **{k: v for k, v in self.params.items() if k not in {"api_key_env", "price", "base_url"}}}

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.price[0] / MILLION + output_tokens * self.price[1] / MILLION

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        """The answer; with `reasoning`, the thinking before it as well (see each provider for where it comes from)."""
        raise NotImplementedError


def post_json(url: str, body: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    request = Request(url, data=json.dumps(body).encode(), headers={"content-type": "application/json", **headers}, method="POST")
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - the host comes from the config
        payload: dict[str, Any] = json.loads(response.read())
    return payload


@TEACHERS.register("ollama")
class Ollama(Teacher):
    """A local Ollama server through its native chat API (`base_url`, default http://localhost:11434). Thinking is
    off unless `think: true`: a thinking model (Qwen3, Qwen3.5) otherwise spends `max_tokens` on its reasoning and
    returns an empty answer."""
    name = "ollama"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__({"think": False, **params})  # explicit, so the identity says whether the model thought

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        base = str(self.params.get("base_url", "http://localhost:11434")).rstrip("/")
        body = {"model": self.model, "messages": messages, "stream": False, "think": bool(self.params["think"]),
                "options": {"temperature": temperature, "num_predict": max_tokens, "seed": seed},
                **({"keep_alive": self.params["keep_alive"]} if "keep_alive" in self.params else {})}
        payload = post_json(f"{base}/api/chat", body, {}, float(self.params.get("timeout", 600)))
        prompt, generated = int(payload.get("prompt_eval_count", 0)), int(payload.get("eval_count", 0))
        thinking = str(payload["message"].get("thinking") or "") if reasoning else ""
        return Completion(str(payload["message"]["content"]), prompt, generated, self.cost(prompt, generated), thinking)


@TEACHERS.register("openai")
class OpenAIFormat(Teacher):
    """Any server with the OpenAI chat-completions shape: OpenAI, vLLM, LM Studio, a gateway. The key comes from
    the environment variable `api_key_env` names (default OPENAI_API_KEY). With `reasoning_effort` (a reasoning
    model: gpt-5 and later, o-series) the limit is `max_completion_tokens`, which covers the reasoning too, and the
    model samples at its own temperature."""
    name = "openai"

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        base = str(self.params.get("base_url", "https://api.openai.com/v1")).rstrip("/")
        key = os.environ.get(str(self.params.get("api_key_env", "OPENAI_API_KEY")), "")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "seed": seed}
        effort = self.params.get("reasoning_effort")
        if effort:
            body |= {"max_completion_tokens": max_tokens, "reasoning_effort": effort}
        else:
            body |= {"max_tokens": max_tokens, "temperature": temperature}
        payload = post_json(f"{base}/chat/completions", body, {"authorization": f"Bearer {key}"} if key else {},
                            float(self.params.get("timeout", 600)))
        usage = payload.get("usage") or {}
        prompt, generated = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        message = payload["choices"][0]["message"]
        # vLLM and SGLang return the thinking as `reasoning_content`, some gateways as `reasoning`; OpenAI returns none
        thinking = str(message.get("reasoning_content") or message.get("reasoning") or "") if reasoning else ""
        return Completion(str(message["content"]), prompt, generated, self.cost(prompt, generated), thinking)


@TEACHERS.register("anthropic")
class Claude(Teacher):
    """The Claude API through the official SDK; the key comes from ANTHROPIC_API_KEY. Thinking stays at the model's
    default (adaptive on current models); `max_tokens` bounds the visible answer."""
    name = "anthropic"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__({"model": "claude-opus-5-5", **params})
        self.client: Any = None

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        if reasoning:
            raise ValueError("the anthropic teacher returns summarized thinking, not the reasoning that led to the answer; "
                             "use a teacher whose raw reasoning is returned (ollama with think: true, an OpenAI-format server, local)")
        if self.client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError("the anthropic teacher needs the SDK: `uv sync --extra data`") from None
            self.client = anthropic.Anthropic()
        system = [message["content"] for message in messages if message["role"] == "system"]
        turns = [message for message in messages if message["role"] != "system"]
        response = self.client.messages.create(model=self.model, max_tokens=max_tokens, messages=turns,
                                               **({"system": "\n\n".join(system)} if system else {}))
        if response.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
        prompt, generated = int(response.usage.input_tokens), int(response.usage.output_tokens)
        return Completion(text, prompt, generated, self.cost(prompt, generated))


def run_cli(args: list[str], prompt: str, timeout: float, cwd: str | None) -> str:
    """The standard output of a command line tool given `prompt` on its standard input; a non-zero exit is an error
    carrying the end of its standard error."""
    done = subprocess.run(args, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)  # noqa: S603 - list arguments
    if done.returncode != 0:
        raise RuntimeError(f"{args[0]} exited with {done.returncode}: {done.stderr.strip()[-500:]}")
    return done.stdout


def split_system(messages: list[Message]) -> tuple[str, str]:
    """(system, prompt): the system messages joined, and the other turns joined, for tools that take one prompt."""
    system = "\n\n".join(message["content"] for message in messages if message["role"] == "system")
    prompt = "\n\n".join(message["content"] for message in messages if message["role"] != "system")
    return system, prompt


class CommandLineTeacher(Teacher):
    """A model behind a command line tool that is logged in on its own (a subscription): no API key. The tool takes
    no seed, temperature or token limit, so `max_tokens`, `temperature` and `seed` are not sent: a rerun relies on
    the stage's cache, not on the model answering the same. `command` names the executable, `timeout` bounds a
    call in seconds and `cwd` is where it runs: by default an empty directory of this teacher's own, because both
    tools read instruction files, memory and settings keyed on the working directory (claude: CLAUDE.md and the
    auto memory of that path; codex: AGENTS.md there and up to the git root), and the model must see the prompt
    alone."""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self.workdir: tempfile.TemporaryDirectory[str] | None = None
        self.lock = threading.Lock()  # concurrent first calls must share one directory: a replaced one is deleted in use

    def identity(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.model, **{k: v for k, v in self.params.items() if k not in CLI_LOCAL}}

    def cwd(self) -> str:
        if self.params.get("cwd"):
            return str(self.params["cwd"])
        with self.lock:
            if self.workdir is None:
                self.workdir = tempfile.TemporaryDirectory(prefix="llmclick-teacher-")
            return self.workdir.name

    def run(self, args: list[str], prompt: str) -> str:
        return run_cli(args, prompt, float(self.params.get("timeout", 600)), self.cwd())

    def refuse_reasoning(self) -> None:
        raise ValueError(f"the {self.name} teacher returns the answer only, not the reasoning that led to it; "
                         "use a teacher whose raw reasoning is returned (ollama with think: true, an OpenAI-format server, local)")


@TEACHERS.register("claude_cli")
class ClaudeCLI(CommandLineTeacher):
    """Claude Code (`claude -p`): one turn, no tools, no MCP servers, no skills, no settings or hooks, no session
    file, the system prompt as given (the tool still adds its environment lines and the account's email); `model`
    is an alias (opus, sonnet) or a full name, `effort` its effort level. The cost is what the tool reports at list
    price, which the subscription covers; `price` in the params replaces it."""
    name = "claude_cli"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__({"model": "claude-opus-5-5", **params})

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        if reasoning:
            self.refuse_reasoning()
        system, prompt = split_system(messages)
        args = [str(self.params.get("command", "claude")), "-p", "--output-format", "json", "--model", self.model, "--tools", "",
                "--max-turns", "1", "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config",
                "--disable-slash-commands", "--no-chrome",  # --bare would skip the login
                *(["--system-prompt", system] if system else []),
                *(["--effort", str(self.params["effort"])] if self.params.get("effort") else [])]
        payload = json.loads(self.run(args, prompt))
        if payload.get("is_error") or payload.get("subtype") != "success":
            raise RuntimeError(f"claude answered with {payload.get('subtype')!r}: {str(payload.get('result', ''))[:500]}")
        usage = payload.get("usage") or {}
        read = sum(int(usage.get(key, 0)) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        generated = int(usage.get("output_tokens", 0))
        cost = self.cost(read, generated) if self.params.get("price") else float(payload.get("total_cost_usd", 0.0))
        return Completion(str(payload.get("result", "")), read, generated, cost)


def codex_command() -> str:
    """`codex` on the PATH, else the copy the ChatGPT desktop app ships."""
    return shutil.which("codex") or CHATGPT_CODEX


@TEACHERS.register("codex_cli")
class CodexCLI(CommandLineTeacher):
    """OpenAI Codex (`codex exec`): the prompt on standard input, a read-only sandbox, approvals refused, no user
    config, no session files, events as JSON lines. The tool has no system prompt flag, so the system prompt goes
    before the prompt; `reasoning_effort` is passed as a config override. Its tools (a shell, web, agents) cannot
    be switched off: the empty working directory and the sandbox bound what they reach. `command` defaults to
    `codex` on the PATH, else the ChatGPT app's copy. The cost comes from `price` (USD per million tokens, input
    and output) with cached input tokens at a tenth, else 0; the tool's own prompt is about 12k tokens a call,
    mostly cached."""
    name = "codex_cli"

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        if reasoning:
            self.refuse_reasoning()
        system, prompt = split_system(messages)
        effort = self.params.get("reasoning_effort")
        args = [str(self.params.get("command") or codex_command()), "exec", "--json", "--model", self.model, "--sandbox", "read-only",
                "--skip-git-repo-check", "--ignore-user-config", "--ephemeral", "-c", 'approval_policy="never"',
                *(["-c", f'model_reasoning_effort="{effort}"'] if effort else []), "-"]
        answer, usage = "", {}  # type: str, dict[str, Any]
        for line in self.run(args, f"{system}\n\n{prompt}" if system else prompt).splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            item = event.get("item") or {}
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                answer = str(item.get("text", ""))
            elif event.get("type") == "turn.completed":
                usage = event.get("usage") or {}
            elif event.get("type") in ("error", "turn.failed"):  # the tool still exits with 0
                message = event.get("message") or (event.get("error") or {}).get("message", "")
                raise RuntimeError(f"codex reported an error: {str(message)[:500]}")
        read, cached = int(usage.get("input_tokens", 0)), int(usage.get("cached_input_tokens", 0))
        generated = int(usage.get("output_tokens", 0))
        cost = self.cost(read - cached, generated) + self.cost(cached, 0) * CACHED_SHARE
        return Completion(answer, read, generated, cost)


@TEACHERS.register("local")
class Local(Teacher):
    """A checkpoint this repository trained, or a Hub model: `experiment` + `checkpoint`, or `name` + `revision`
    + `architecture`, as the evaluation recipes name models. Free, and seeded, so the same request gives the same
    text on the same hardware."""
    name = "local"

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self.backbone: Any = None
        # one model in this process: concurrent callers (GRPO's reward_workers) would load it twice and interleave
        # its generation, so calls take turns
        self.lock = threading.Lock()

    def source(self) -> "SourceExperiment":
        """The model as the evaluation channel resolves it, from the params."""
        from evaluation.evaluation_config import SourceModel
        from evaluation.source_model import SourceExperiment
        return SourceExperiment(SourceModel(**{k: v for k, v in self.params.items() if k in SourceModel.model_fields}))

    def identity(self) -> dict[str, Any]:
        return {"name": self.name, "model": self.source().identity(), "device": self.params.get("device")}

    def load(self) -> Any:
        from core.device_selector import resolve_device
        from modeling.llm.models.llm_backbone import LLMBackbone
        if self.backbone is None:
            source = self.source()
            backbone = source.hub_backbone() if source.hub else source.build()[0]
            if not isinstance(backbone, LLMBackbone):
                raise ValueError("the local teacher needs a language model")
            backbone.load(resolve_device(self.params.get("device")), source.checkpoint())
            self.backbone = backbone
        return self.backbone

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, seed: int,
                 reasoning: bool = False) -> Completion:
        """With `reasoning`, a reply that closes a thinking block is split there into the reasoning and the answer."""
        from core import device_selector
        with self.lock:
            backbone = self.load()
            device_selector.seed(backbone.device, seed)
            prompt = backbone.render(messages, True)
            tokens = backbone.generate([prompt], max_tokens, 1, temperature)[0][0]
        text, thinking, markers = backbone.text(tokens), "", backbone.markers
        end = backbone.tokenizer.convert_tokens_to_ids(markers.think_end) if markers is not None else None
        if reasoning and markers is not None and end in tokens:  # split on the token: some tokenizers drop it from text
            cut = tokens.index(end)
            thinking = backbone.text(tokens[:cut]).strip().removeprefix(markers.think).strip()
            text = backbone.text(tokens[cut + 1:]).strip()
        return Completion(text, len(prompt), len(tokens), 0.0, thinking)

    def release(self) -> None:
        if self.backbone is not None:
            self.backbone.release()
            self.backbone = None


def teacher_from(spec: Any) -> Teacher:
    """A `Keyed` config entry (`name` plus parameters) to its teacher."""
    cls: type[Teacher] = TEACHERS.get(spec.name)
    return cls(spec.params)
