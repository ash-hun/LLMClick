"""`run_monitor` end to end: pipelines run as the CLI runs them, watched through the API and the page."""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from core.progress_reporter import Cancelled, StateProgress
from core.settings import get_settings
from core.api.api_app import app
from core import pipeline_runner

client = TestClient(app)
SAMPLES = Path("samples/llm_sft.jsonl").resolve()


@pytest.fixture(autouse=True)
def elsewhere(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.chdir(tmp_path)   # the API reads ./output
    monkeypatch.setenv("API_PATHS", ".")
    monkeypatch.delenv("API_TOKEN", raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def config(model: Path, name: str, **training: Any) -> dict[str, Any]:
    return {"pipeline": {"recipe": "llm_sft", "name": name, "seed": 7, "output_dir": "./output", "device": "cpu"},
            "model": {"architecture": "transformer", "name": str(model)},
            "data": {"sources": [{"name": "local_jsonl", "path": str(SAMPLES)}], "validation": 0.2},
            "training": {"lr": 1e-3, "batch_size": 4, "max_length": 64, "max_steps": 3, **training}}


def test_a_run_is_seen_with_its_stages_steps_and_log(tiny_model: Path) -> None:
    assert client.get("/api/runs").json() == []
    key = pipeline_runner.build(config(tiny_model, "watched")).run()["experiment"]
    [run] = client.get("/api/runs").json()
    assert (run["experiment"], run["recipe"], run["state"]) == (key, "llm_sft", "done")
    detail = client.get(f"/api/runs/{key}").json()
    assert [(node["id"], node["state"], node["column"]) for node in detail["stages"]["nodes"]] == [("data", "done", 0), ("train", "done", 1), ("validate", "done", 2)]
    assert all(node["description"] for node in detail["stages"]["nodes"])
    assert [node["label"] for node in detail["experiments"]["nodes"]] == ["llm_sft.jsonl", key]
    steps = client.get(f"/api/runs/{key}/metrics").json()
    assert detail["has_metrics"] and [point["step"] for point in steps["points"]] == [1, 2, 3]
    assert client.get(f"/api/runs/{key}/metrics", params={"offset": steps["offset"]}).json()["points"] == []
    assert any("stage_finished" in line for line in client.get(f"/api/runs/{key}/log").json()["lines"])
    pipeline_runner.build(config(tiny_model, "watched")).run()
    assert [node["state"] for node in client.get(f"/api/runs/{key}").json()["stages"]["nodes"]] == ["cached"] * 3


def test_progress_is_visible_while_it_runs_and_after_it_stopped(tiny_model: Path) -> None:
    seen: list[dict[str, Any]] = []

    class CancelAtTheSecondStep(StateProgress):
        def update(self, done: int, total: int | None = None, note: str = "") -> None:
            if self.state["current"] == "train" and (done, total) == (2, 3):
                seen.append(client.get("/api/runs").json()[0])
                self.cancel()
            super().update(done, total, note)

    with pytest.raises(Cancelled):
        pipeline_runner.build(config(tiny_model, "stopped"), CancelAtTheSecondStep()).run()
    assert seen[0]["state"] == "running"
    [run] = client.get("/api/runs").json()
    assert (run["state"], run["current"], run["done"], run["total"]) == ("cancelled", "train", 1, 3)
    with pytest.raises(RuntimeError, match="Loss became"):
        pipeline_runner.build(config(tiny_model, "exploded", lr=1e30)).run()
    failed = client.get(f"/api/runs/{client.get('/api/runs').json()[0]['experiment']}").json()
    assert failed["state"] == "failed" and failed["error"].startswith("RuntimeError: Loss became")


def test_two_trainings_are_compared(tiny_model: Path) -> None:
    keys = [pipeline_runner.build(config(tiny_model, "rate", lr=lr)).run()["experiment"] for lr in (1e-3, 2e-3)]
    answer = client.get("/api/comparison", params={"baseline": keys[0], "experiment": keys[1]}).json()
    assert [run["experiment"] for run in answer["runs"]] == keys and answer["same_data"] == [True, True]
    assert [(row["key"], row["values"]) for row in answer["settings"]] == [("training.lr", [1e-3, 2e-3])]
    assert "loss" in [row["name"] for row in answer["metrics"]]
    for query, status in [({"baseline": keys[0], "experiment": "nope"}, 404), ({"baseline": "..", "experiment": keys[1]}, 404),
                          ({"baseline": keys[0]}, 422), ({"baseline": keys[0], "experiment": keys * 2}, 422)]:
        assert client.get("/api/comparison", params=query).status_code == status


def test_unknown_runs_paths_and_tokens_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    for path in ["nope", "nope/metrics", "nope/log", "%2e%2e", "..%2f.."]:
        assert client.get(f"/api/runs/{path}").status_code == 404
    assert client.get("/api/runs", params={"limit": 0}).status_code == 422
    monkeypatch.setenv("API_TOKEN", "secret")
    get_settings.cache_clear()
    assert client.get("/api/runs").status_code == client.get("/api/system/gpus").status_code == client.get("/api/comparison").status_code == 401
    assert client.get("/api/runs", headers={"Authorization": "Bearer secret"}).status_code == 200
    page = client.get("/monitor", params={"run": "x"})
    assert page.status_code == 200 and page.url.query == b"run=x" and "monitor.js" in page.text
    script = client.get("/monitor/monitor.js")
    assert script.headers["content-type"].startswith("text/javascript") and script.headers["cache-control"] == "no-cache"
    again = client.get("/monitor/monitor.js", headers={"If-None-Match": script.headers["etag"]})
    assert (again.status_code, again.headers["cache-control"]) == (304, "no-cache")


def test_labels_file_an_experiment_and_change_nothing_else(tiny_model: Path) -> None:
    def labelled(**labels: str | None) -> dict[str, Any]:
        raw = config(tiny_model, "filed")
        return {**raw, "pipeline": {**raw["pipeline"], **labels}}

    first = pipeline_runner.build(labelled(organization="Company", category=" Gateway  Routing ", task_type="Model Tuning")).run()
    [run] = client.get("/api/runs").json()
    assert (run["organization"], run["category"], run["group"], run["task_type"]) == ("Company", "Gateway Routing", "Gateway Routing", "Model Tuning")
    again = pipeline_runner.build(labelled()).run()
    assert again == first
    [run] = client.get("/api/runs").json()
    assert (run["organization"], run["group"]) == ("Company", "Gateway Routing")
    pipeline_runner.build(labelled(category=None)).run()
    [run] = client.get("/api/runs").json()
    assert (run["organization"], run["category"], run["group"]) == ("Company", None, "None")
    detail = client.get(f"/api/runs/{first['experiment']}").json()
    assert [node["state"] for node in detail["stages"]["nodes"]] == ["cached"] * 3
