"""`run_monitor`: stages stand after what they read, and stages of one kind share a node."""

from core.run_record import StageRecord, StageStatus
from core.api.stage_graph import stage_graph


def stage(name: str, reads: list[str], status: StageStatus = "done") -> StageRecord:
    return StageRecord(name=name, reads=reads, status=status)


def test_columns_follow_what_is_read() -> None:
    graph = stage_graph("llm_sft", [stage("data", []), stage("train", ["data"]), stage("validate", ["data", "train"], "pending")])
    assert [(node.id, node.column) for node in graph.nodes] == [("data", 0), ("train", 1), ("validate", 2)]
    assert len(graph.edges) == 3


def test_stages_of_one_kind_share_a_node() -> None:
    graph = stage_graph("llm_sft", [stage("score:a", [], "cached"), stage("score:b", [], "running"), stage("score:c", [], "pending"),
                         stage("report", ["score:a", "score:b", "score:c"], "pending")])
    assert [(node.id, node.state, len(node.members)) for node in graph.nodes] == [("score", "running", 3), ("report", "pending", 0)]
    assert [(edge.source, edge.target) for edge in graph.edges] == [("score", "report")]
