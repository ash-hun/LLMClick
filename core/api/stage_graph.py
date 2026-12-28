"""A run's stages as a graph to draw: each after what it reads, and stages of one kind (`score:*`) as one node."""

from core.api.api_schema import Graph, GraphEdge, GraphMember, GraphNode
from core.api.stage_description import stage_description
from core.run_record import StageRecord

# What a group of stages is said to be: the first of these that any member is.
PRECEDENCE = ("failed", "cancelled", "running")


def group_state(states: list[str]) -> str:
    for state in PRECEDENCE:
        if state in states:
            return state
    if len(set(states)) == 1:
        return states[0]
    return "pending" if "pending" in states else "done"


def stage_graph(recipe: str, stages: list[StageRecord]) -> Graph:
    kinds = [stage.name.split(":")[0] for stage in stages]
    group = {stage.name: kind if kinds.count(kind) > 1 else stage.name for stage, kind in zip(stages, kinds, strict=True)}
    column: dict[str, int] = {}
    for stage in stages:   # a stage only reads earlier ones, so one pass is enough
        column[stage.name] = max((column[read] + 1 for read in stage.reads), default=0)
    nodes = []
    for name in dict.fromkeys(group.values()):
        members = [stage for stage in stages if group[stage.name] == name]
        nodes.append(GraphNode(id=name, label=name, kind="stage", description=stage_description(recipe, name),
                               state=group_state([stage.status for stage in members]),
                               column=max(column[stage.name] for stage in members),
                               members=[GraphMember(id=stage.name, state=stage.status) for stage in members] if len(members) > 1 else []))
    pairs = dict.fromkeys((group[read], group[stage.name]) for stage in stages for read in stage.reads)
    return Graph(nodes=nodes, edges=[GraphEdge(source=source, target=target) for source, target in pairs if source != target])
