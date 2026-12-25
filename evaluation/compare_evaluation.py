"""`evaluation_compare`: several checkpoints, the base model among them, on the same benchmarks and rows; one
table, the difference to the base with its uncertainty, a polygon chart, a Markdown summary."""

import math
from html import escape
from pathlib import Path
from itertools import combinations
from collections import Counter
from typing import Any, ClassVar

from pydantic import Field, model_validator

from core.stage_base import Outputs, Stage
from core.file_store import read_jsonl, write_json
from evaluation.benchmark_evaluation import HARNESS, Benchmarks, HarnessSettings, documents, harness_version
from evaluation.evaluation_config import EvaluationData, SourceModel
from evaluation.source_model import SourceExperiment
from evaluation.decision_evaluation import DecisionSettings
from evaluation.embedding_evaluation import EmbeddingSettings
from evaluation.custom_stages import contamination

REPORT = "report.json"
CHART = "axes.svg"
SUMMARY = "summary.md"
Z = 1.96  # two-sided 95% interval
MISTAKES = 12  # confusions the summary lists per question
PRIMARY = ("exact_match", "acc_norm", "acc", "prompt_level_strict_acc", "f1", "mrr", "accuracy", "reward")


class Run(SourceModel):
    """A model in the comparison: an experiment's checkpoint, or a Hub model (`name` + `revision`), with a label."""
    label: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")

    @property
    def model(self) -> SourceModel:
        return SourceModel(**self.model_dump(exclude={"label"}))

    @property
    def baseline(self) -> bool:
        """The starting weights: an experiment's `base`, or a model that trained nothing here."""
        return self.checkpoint == "base" or self.hub


class DecisionRows(DecisionSettings):
    data: EvaluationData


class CompareConfig(HarnessSettings):
    runs: list[Run] = Field(min_length=2, description="The checkpoints to compare; one of them `checkpoint: base`")
    benchmarks: Benchmarks | None = Field(default=None, description="Public benchmarks every run is scored on")
    rows: EvaluationData | None = Field(default=None, description="Rows every run is scored on with its recipe's metrics")
    decision: DecisionRows | None = Field(default=None, description="Decision rows (or JevBench) every run answers, with think settings")
    embedding: EmbeddingSettings | None = Field(default=None, description="MTEB tasks every run is scored on")
    axes: dict[str, list[str]] = Field(default_factory=dict, description="Chart axis -> entries averaged, each 0..1: a benchmark name, "
                                                                          "`rows:<metric>`, `decision:<mode>:<metric>` or `embedding:<task>`")

    @model_validator(mode="after")
    def _comparable(self) -> "CompareConfig":
        labels = [run.label for run in self.runs]
        if len(set(labels)) != len(labels):
            raise ValueError(f"run labels must differ: {labels}")
        if not any(run.baseline for run in self.runs):
            raise ValueError("one run must be the starting weights (`checkpoint: base`, or a Hub model by `name`): "
                             "a comparison without them is not interpretable")
        if self.benchmarks is None and self.rows is None and self.decision is None and self.embedding is None:
            raise ValueError("give benchmarks, rows, decision or embedding (any of them)")
        names = {task.name for task in self.benchmarks.resolved()} if self.benchmarks else set()
        prefixes = {"rows:": self.rows, "decision:": self.decision, "embedding:": self.embedding}
        for axis, entries in self.axes.items():
            unknown = [e for e in entries if not (e in names or any(e.startswith(p) and section is not None for p, section in prefixes.items()))]
            if unknown:
                raise ValueError(f"axis {axis!r} names {unknown}, which no benchmark, rows:, decision: or embedding: section provides")
        return self

    def paths(self) -> list[str]:
        own = [path for run in self.runs for path in run.model.paths()]
        return [*super().paths(), *own, *(self.rows.paths() if self.rows else []), *(self.decision.data.paths() if self.decision else [])]

    @property
    def base(self) -> Run:
        return next(run for run in self.runs if run.baseline)


def primary(scores: dict[str, float]) -> str | None:
    """The metric a benchmark is summarized by: the first well-known one it reports, else its first number."""
    candidates = [key for key in scores if not key.endswith("_stderr")]
    return next((key for key in PRIMARY if key in candidates), candidates[0] if candidates else None)


def verdict(value: float, base: float, stderr: float | None, base_stderr: float | None) -> dict[str, Any]:
    """The difference to the base run and whether it is outside the 95% interval of the two measurements. Without
    standard errors (the recipes' own metrics report none) the difference is given and `decided` is null."""
    delta = value - base
    if stderr is None or base_stderr is None:
        return {"delta": delta, "decided": None}
    margin = Z * math.sqrt(stderr ** 2 + base_stderr ** 2)
    return {"delta": delta, "margin": margin, "decided": abs(delta) > margin}


def paired(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per question key, the accuracy of `second` minus that of `first` over the items both answered, with the 95%
    interval of the paired difference: the same items make it narrower than two separate intervals. Items are matched
    on their id, so records without one, or with one used twice, give nothing."""
    def keyed(records: list[dict[str, Any]]) -> dict[tuple[str, Any], float]:
        found = {(str(r["question"]), r["id"]): float(r["correct"]) for r in records if r.get("id") is not None}
        return found if len(found) == len(records) else {}

    ours, theirs = keyed(first), keyed(second)
    out: dict[str, dict[str, Any]] = {}
    for question in sorted({key[0] for key in ours}):
        deltas = [theirs[key] - value for key, value in ours.items() if key[0] == question and key in theirs]
        if len(deltas) < 2:
            continue
        mean = sum(deltas) / len(deltas)
        margin = Z * math.sqrt(sum((d - mean) ** 2 for d in deltas) / (len(deltas) - 1) / len(deltas))
        out[question] = {"questions": len(deltas), "delta": mean, "margin": margin, "decided": abs(mean) > margin}
    return out


def mistakes(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Per question key, each confusion `label -> predicted` as the share of that label's items."""
    totals = Counter((str(r["question"]), r["option"]) for r in records)
    wrong = Counter((str(r["question"]), r["option"], r["predicted_option"]) for r in records if not r["correct"])
    out: dict[str, dict[str, float]] = {}
    for (question, option, predicted), count in sorted(wrong.items()):
        out.setdefault(question, {})[f"{option} -> {predicted}"] = count / totals[question, option]
    return out


def polygon_chart(axes: dict[str, dict[str, float]], labels: list[str]) -> str:
    """One polygon per run over the axes (values 0..1), as a small self-contained SVG."""
    names = list(axes)
    width, height, radius = 640, 360, 120.0
    across, down = 235.0, 180.0  # the centre: room on both sides for axis names, and the legend on the right
    colors = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4b5563"]

    def point(index: int, value: float) -> tuple[float, float]:
        angle = -math.pi / 2 + 2 * math.pi * index / max(len(names), 1)
        return across + radius * value * math.cos(angle), down + radius * value * math.sin(angle)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="11">']
    for ring in (0.25, 0.5, 0.75, 1.0):
        ring_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(i, ring) for i in range(len(names))))
        parts.append(f'<polygon points="{ring_points}" fill="none" stroke="#9ca3af" stroke-width="0.5"/>')
    for index, name in enumerate(names):
        x, y = point(index, 1.0)
        lx, ly = point(index, 1.08)
        # a name grows away from the chart, so a long one covers neither the polygons nor its neighbour
        anchor = "middle" if abs(lx - across) < 1 else "start" if lx > across else "end"
        lines = name.replace(" (", "\n(", 1).split("\n")
        first = ly - 12 * (len(lines) - 1) if ly < down - radius else ly + 4
        parts.append(f'<line x1="{across}" y1="{down}" x2="{x:.1f}" y2="{y:.1f}" stroke="#9ca3af" stroke-width="0.5"/>')
        parts += [f'<text x="{lx:.1f}" y="{first + 12 * row:.1f}" text-anchor="{anchor}" fill="#374151">{escape(line)}</text>'
                  for row, line in enumerate(lines)]
    for order, label in enumerate(labels):
        color = colors[order % len(colors)]
        run_points = " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(i, axes[name].get(label, 0.0)) for i, name in enumerate(names)))
        parts.append(f'<polygon points="{run_points}" fill="{color}" fill-opacity="0.06" stroke="{color}" stroke-width="1.5"/>')
        parts.append(f'<rect x="470" y="{20 + order * 18}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="488" y="{30 + order * 18}" fill="#374151">{escape(label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


class CompareReport(Stage[CompareConfig]):
    """Reads every run's benchmark and row scores and writes the comparison."""
    name: ClassVar[str] = "report"
    benchmark_stages: dict[str, dict[str, str]] = {}  # label -> task -> stage name
    row_stages: dict[str, str] = {}                   # label -> stage name
    decision_stages: dict[str, str] = {}              # label -> stage name
    embedding_stages: dict[str, dict[str, str]] = {}  # label -> task -> stage name

    def dependencies(self) -> tuple[str, ...]:
        rows = ("rows",) if self.row_stages else ()
        questions = ("questions",) if self.decision_stages else ()
        return (*rows, *questions, *(name for tasks in self.benchmark_stages.values() for name in tasks.values()),
                *self.row_stages.values(), *self.decision_stages.values(),
                *(name for tasks in self.embedding_stages.values() for name in tasks.values()))

    def run(self, workdir: Path, inputs: dict[str, Outputs]) -> Outputs:
        config = self.config
        labels, base = [run.label for run in config.runs], config.base.label
        benchmarks: dict[str, dict[str, Any]] = {}
        for label, tasks in self.benchmark_stages.items():
            for task, stage in tasks.items():
                scores = inputs[stage]["scores"]
                metric = primary(scores)
                benchmarks.setdefault(task, {})[label] = {
                    "metric": metric, "value": scores.get(metric) if metric else None,
                    "stderr": scores.get(f"{metric}_stderr") if metric else None,
                    "n": inputs[stage]["n"].get(task), "num_fewshot": inputs[stage]["num_fewshot"], "limit": inputs[stage]["limit"],
                    "scores": scores}
        rows: dict[str, dict[str, float]] = {}
        for label, stage in self.row_stages.items():
            for metric, value in inputs[stage]["metrics"].items():
                rows.setdefault(metric, {})[label] = float(value)
        decision: dict[str, dict[str, dict[str, float]]] = {}  # mode -> metric -> label -> value
        for label, stage in self.decision_stages.items():
            for mode, metrics in inputs[stage]["metrics"].items():
                for metric, value in metrics.items():
                    if isinstance(value, (int, float)):
                        decision.setdefault(mode, {}).setdefault(metric, {})[label] = float(value)
                    elif isinstance(value, dict):  # by_tier, by_question: their numbers, one level down
                        for group, numbers in value.items():
                            for inner, number in numbers.items():
                                if isinstance(number, (int, float)):
                                    decision.setdefault(mode, {}).setdefault(f"{group}.{inner}", {})[label] = float(number)
        answers: dict[str, dict[str, list[dict[str, Any]]]] = {}  # mode -> label -> items
        for label, stage in self.decision_stages.items():
            for item in read_jsonl(Path(inputs[stage]["items"])):
                answers.setdefault(item["mode"], {}).setdefault(label, []).append(item)
        pairs = {mode: {f"{second} - {first}": paired(by_label[first], by_label[second]) for first, second in combinations(by_label, 2)}
                 for mode, by_label in answers.items()}
        confused = {mode: {label: mistakes(items) for label, items in by_label.items()} for mode, by_label in answers.items()}
        embedding: dict[str, dict[str, float]] = {}  # task -> label -> main score
        for label, tasks in self.embedding_stages.items():
            for task, stage in tasks.items():
                embedding.setdefault(task, {})[label] = float(inputs[stage]["main_score"])
        # the recipes' own metrics carry no standard error: a difference is given, never decided
        flat: dict[str, dict[str, float]] = {**{f"rows:{m}": v for m, v in rows.items()},
                                             **{f"decision:{mode}:{m}": v for mode, metrics in decision.items() for m, v in metrics.items()},
                                             **{f"embedding:{task}": v for task, v in embedding.items()}}
        comparison: dict[str, dict[str, Any]] = {}
        for task, by_label in benchmarks.items():
            reference = by_label[base]
            if reference["value"] is not None:
                comparison[task] = {label: verdict(entry["value"], reference["value"], entry["stderr"], reference["stderr"])
                                    for label, entry in by_label.items() if label != base and entry["value"] is not None}
        for key, by_label in flat.items():
            if base in by_label:
                comparison[key] = {label: verdict(value, by_label[base], None, None) for label, value in by_label.items() if label != base}
        axes: dict[str, dict[str, float]] = {}
        for axis, entries in config.axes.items():
            axes[axis] = {}
            for label in labels:
                values = [benchmarks[e][label]["value"] if e in benchmarks and label in benchmarks[e] else flat.get(e, {}).get(label)
                          for e in entries]
                numbers = [min(max(float(v), 0.0), 1.0) for v in values if v is not None]
                axes[axis][label] = sum(numbers) / len(numbers) if numbers else 0.0
        self.progress.update(0, None, "measuring overlap with the training rows")
        overlap: dict[str, dict[str, Any]] = {}
        for run in config.runs:
            items: list[Any] = []
            items += read_jsonl(Path(inputs["rows"]["rows"])) if self.row_stages else []
            items += read_jsonl(Path(inputs["questions"]["rows"])) if self.decision_stages else []
            for stage in self.benchmark_stages.get(run.label, {}).values():
                items += documents(Path(inputs[stage]["samples"]))
            overlap[run.label] = {"items": contamination(run.model, items)} if items else {"items": None}
        report = {"runs": [{"label": run.label, **SourceExperiment(run.model).described()} for run in config.runs],
                  "base": base,
                  "settings": {"batch_size": config.evaluation.batch_size, "decoding": config.decoding.model_dump(mode="json"),
                               "chat_template": config.chat_template, "harness": {"name": HARNESS, "version": harness_version()}},
                  "benchmarks": benchmarks, "rows": rows, "decision": decision, "decision_pairs": pairs,
                  "decision_mistakes": confused, "embedding": embedding, "comparison": comparison,
                  "axes": axes, "chart": str(workdir / CHART) if axes else None, "summary": str(workdir / SUMMARY),
                  "contamination": {label: entry["items"] for label, entry in overlap.items()}}
        if axes:
            (workdir / CHART).write_text(polygon_chart(axes, labels))
        (workdir / SUMMARY).write_text(self.summary(report))
        write_json(workdir / REPORT, report)
        return {"report": str(workdir / REPORT), "summary": str(workdir / SUMMARY), "chart": report["chart"],
                "comparison": comparison}

    def summary(self, report: dict[str, Any]) -> str:
        """A Markdown table per kind of score: runs as columns, the base first; a difference inside the interval of
        the two measurements is marked as not decided."""
        labels = [report["base"], *[run["label"] for run in report["runs"] if run["label"] != report["base"]]]
        lines = [f"# {self.config.name}", "", f"Base run: `{report['base']}`. Values are the primary metric, with the standard error "
                 "the harness reports; delta is against the base, marked `~` when inside the 95% interval of the two "
                 "measurements and `?` when no interval is available.", ""]

        def cell(label: str, entry: dict[str, Any] | None, task: str) -> str:
            if entry is None or entry.get("value") is None:
                return "-"
            text = f"{entry['value']:.4f}" + (f" ± {entry['stderr']:.4f}" if entry.get("stderr") is not None else "")
            if label == report["base"]:
                return text
            outcome = report["comparison"].get(task, {}).get(label)
            if outcome is None:
                return text
            mark = "" if outcome["decided"] else ("~" if outcome["decided"] is False else "?")
            return f"{text} ({outcome['delta']:+.4f}{mark})"

        if report["benchmarks"]:
            lines += ["## Benchmarks", "", "| benchmark | metric | " + " | ".join(labels) + " |", "|---|---|" + "---|" * len(labels)]
            for task, by_label in report["benchmarks"].items():
                metric = next((e["metric"] for e in by_label.values() if e["metric"]), "-")
                lines.append(f"| {task} | {metric} | " + " | ".join(cell(label, by_label.get(label), task) for label in labels) + " |")
            lines.append("")
        if report["rows"]:
            lines += ["## Rows", "", "| metric | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
            for metric, by_label in report["rows"].items():
                entries = {label: {"value": value} for label, value in by_label.items()}
                lines.append(f"| {metric} | " + " | ".join(cell(label, entries.get(label), f"rows:{metric}") for label in labels) + " |")
            lines.append("")
        for title, section, prefix in (("Decision", {f"{mode}:{m}": v for mode, metrics in report.get("decision", {}).items() for m, v in metrics.items()}, "decision:"),
                                       ("Embedding", report.get("embedding", {}), "embedding:")):
            if section:
                lines += [f"## {title}", "", "| metric | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
                for metric, by_label in section.items():
                    entries = {label: {"value": value} for label, value in by_label.items()}
                    lines.append(f"| {metric} | " + " | ".join(cell(label, entries.get(label), f"{prefix}{metric}") for label in labels) + " |")
                lines.append("")
        for mode, by_pair in report.get("decision_pairs", {}).items():
            found = [(pair, question, entry) for pair, by_question in by_pair.items() for question, entry in by_question.items()]
            if found:
                lines += [f"## Paired accuracy differences ({mode})", "", "| runs | question | difference | 95% interval | decided |", "|---|---|---|---|---|"]
                lines += [f"| {pair} | {question} | {e['delta']:+.4f} | ± {e['margin']:.4f} | {'yes' if e['decided'] else 'no'} |" for pair, question, e in found]
                lines.append("")
        for mode, by_label in report.get("decision_mistakes", {}).items():
            for question in sorted({question for wrong in by_label.values() for question in wrong}):
                shares = {label: by_label.get(label, {}).get(question, {}) for label in labels}
                worst = sorted({name for own in shares.values() for name in own}, key=lambda name: (-max(own.get(name, 0.0) for own in shares.values()), name))
                lines += [f"## Mistakes on {question} ({mode})", "", "Share of the label's items answered with the other label.", "",
                          "| label -> answer | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
                lines += [f"| {name} | " + " | ".join(f"{shares[label].get(name, 0.0):.3f}" for label in labels) + " |" for name in worst[:MISTAKES]]
                lines.append("")
        if report["axes"]:
            lines += ["## Axes", "", f"![axes]({CHART})", "", "| axis | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
            for axis, by_label in report["axes"].items():
                lines.append(f"| {axis} | " + " | ".join(f"{by_label.get(label, 0.0):.3f}" for label in labels) + " |")
            lines.append("")
        return "\n".join(lines)
