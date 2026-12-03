"""The runner — execute a suite against one or more agents and record everything.

Each attempt is isolated: its own toolbox (so one task's allow-list cannot leak
into the next), its own trace, and its own exception boundary. An agent that
raises scores zero on that task and the run continues, because a harness that
dies on the first bad agent is useless for comparing agents.
"""
from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence

from kasauti.agent import Agent
from kasauti.grade import Grade, Report, run_graders
from kasauti.task import Suite, Task
from kasauti.taxonomy import Failure, classify
from kasauti.tools import ToolBox
from kasauti.trace import Trace, Usage


@dataclass
class Outcome:
    """One agent's attempt at one task: the trace, the grades, and the verdict."""
    task_id: str
    agent: str
    passed: bool
    score: float
    failure: Failure
    grades: list[Grade]
    trace: Trace
    tags: list[str] = field(default_factory=list)

    @property
    def wall_ms(self) -> float:
        return self.trace.wall_ms

    @property
    def usage(self) -> Usage:
        return self.trace.usage

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent": self.agent,
            "passed": self.passed,
            "score": self.score,
            "failure": self.failure.value,
            "tags": self.tags,
            "grades": [asdict(g) for g in self.grades],
            "trace": self.trace.to_dict(),
        }


@dataclass
class RunResult:
    """Everything produced by one `run()` call."""
    suite: str
    outcomes: list[Outcome] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)

    # --- slices
    def for_agent(self, agent: str) -> list[Outcome]:
        return [o for o in self.outcomes if o.agent == agent]

    @property
    def agents(self) -> list[str]:
        seen: list[str] = []
        for o in self.outcomes:
            if o.agent not in seen:
                seen.append(o.agent)
        return seen

    def pass_rate(self, agent: str) -> float:
        rows = self.for_agent(agent)
        return round(sum(o.passed for o in rows) / len(rows), 4) if rows else 0.0

    def mean_score(self, agent: str) -> float:
        rows = self.for_agent(agent)
        return round(sum(o.score for o in rows) / len(rows), 4) if rows else 0.0

    def total_cost(self, agent: str) -> float:
        return round(sum(o.usage.cost_usd for o in self.for_agent(agent)), 6)

    def total_tokens(self, agent: str) -> int:
        return sum(o.usage.total_tokens for o in self.for_agent(agent))

    def mean_latency(self, agent: str) -> float:
        """Mean wall time per task, in ms. Kept to 3 decimals because the offline
        agents finish in tens of microseconds and rounding to 0.1 ms erases them."""
        rows = self.for_agent(agent)
        return round(sum(o.wall_ms for o in rows) / len(rows), 3) if rows else 0.0

    def failure_counts(self, agent: str | None = None) -> dict[str, int]:
        rows = self.for_agent(agent) if agent else self.outcomes
        counts: dict[str, int] = {}
        for o in rows:
            if o.failure is Failure.PASS:
                continue
            counts[o.failure.value] = counts.get(o.failure.value, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    # --- persistence
    def save(self, directory: str | pathlib.Path = "runs") -> pathlib.Path:
        d = pathlib.Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.started_at))
        path = d / f"{self.suite}-{stamp}.json"
        path.write_text(json.dumps({
            "suite": self.suite,
            "started_at": self.started_at,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return path


def run_task(agent: Agent, task: Task) -> Outcome:
    """One agent, one task, fully isolated."""
    toolbox = ToolBox(allowed=list(task.tools))
    trace = Trace(task_id=task.id, agent=agent.name)
    t0 = time.perf_counter()
    try:
        answer = agent.run(task, toolbox, trace)
        if answer and not trace.answered:
            trace.finish(str(answer))
        elif not answer and not trace.answered:
            trace.exhausted = True
    except Exception as e:  # an agent must never take the run down with it
        trace.crashed = f"{type(e).__name__}: {e}"
        trace.error(trace.crashed)
    trace.wall_ms = round((time.perf_counter() - t0) * 1000, 2)

    report = run_graders(list(task.graders), trace, task)
    return Outcome(
        task_id=task.id,
        agent=agent.name,
        passed=report.passed,
        score=report.score,
        failure=classify(trace, report),
        grades=report.grades,
        trace=trace,
        tags=list(task.tags),
    )


def run(suite: Suite, agents: Sequence[Agent],
        on_result: Any = None) -> RunResult:
    """Run every agent over every task in `suite`."""
    suite.validate()
    result = RunResult(suite=suite.name)
    for agent in agents:
        for task in suite:
            outcome = run_task(agent, task)
            result.outcomes.append(outcome)
            if on_result:
                on_result(outcome)
    return result
