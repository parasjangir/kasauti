"""The trace: a complete, replayable record of one agent attempt.

Most agent "evaluation" scores the final string and throws away everything that
produced it. That tells you *that* an agent failed and nothing about *why* — and
why is the only part you can act on. An agent that called the right tool with a
hallucinated argument needs a different fix from one that looped until it ran out
of steps, which needs a different fix again from one that got the tool right and
the arithmetic wrong.

So the unit of record here is not a score, it is a `Trace`: every step the agent
took, the arguments it passed, what came back, how long it took and what it cost.
Scores are derived from traces. Traces are never derived from scores.

Everything is a plain dataclass that round-trips through JSON, so a run captured
on one machine can be replayed, re-graded or diffed on another.
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class StepKind(str, Enum):
    """What happened in one step of the agent loop."""
    THINK = "think"          # the model produced reasoning / a plan
    TOOL_CALL = "tool_call"  # the model asked to run a tool
    TOOL_RESULT = "tool_result"
    ANSWER = "answer"        # the model produced its final answer
    ERROR = "error"          # the step blew up


@dataclass
class Usage:
    """Token and money accounting for a single model call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cost_usd=round(self.cost_usd + other.cost_usd, 8),
        )


@dataclass
class Step:
    """One observable event in the agent loop."""
    kind: StepKind
    content: str = ""
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    latency_ms: float = 0.0
    usage: Usage = field(default_factory=Usage)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Step":
        d = dict(d)
        d["kind"] = StepKind(d["kind"])
        d["usage"] = Usage(**d.get("usage", {}))
        return cls(**d)


@dataclass
class Trace:
    """Everything that happened during one agent's attempt at one task."""
    task_id: str
    agent: str
    steps: list[Step] = field(default_factory=list)
    answer: str = ""
    started_at: float = field(default_factory=time.time)
    wall_ms: float = 0.0
    # set by the runner when the agent hits the step ceiling without answering
    exhausted: bool = False
    # set when the agent itself raised
    crashed: str | None = None
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    # --- recording ---------------------------------------------------------

    def add(self, step: Step) -> Step:
        self.steps.append(step)
        return step

    def think(self, content: str, **kw: Any) -> Step:
        return self.add(Step(StepKind.THINK, content=content, **kw))

    def call(self, tool: str, args: dict[str, Any], **kw: Any) -> Step:
        return self.add(Step(StepKind.TOOL_CALL, tool=tool, args=args, **kw))

    def result(self, tool: str, content: str, ok: bool = True, **kw: Any) -> Step:
        return self.add(Step(StepKind.TOOL_RESULT, tool=tool, content=content, ok=ok, **kw))

    def finish(self, answer: str, **kw: Any) -> Step:
        self.answer = answer
        return self.add(Step(StepKind.ANSWER, content=answer, **kw))

    def error(self, content: str, **kw: Any) -> Step:
        return self.add(Step(StepKind.ERROR, content=content, ok=False, **kw))

    # --- derived views -----------------------------------------------------

    @property
    def usage(self) -> Usage:
        total = Usage()
        for s in self.steps:
            total = total + s.usage
        return total

    @property
    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.kind is StepKind.TOOL_CALL]

    @property
    def tools_used(self) -> list[str]:
        return [s.tool for s in self.tool_calls if s.tool]

    @property
    def failed_tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.kind is StepKind.TOOL_RESULT and not s.ok]

    @property
    def answered(self) -> bool:
        return any(s.kind is StepKind.ANSWER for s in self.steps)

    def repeated_calls(self) -> int:
        """How many tool calls exactly repeat an earlier one — the signature of a loop."""
        seen: set[str] = set()
        repeats = 0
        for s in self.tool_calls:
            key = f"{s.tool}:{json.dumps(s.args, sort_keys=True, default=str)}"
            if key in seen:
                repeats += 1
            seen.add(key)
        return repeats

    # --- persistence -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task_id": self.task_id,
            "agent": self.agent,
            "answer": self.answer,
            "started_at": self.started_at,
            "wall_ms": self.wall_ms,
            "exhausted": self.exhausted,
            "crashed": self.crashed,
            "steps": [s.to_dict() for s in self.steps],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Trace":
        steps = [Step.from_dict(s) for s in d.get("steps", [])]
        t = cls(
            task_id=d["task_id"],
            agent=d["agent"],
            answer=d.get("answer", ""),
            started_at=d.get("started_at", 0.0),
            wall_ms=d.get("wall_ms", 0.0),
            exhausted=d.get("exhausted", False),
            crashed=d.get("crashed"),
            run_id=d.get("run_id", uuid.uuid4().hex[:12]),
        )
        t.steps = steps
        return t
