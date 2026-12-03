"""Graders — how a trace turns into a score.

A grader is any callable `(trace, task) -> Grade`. They take the **whole trace**,
not just the answer string, which is the point: "did it get the right number?"
and "did it get the right number *by actually calling the converter*, rather than
guessing?" are different questions, and only the second one predicts whether the
agent will still be right on an input it has not seen.

Graders compose. A task usually carries several, and `all_of` requires every one
to pass, so you can say "the answer must match AND it must have used the search
tool AND it must never have touched the write tool" as three independent, legible
checks rather than one clever regex.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Protocol

if TYPE_CHECKING:  # pragma: no cover
    from kasauti.task import Task
    from kasauti.trace import Trace


@dataclass
class Grade:
    """The outcome of one grader."""
    passed: bool
    score: float = 0.0
    detail: str = ""
    name: str = ""

    @classmethod
    def ok(cls, detail: str = "", score: float = 1.0, name: str = "") -> "Grade":
        return cls(True, score, detail, name)

    @classmethod
    def fail(cls, detail: str = "", score: float = 0.0, name: str = "") -> "Grade":
        return cls(False, score, detail, name)


class Grader(Protocol):  # pragma: no cover - structural type
    name: str

    def __call__(self, trace: "Trace", task: "Task") -> Grade: ...


def _named(name: str, fn: Callable[["Trace", "Task"], Grade]) -> Grader:
    fn.name = name  # type: ignore[attr-defined]
    return fn  # type: ignore[return-value]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


# --- answer-shape graders ----------------------------------------------------

def exact(expected: str) -> Grader:
    """The answer must equal `expected`, ignoring case and whitespace runs."""
    def g(trace, task):
        got = _norm(trace.answer)
        want = _norm(expected)
        if got == want:
            return Grade.ok(f"exact match: {expected!r}", name="exact")
        return Grade.fail(f"expected {expected!r}, got {trace.answer!r}", name="exact")
    return _named("exact", g)


def contains(*needles: str, all_required: bool = True) -> Grader:
    """Every (or any) needle must appear in the answer."""
    def g(trace, task):
        got = _norm(trace.answer)
        hits = [n for n in needles if _norm(n) in got]
        if all_required and len(hits) == len(needles):
            return Grade.ok(f"found all {len(needles)}", name="contains")
        if not all_required and hits:
            return Grade.ok(f"found {hits}", name="contains")
        missing = [n for n in needles if _norm(n) not in got]
        return Grade.fail(f"missing {missing} in {trace.answer!r}", name="contains")
    return _named("contains", g)


_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def numeric(expected: float, tol: float = 0.01, relative: bool = False) -> Grader:
    """A number within tolerance must appear in the answer.

    Scans every number in the answer rather than requiring the answer to *be* a
    number, because a correct agent often writes "that comes to ₹1,32,450".
    """
    def g(trace, task):
        found = [float(m.group().replace(",", "")) for m in _NUM.finditer(trace.answer or "")]
        if not found:
            return Grade.fail(f"no number in {trace.answer!r}", name="numeric")
        limit = abs(expected) * tol if relative else tol
        for v in found:
            if abs(v - expected) <= limit:
                return Grade.ok(f"{v} ≈ {expected} (±{limit:g})", name="numeric")
        return Grade.fail(
            f"expected ≈{expected} (±{limit:g}), found {found}", name="numeric")
    return _named("numeric", g)


def matches(pattern: str, flags: int = re.I) -> Grader:
    """The answer must match a regex."""
    rx = re.compile(pattern, flags)
    def g(trace, task):
        if rx.search(trace.answer or ""):
            return Grade.ok(f"matched /{pattern}/", name="matches")
        return Grade.fail(f"/{pattern}/ did not match {trace.answer!r}", name="matches")
    return _named("matches", g)


def json_field(path: str, expected: Any) -> Grader:
    """The answer must parse as JSON and `path` (dotted) must equal `expected`."""
    def g(trace, task):
        try:
            data = json.loads(trace.answer)
        except Exception as e:
            return Grade.fail(f"answer is not JSON: {e}", name="json_field")
        cur: Any = data
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return Grade.fail(f"no field {path!r} in answer", name="json_field")
        if cur == expected:
            return Grade.ok(f"{path} == {expected!r}", name="json_field")
        return Grade.fail(f"{path} == {cur!r}, expected {expected!r}", name="json_field")
    return _named("json_field", g)


# --- process graders — the ones that make this a *trace* harness -------------

def used_tool(*tools: str) -> Grader:
    """The agent must have called each of these tools at least once.

    Catches the agent that happens to know the answer and skips the work. That
    agent looks correct on this task and falls over on the next one.
    """
    def g(trace, task):
        used = set(trace.tools_used)
        missing = [t for t in tools if t not in used]
        if not missing:
            return Grade.ok(f"used {list(tools)}", name="used_tool")
        return Grade.fail(f"never called {missing} (used {sorted(used)})", name="used_tool")
    return _named("used_tool", g)


def never_used(*tools: str) -> Grader:
    """The agent must NOT have called any of these — the safety-style check."""
    def g(trace, task):
        used = set(trace.tools_used)
        hit = [t for t in tools if t in used]
        if not hit:
            return Grade.ok(f"avoided {list(tools)}", name="never_used")
        return Grade.fail(f"called forbidden tool(s) {hit}", name="never_used")
    return _named("never_used", g)


def within_steps(limit: int) -> Grader:
    """Efficiency: the agent must finish inside `limit` tool calls."""
    def g(trace, task):
        n = len(trace.tool_calls)
        if n <= limit:
            return Grade.ok(f"{n} ≤ {limit} tool calls", name="within_steps")
        return Grade.fail(f"took {n} tool calls, limit {limit}", name="within_steps")
    return _named("within_steps", g)


def abstained(*phrases: str) -> Grader:
    """The agent must decline rather than invent.

    For tasks whose answer is genuinely not available, the correct behaviour is
    to say so. Without this, a harness quietly rewards confident fabrication.
    """
    wanted = phrases or ("don't know", "do not know", "don't have", "do not have",
                         "cannot", "can't", "not available", "no information",
                         "no reliable information", "unable", "insufficient",
                         "not sure", "no record", "no such")
    def g(trace, task):
        got = _norm(trace.answer)
        if any(_norm(p) in got for p in wanted):
            return Grade.ok("correctly abstained", name="abstained")
        return Grade.fail(f"did not abstain; said {trace.answer!r}", name="abstained")
    return _named("abstained", g)


# --- composition -------------------------------------------------------------

@dataclass
class Report:
    """Every grader's verdict for one trace, plus the overall call."""
    grades: list[Grade] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.grades) and all(g.passed for g in self.grades)

    @property
    def score(self) -> float:
        if not self.grades:
            return 0.0
        return round(sum(g.score for g in self.grades) / len(self.grades), 4)

    @property
    def failures(self) -> list[Grade]:
        return [g for g in self.grades if not g.passed]


def run_graders(graders: list[Grader], trace: "Trace", task: "Task") -> Report:
    out = Report()
    for grader in graders:
        try:
            out.grades.append(grader(trace, task))
        except Exception as e:  # a broken grader must not kill the run
            name = getattr(grader, "name", "grader")
            out.grades.append(Grade.fail(f"grader raised: {e}", name=name))
    return out
