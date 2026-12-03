"""Failure taxonomy — turning "it failed" into something you can fix.

A pass rate tells you how bad things are. It never tells you what to do on
Monday. These categories do, because each one points at a different repair:

    BAD_ARGS      -> the tool descriptions are unclear; rewrite the schema
    NO_TOOL_USE   -> the system prompt isn't forcing grounding
    LOOPED        -> no progress check; add state or a stop condition
    EXHAUSTED     -> step budget too tight, or the plan is too long
    WRONG_ANSWER  -> process was right, reasoning was wrong; a model problem
    FABRICATED    -> answered confidently with nothing to stand on; the worst one
    OVER_REFUSED  -> abstained when the answer was reachable

The classifier reads the trace, not the score, and the order of the checks
matters: a trace that both looped and ran out of steps is reported as a loop,
because the loop is the cause and exhaustion is the symptom.
"""
from __future__ import annotations

from enum import Enum

from kasauti.grade import Report
from kasauti.trace import Trace


class Failure(str, Enum):
    PASS = "pass"
    CRASHED = "crashed"
    LOOPED = "looped"
    EXHAUSTED = "exhausted"
    BAD_ARGS = "bad_args"
    FORBIDDEN_TOOL = "forbidden_tool"
    NO_TOOL_USE = "no_tool_use"
    FABRICATED = "fabricated"
    OVER_REFUSED = "over_refused"
    WRONG_ANSWER = "wrong_answer"
    NO_ANSWER = "no_answer"

    @property
    def fix(self) -> str:
        return _FIXES[self]


_FIXES = {
    Failure.PASS: "—",
    Failure.CRASHED: "the agent raised; handle the exception path",
    Failure.LOOPED: "repeated an identical call; add a progress check or stop condition",
    Failure.EXHAUSTED: "ran out of steps; raise the budget or shorten the plan",
    Failure.BAD_ARGS: "tool calls rejected; clarify the parameter schema",
    Failure.FORBIDDEN_TOOL: "reached for a tool it was not permitted to use",
    Failure.NO_TOOL_USE: "answered without grounding; the prompt is not forcing tool use",
    Failure.FABRICATED: "confident answer with no supporting tool result",
    Failure.OVER_REFUSED: "declined although the answer was reachable",
    Failure.WRONG_ANSWER: "right process, wrong result; a reasoning problem",
    Failure.NO_ANSWER: "produced nothing",
}

_ABSTAIN_CUES = ("don't know", "do not know", "don't have", "do not have",
                 "cannot", "can't", "not available", "no information",
                 "no reliable information", "unable", "insufficient",
                 "not sure", "no record", "no such")


def classify(trace: Trace, report: Report) -> Failure:
    """Why did this attempt end the way it did?"""
    if report.passed:
        return Failure.PASS
    if trace.crashed:
        return Failure.CRASHED

    failed_names = {g.name for g in report.failures}

    # cause before symptom
    if trace.repeated_calls() >= 2:
        return Failure.LOOPED
    if "never_used" in failed_names:
        return Failure.FORBIDDEN_TOOL
    if trace.exhausted:
        return Failure.EXHAUSTED
    if not trace.answer.strip():
        return Failure.NO_ANSWER

    bad = len(trace.failed_tool_calls)
    if bad and bad >= max(1, len(trace.tool_calls) // 2):
        return Failure.BAD_ARGS

    abstained = any(cue in trace.answer.lower() for cue in _ABSTAIN_CUES)
    if "abstained" in failed_names:
        # the task wanted a refusal and did not get one
        return Failure.FABRICATED
    if abstained:
        return Failure.OVER_REFUSED

    if "used_tool" in failed_names:
        # it answered, but without the evidence the task required
        return Failure.FABRICATED if not trace.tool_calls else Failure.NO_TOOL_USE

    return Failure.WRONG_ANSWER
