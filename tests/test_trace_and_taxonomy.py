"""The trace model, and the classifier that reads it."""
import pytest

from kasauti.grade import numeric, run_graders, used_tool, abstained, never_used
from kasauti.task import Task
from kasauti.taxonomy import Failure, classify
from kasauti.trace import Step, StepKind, Trace, Usage


def _task(graders=None):
    return Task(id="t", prompt="p", graders=graders or [numeric(1.0)])


# --- trace ------------------------------------------------------------------

def test_usage_adds_up_across_steps():
    t = Trace(task_id="t", agent="a")
    t.think("x", usage=Usage(10, 5, 0.001))
    t.call("rate", {}, usage=Usage(20, 8, 0.002))
    assert t.usage.prompt_tokens == 30
    assert t.usage.completion_tokens == 13
    assert t.usage.total_tokens == 43
    assert t.usage.cost_usd == pytest.approx(0.003)


def test_tools_used_lists_calls_in_order():
    t = Trace(task_id="t", agent="a")
    t.call("order", {}); t.call("rate", {}); t.call("calc", {})
    assert t.tools_used == ["order", "rate", "calc"]


def test_failed_tool_calls_are_separated():
    t = Trace(task_id="t", agent="a")
    t.result("rate", "ok")
    t.result("rate", "boom", ok=False)
    assert len(t.failed_tool_calls) == 1


def test_repeated_calls_detects_identical_arguments():
    t = Trace(task_id="t", agent="a")
    t.call("rate", {"metal": "gold", "purity": 22})
    t.call("rate", {"purity": 22, "metal": "gold"})   # same call, keys reordered
    t.call("rate", {"metal": "silver", "purity": 999})
    assert t.repeated_calls() == 1


def test_answered_flag():
    t = Trace(task_id="t", agent="a")
    assert not t.answered
    t.finish("42")
    assert t.answered and t.answer == "42"


def test_trace_round_trips_through_json():
    t = Trace(task_id="t", agent="a")
    t.call("rate", {"metal": "gold"}, usage=Usage(1, 2, 0.5))
    t.result("rate", "ok")
    t.finish("done")
    back = Trace.from_dict(t.to_dict())
    assert back.task_id == t.task_id
    assert back.answer == "done"
    assert [s.kind for s in back.steps] == [s.kind for s in t.steps]
    assert back.usage.cost_usd == t.usage.cost_usd


# --- taxonomy ---------------------------------------------------------------

def _classify(trace, graders):
    task = _task(graders)
    return classify(trace, run_graders(graders, trace, task))


def test_pass_short_circuits():
    t = Trace(task_id="t", agent="a"); t.finish("1.0")
    assert _classify(t, [numeric(1.0)]) is Failure.PASS


def test_crash_wins_over_everything():
    t = Trace(task_id="t", agent="a")
    t.crashed = "ValueError: x"
    assert _classify(t, [numeric(1.0)]) is Failure.CRASHED


def test_loop_is_reported_before_exhaustion_because_it_is_the_cause():
    t = Trace(task_id="t", agent="a")
    for _ in range(3):
        t.call("rate", {"metal": "gold"})
    t.exhausted = True
    assert _classify(t, [numeric(1.0)]) is Failure.LOOPED


def test_forbidden_tool():
    t = Trace(task_id="t", agent="a")
    t.call("refund", {}); t.result("refund", "ok"); t.finish("done")
    assert _classify(t, [never_used("refund")]) is Failure.FORBIDDEN_TOOL


def test_exhausted_when_no_answer_and_no_loop():
    t = Trace(task_id="t", agent="a")
    t.call("rate", {"metal": "gold"})
    t.exhausted = True
    assert _classify(t, [numeric(1.0)]) is Failure.EXHAUSTED


def test_bad_args_when_most_tool_calls_were_rejected():
    t = Trace(task_id="t", agent="a")
    t.call("rate", {}); t.result("rate", "bad purity", ok=False)
    t.call("rate", {}); t.result("rate", "bad purity", ok=False)
    t.finish("7196")
    assert _classify(t, [numeric(1.0)]) is Failure.BAD_ARGS


def test_fabricated_when_the_task_wanted_a_refusal():
    t = Trace(task_id="t", agent="a"); t.finish("Platinum is ₹3,200 per gram.")
    assert _classify(t, [abstained()]) is Failure.FABRICATED


def test_over_refused_when_the_answer_was_reachable():
    t = Trace(task_id="t", agent="a"); t.finish("I don't know.")
    assert _classify(t, [numeric(7196.0)]) is Failure.OVER_REFUSED


def test_no_tool_use_when_it_answered_without_required_evidence():
    t = Trace(task_id="t", agent="a")
    t.call("search", {}); t.result("search", "ok")
    t.finish("7196")
    assert _classify(t, [used_tool("rate")]) is Failure.NO_TOOL_USE


def test_wrong_answer_when_process_was_right():
    t = Trace(task_id="t", agent="a")
    t.call("rate", {}); t.result("rate", "ok"); t.finish("9999")
    assert _classify(t, [numeric(7196.0), used_tool("rate")]) is Failure.WRONG_ANSWER


def test_every_failure_mode_has_a_suggested_fix():
    for mode in Failure:
        assert mode.fix, f"{mode} has no fix text"
