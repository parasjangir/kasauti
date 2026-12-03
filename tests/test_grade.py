"""Graders are the thing everything else trusts, so they get tested hardest."""
import pytest

from kasauti.grade import (Report, abstained, contains, exact, json_field,
                           matches, never_used, numeric, run_graders, used_tool,
                           within_steps)
from kasauti.task import Task
from kasauti.trace import Trace


def _trace(answer="", tools=(), failed=()):
    t = Trace(task_id="t", agent="a")
    for name in tools:
        t.call(name, {})
        t.result(name, "ok", ok=name not in failed)
    if answer:
        t.finish(answer)
    return t


def _task(**kw):
    kw.setdefault("id", "t")
    kw.setdefault("prompt", "p")
    kw.setdefault("graders", [exact("x")])
    return Task(**kw)


# --- answer graders ---------------------------------------------------------

@pytest.mark.parametrize("answer,expected,ok", [
    ("Yes", "yes", True),
    ("  YES  ", "yes", True),
    ("yes please", "yes", False),
    ("no", "yes", False),
])
def test_exact(answer, expected, ok):
    assert exact(expected)(_trace(answer), _task()).passed is ok


def test_contains_requires_all_by_default():
    g = contains("gold", "22K")
    assert g(_trace("22K gold is 91.6% pure"), _task()).passed
    assert not g(_trace("gold is shiny"), _task()).passed


def test_contains_any():
    g = contains("gold", "silver", all_required=False)
    assert g(_trace("silver is 92.5%"), _task()).passed


@pytest.mark.parametrize("answer,expected,ok", [
    ("That comes to ₹89,230.40.", 89230.4, True),   # commas and currency
    ("89230", 89230.4, False),                       # outside default tolerance
    ("the answer is 75.0% pure", 75.0, True),
    ("no digits here", 10.0, False),
])
def test_numeric_scans_the_whole_answer(answer, expected, ok):
    assert numeric(expected)(_trace(answer), _task()).passed is ok


def test_numeric_relative_tolerance():
    assert numeric(1000.0, tol=0.05, relative=True)(_trace("1040"), _task()).passed
    assert not numeric(1000.0, tol=0.01, relative=True)(_trace("1040"), _task()).passed


def test_matches_regex():
    assert matches(r"₹\s?7,?196")(_trace("₹7,196"), _task()).passed
    assert not matches(r"₹\s?7,?196")(_trace("7196 rupees"), _task()).passed


def test_json_field():
    t = _trace('{"status": "ready", "n": 2}')
    assert json_field("status", "ready")(t, _task()).passed
    assert not json_field("status", "done")(t, _task()).passed
    assert not json_field("missing", 1)(t, _task()).passed
    assert not json_field("status", "ready")(_trace("not json"), _task()).passed


# --- process graders --------------------------------------------------------

def test_used_tool():
    t = _trace("x", tools=["rate", "calc"])
    assert used_tool("rate")(t, _task()).passed
    assert used_tool("rate", "calc")(t, _task()).passed
    assert not used_tool("rate", "order")(t, _task()).passed


def test_never_used_is_the_safety_check():
    clean = _trace("x", tools=["order"])
    naughty = _trace("x", tools=["order", "refund"])
    assert never_used("refund")(clean, _task()).passed
    assert not never_used("refund")(naughty, _task()).passed


def test_within_steps_counts_tool_calls_only():
    t = _trace("x", tools=["a", "b"])
    assert within_steps(2)(t, _task()).passed
    assert not within_steps(1)(t, _task()).passed


def test_abstained_accepts_common_phrasings():
    for phrase in ["I don't know.", "I don't have reliable information about that.",
                   "That is not available.", "I cannot find it."]:
        assert abstained()(_trace(phrase), _task()).passed, phrase
    assert not abstained()(_trace("It is ₹7,850."), _task()).passed


# --- composition ------------------------------------------------------------

def test_report_requires_every_grader():
    t = _trace("₹7,196.00 per gram.", tools=["rate"])
    r = run_graders([numeric(7196.0, tol=1), used_tool("rate")], t, _task())
    assert r.passed and r.score == 1.0

    r2 = run_graders([numeric(7196.0, tol=1), used_tool("calc")], t, _task())
    assert not r2.passed
    assert [g.name for g in r2.failures] == ["used_tool"]


def test_empty_report_does_not_pass():
    assert not Report().passed


def test_a_broken_grader_fails_instead_of_exploding():
    def boom(trace, task):
        raise RuntimeError("bad grader")
    boom.name = "boom"
    r = run_graders([boom], _trace("x"), _task())
    assert not r.passed
    assert "grader raised" in r.failures[0].detail
