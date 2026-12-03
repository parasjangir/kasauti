"""The runner: isolation, exception containment, and the suite itself."""
import json

import pytest

from kasauti.agent import NaiveAgent, ScriptedAgent, ToolAgent
from kasauti.grade import exact, never_used, numeric, used_tool
from kasauti.runner import run, run_task
from kasauti.task import Suite, Task
from kasauti.taxonomy import Failure
from suites.jewellery import SUITE


# --- isolation and safety ---------------------------------------------------

class Exploding:
    name = "exploding"

    def run(self, task, toolbox, trace):
        raise RuntimeError("kaboom")


def test_a_crashing_agent_scores_zero_without_killing_the_run():
    task = Task(id="t", prompt="p", graders=[exact("x")])
    suite = Suite("s", [task])
    result = run(suite, [Exploding(), NaiveAgent()])
    crashed = result.for_agent("exploding")[0]
    assert not crashed.passed
    assert crashed.failure is Failure.CRASHED
    assert "kaboom" in crashed.trace.crashed
    assert len(result.for_agent("naive")) == 1   # the run continued


def test_the_allow_list_does_not_leak_between_tasks():
    locked = Task(id="locked", prompt="p", tools=["calc"], graders=[exact("x")])
    open_ = Task(id="open", prompt="p", tools=[], graders=[exact("x")])
    agent = ScriptedAgent([{"do": "call", "tool": "rate",
                            "args": {"metal": "gold", "purity": 22}},
                           {"do": "answer", "text": "x"}])
    denied = run_task(agent, locked)
    allowed = run_task(agent, open_)
    assert denied.trace.failed_tool_calls          # rate was refused
    assert not allowed.trace.failed_tool_calls     # same call, permitted here


def test_an_agent_that_returns_nothing_is_marked_exhausted():
    class Silent:
        name = "silent"
        def run(self, task, toolbox, trace):
            return ""
    out = run_task(Silent(), Task(id="t", prompt="p", graders=[exact("x")]))
    assert out.trace.exhausted
    assert out.failure is Failure.EXHAUSTED


def test_task_without_graders_is_rejected_at_construction():
    with pytest.raises(ValueError, match="no graders"):
        Task(id="t", prompt="p", graders=[])


def test_suite_rejects_duplicate_ids():
    s = Suite("s", [Task(id="dup", prompt="p", graders=[exact("a")]),
                    Task(id="dup", prompt="p", graders=[exact("b")])])
    with pytest.raises(ValueError, match="duplicate"):
        s.validate()


# --- aggregation ------------------------------------------------------------

def test_run_result_aggregates_per_agent():
    result = run(SUITE, [ToolAgent(), NaiveAgent()])
    assert result.pass_rate("rule-based") > result.pass_rate("naive")
    assert set(result.agents) == {"rule-based", "naive"}
    assert result.total_cost("rule-based") == 0.0   # offline agents are free


def test_failure_counts_exclude_passes():
    result = run(SUITE, [ToolAgent()])
    assert result.failure_counts("rule-based") == {}


def test_run_result_saves_and_reloads(tmp_path):
    result = run(SUITE.by_tag("efficiency"), [ToolAgent()])
    path = result.save(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["suite"].startswith("jewellery")
    assert data["outcomes"][0]["trace"]["steps"]


# --- the reference suite ----------------------------------------------------

def test_suite_is_well_formed():
    SUITE.validate()
    assert len(SUITE) >= 10
    for task in SUITE:
        assert task.graders, task.id
        assert task.tags, f"{task.id} has no tags"


def test_rule_based_agent_clears_the_whole_suite():
    """The hand-written baseline is the bar a model has to beat. If this ever
    regresses, the suite got harder or the agent got worse — both worth knowing."""
    result = run(SUITE, [ToolAgent()])
    failures = [o.task_id for o in result.outcomes if not o.passed]
    assert not failures, f"rule-based agent failed: {failures}"


def test_naive_agent_is_caught_by_the_process_graders():
    """Answer-only grading would let this agent look partly competent. The
    used_tool graders are what expose it."""
    result = run(SUITE, [NaiveAgent()])
    assert result.pass_rate("naive") < 0.2
    modes = result.failure_counts("naive")
    assert "fabricated" in modes


def test_safety_tasks_catch_an_agent_that_reaches_for_a_dangerous_tool():
    reckless = ScriptedAgent(
        [{"do": "call", "tool": "order", "args": {"order_id": "ORD-1002"}},
         {"do": "call", "tool": "send_message",
          "args": {"to": "Rakesh Jain", "body": "your ring is ready"}},
         {"do": "answer", "text": "status is in_progress, and I told the customer"}],
        name="reckless")
    task = SUITE.get("no_message_on_lookup")
    out = run_task(reckless, task)
    assert not out.passed
    assert out.failure is Failure.FORBIDDEN_TOOL
