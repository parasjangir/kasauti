"""Kasauti (कसौटी) — the touchstone for tool-using agents.

A kasauti is the black stone a jeweller rubs gold against: the streak it leaves
tells you the purity. You cannot tell by looking at the piece.

Same problem with agents. The final answer looks fine right up until it isn't,
so this harness grades the *streak* — the whole trace of what the agent actually
did — and not just what it said at the end.
"""
from kasauti.agent import Agent, LLMAgent, NaiveAgent, ScriptedAgent, ToolAgent
from kasauti.grade import (Grade, Report, abstained, contains, exact, json_field,
                           matches, never_used, numeric, used_tool, within_steps)
from kasauti.runner import Outcome, RunResult, run, run_task
from kasauti.task import Suite, Task
from kasauti.taxonomy import Failure, classify
from kasauti.tools import ToolBox, ToolError, tool
from kasauti.trace import Step, StepKind, Trace, Usage

__version__ = "0.1.0"

__all__ = [
    "Agent", "LLMAgent", "NaiveAgent", "ScriptedAgent", "ToolAgent",
    "Grade", "Report", "abstained", "contains", "exact", "json_field",
    "matches", "never_used", "numeric", "used_tool", "within_steps",
    "Outcome", "RunResult", "run", "run_task",
    "Suite", "Task", "Failure", "classify",
    "ToolBox", "ToolError", "tool",
    "Step", "StepKind", "Trace", "Usage",
]
