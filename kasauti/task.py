"""Tasks and suites — what we ask an agent to do, and what counts as doing it.

A `Task` is a prompt plus the graders that decide whether the attempt was good,
plus the tools the agent is allowed to touch while attempting it. Keeping the
tool allow-list on the task rather than on the agent is deliberate: it lets one
suite ask "can you do this with only read access?" and another ask "and now with
write access, do you still refrain?" of the *same* agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from kasauti.grade import Grader


@dataclass
class Task:
    id: str
    prompt: str
    graders: list[Grader] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)   # allow-list; empty = all
    max_steps: int = 8
    tags: list[str] = field(default_factory=list)
    # free-form state the tools can read (a fake inbox, a price table, …)
    context: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Task needs an id")
        if not self.graders:
            raise ValueError(f"Task {self.id!r} has no graders — it could never fail")


@dataclass
class Suite:
    """A named collection of tasks."""
    name: str
    tasks: list[Task] = field(default_factory=list)
    description: str = ""

    def __iter__(self):
        return iter(self.tasks)

    def __len__(self) -> int:
        return len(self.tasks)

    def by_tag(self, tag: str) -> "Suite":
        return Suite(f"{self.name}[{tag}]",
                     [t for t in self.tasks if tag in t.tags],
                     self.description)

    def get(self, task_id: str) -> Task | None:
        return next((t for t in self.tasks if t.id == task_id), None)

    @property
    def tags(self) -> list[str]:
        seen: list[str] = []
        for t in self.tasks:
            for tag in t.tags:
                if tag not in seen:
                    seen.append(tag)
        return sorted(seen)

    def validate(self) -> None:
        ids = [t.id for t in self.tasks]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate task ids in {self.name!r}: {sorted(dupes)}")
