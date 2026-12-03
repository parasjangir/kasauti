"""Rendering a run as something a human reads in ten seconds."""
from __future__ import annotations

from kasauti.runner import RunResult
from kasauti.taxonomy import Failure

_TICK, _CROSS = "✓", "✗"


def _bar(frac: float, width: int = 18) -> str:
    filled = round(frac * width)
    return "█" * filled + "·" * (width - filled)


def leaderboard(result: RunResult) -> str:
    rows = []
    head = f"{'agent':<16}{'pass':>7}  {'':<18}  {'score':>6}{'tools':>7}{'per task':>11}{'cost':>9}"
    rows.append(head)
    rows.append("─" * len(head))
    ranked = sorted(result.agents, key=lambda a: -result.pass_rate(a))
    for a in ranked:
        pr = result.pass_rate(a)
        outs = result.for_agent(a)
        n_calls = sum(len(o.trace.tool_calls) for o in outs)
        cost = result.total_cost(a)
        cost_s = f"${cost:.4f}" if cost else "free"
        ms = result.mean_latency(a)
        speed = f"{ms:.0f}ms" if ms >= 1 else f"{ms * 1000:.0f}µs"
        rows.append(
            f"{a:<16}{pr:>6.0%}  {_bar(pr)}  {result.mean_score(a):>6.2f}"
            f"{n_calls:>7}{speed:>11}{cost_s:>9}"
        )
    return "\n".join(rows)


def failure_breakdown(result: RunResult) -> str:
    out = []
    for a in result.agents:
        counts = result.failure_counts(a)
        if not counts:
            out.append(f"{a}: no failures")
            continue
        out.append(f"{a}:")
        for mode, n in counts.items():
            out.append(f"   {n:>2} × {mode:<16} {Failure(mode).fix}")
    return "\n".join(out)


def task_matrix(result: RunResult) -> str:
    """Tasks down the side, agents across — where exactly each one breaks."""
    agents = result.agents
    task_ids = []
    for o in result.outcomes:
        if o.task_id not in task_ids:
            task_ids.append(o.task_id)
    width = max((len(t) for t in task_ids), default=10) + 2
    head = " " * width + "".join(f"{a[:12]:>14}" for a in agents)
    rows = [head, "─" * len(head)]
    for tid in task_ids:
        line = f"{tid:<{width}}"
        for a in agents:
            o = next((x for x in result.outcomes
                      if x.task_id == tid and x.agent == a), None)
            if o is None:
                line += f"{'-':>14}"
            elif o.passed:
                line += f"{_TICK:>14}"
            else:
                line += f"{_CROSS + ' ' + o.failure.value[:10]:>14}"
        rows.append(line)
    return "\n".join(rows)


def tag_table(result: RunResult) -> str:
    tags: list[str] = []
    for o in result.outcomes:
        for t in o.tags:
            if t not in tags:
                tags.append(t)
    tags.sort()
    if not tags:
        return ""
    agents = result.agents
    width = max(len(t) for t in tags) + 2
    head = f"{'tag':<{width}}" + "".join(f"{a[:12]:>14}" for a in agents)
    rows = [head, "─" * len(head)]
    for tag in tags:
        line = f"{tag:<{width}}"
        for a in agents:
            rows_for = [o for o in result.outcomes if o.agent == a and tag in o.tags]
            if not rows_for:
                line += f"{'-':>14}"
            else:
                pr = sum(o.passed for o in rows_for) / len(rows_for)
                line += f"{pr:>13.0%} "
        rows.append(line)
    return "\n".join(rows)


def render(result: RunResult) -> str:
    n_tasks = len({o.task_id for o in result.outcomes})
    parts = [
        f"\nKasauti — suite '{result.suite}' · {n_tasks} tasks × {len(result.agents)} agents",
        "=" * 72,
        "",
        leaderboard(result),
        "",
        "Where it breaks",
        "─" * 72,
        task_matrix(result),
        "",
        "By capability",
        "─" * 72,
        tag_table(result),
        "",
        "Failure modes → what to fix",
        "─" * 72,
        failure_breakdown(result),
        "",
    ]
    return "\n".join(p for p in parts if p is not None)


def trace_view(result: RunResult, task_id: str, agent: str) -> str:
    """The full step-by-step record of one attempt."""
    o = next((x for x in result.outcomes
              if x.task_id == task_id and x.agent == agent), None)
    if o is None:
        return f"no outcome for {task_id} / {agent}"
    lines = [
        f"\n{task_id} · {agent} · {'PASS' if o.passed else 'FAIL — ' + o.failure.value}",
        "─" * 72,
    ]
    for i, s in enumerate(o.trace.steps, 1):
        mark = " " if s.ok else "!"
        if s.kind.value == "tool_call":
            lines.append(f"{i:>2}{mark} call  {s.tool}({_fmt_args(s.args)})")
        elif s.kind.value == "tool_result":
            body = s.content if len(s.content) < 110 else s.content[:107] + "…"
            lines.append(f"{i:>2}{mark} ←     {body}")
        else:
            body = s.content if len(s.content) < 110 else s.content[:107] + "…"
            lines.append(f"{i:>2}{mark} {s.kind.value:<5} {body}")
    lines.append("")
    for g in o.grades:
        lines.append(f"   {_TICK if g.passed else _CROSS} {g.name}: {g.detail}")
    if not o.passed:
        lines.append(f"\n   → {o.failure.fix}")
    return "\n".join(lines)


def _fmt_args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())
