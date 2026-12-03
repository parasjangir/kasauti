"""Kasauti dashboard — run the suite, then read the traces.

The leaderboard is the least interesting thing on this page. The point is the
step-by-step trace underneath it: the number is a claim, the trace is the
evidence.
"""
from __future__ import annotations

import pathlib
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from kasauti.agent import LLMAgent, NaiveAgent, ToolAgent
from kasauti.runner import run
from kasauti.taxonomy import Failure
from suites.jewellery import SUITE

st.set_page_config(page_title="Kasauti", page_icon="⚖️", layout="wide")

PASS, FAIL = "✓", "✗"


@st.cache_data(show_spinner=False)
def execute(agent_names: tuple[str, ...], tag: str | None):
    pool = {"naive": NaiveAgent(), "rule-based": ToolAgent()}
    if LLMAgent.available():
        pool["llama-3.3-70b"] = LLMAgent(model="llama-3.3-70b-versatile",
                                         name="llama-3.3-70b")
        pool["llama-3.1-8b"] = LLMAgent(model="llama-3.1-8b-instant",
                                        name="llama-3.1-8b")
    suite = SUITE.by_tag(tag) if tag and tag != "all" else SUITE
    agents = [pool[n] for n in agent_names if n in pool]
    return run(suite, agents)


# --- sidebar ----------------------------------------------------------------

with st.sidebar:
    st.title("⚖️ Kasauti")
    st.caption("कसौटी — the touchstone a jeweller rubs gold against. "
               "The streak tells you the purity; the piece never does.")
    st.divider()

    options = ["naive", "rule-based"]
    if LLMAgent.available():
        options += ["llama-3.3-70b", "llama-3.1-8b"]
    else:
        st.info("`GROQ_API_KEY` not set — the two offline agents are running. "
                "Add a key to put live models on the leaderboard.", icon="🔌")

    picked = st.multiselect("agents", options, default=options)
    tag = st.selectbox("capability", ["all"] + SUITE.tags)
    st.divider()
    st.caption(f"suite **{SUITE.name}** · {len(SUITE)} tasks\n\n{SUITE.description}")

if not picked:
    st.warning("Pick at least one agent.")
    st.stop()

result = execute(tuple(picked), tag)
if not result.outcomes:
    st.warning("No tasks matched.")
    st.stop()

# --- headline ---------------------------------------------------------------

st.title("Agent scorecard")
n_tasks = len({o.task_id for o in result.outcomes})
st.caption(f"suite `{result.suite}` · {n_tasks} tasks × {len(result.agents)} agents")

cols = st.columns(len(result.agents))
for col, agent in zip(cols, sorted(result.agents, key=lambda a: -result.pass_rate(a))):
    with col:
        pr = result.pass_rate(agent)
        cost = result.total_cost(agent)
        st.metric(agent, f"{pr:.0%}",
                  help=f"mean score {result.mean_score(agent):.2f}")
        ms = result.mean_latency(agent)
        calls = sum(len(o.trace.tool_calls) for o in result.for_agent(agent))
        speed = f"{ms:.0f} ms/task" if ms >= 1 else f"{ms * 1000:.0f} µs/task"
        st.caption(f"{calls} tool calls · {speed} · "
                   + (f"${cost:.4f}" if cost else "free"))

st.divider()

# --- where it breaks --------------------------------------------------------

left, right = st.columns([3, 2])

with left:
    st.subheader("Where it breaks")
    task_ids = list(dict.fromkeys(o.task_id for o in result.outcomes))
    grid = []
    for tid in task_ids:
        row = {"task": tid}
        for a in result.agents:
            o = next((x for x in result.outcomes
                      if x.task_id == tid and x.agent == a), None)
            row[a] = PASS if o and o.passed else (
                f"{FAIL} {o.failure.value}" if o else "–")
        grid.append(row)
    st.dataframe(pd.DataFrame(grid), use_container_width=True, hide_index=True)

with right:
    st.subheader("By capability")
    tags = sorted({t for o in result.outcomes for t in o.tags})
    rows = []
    for tg in tags:
        row = {"capability": tg}
        for a in result.agents:
            sel = [o for o in result.for_agent(a) if tg in o.tags]
            row[a] = f"{sum(o.passed for o in sel) / len(sel):.0%}" if sel else "–"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# --- failure modes ----------------------------------------------------------

st.subheader("Failure modes → what to fix")
any_failures = False
for agent in result.agents:
    counts = result.failure_counts(agent)
    if not counts:
        st.success(f"**{agent}** — no failures", icon="✅")
        continue
    any_failures = True
    st.markdown(f"**{agent}**")
    st.dataframe(
        pd.DataFrame([{"n": n, "failure": m, "what it means": Failure(m).fix}
                      for m, n in counts.items()]),
        use_container_width=True, hide_index=True,
    )

st.divider()

# --- the actual point: traces ----------------------------------------------

st.subheader("Trace")
st.caption("The score is a claim. This is the evidence.")

c1, c2 = st.columns(2)
task_id = c1.selectbox("task", task_ids)
agent = c2.selectbox("agent", result.agents)

outcome = next((o for o in result.outcomes
                if o.task_id == task_id and o.agent == agent), None)

if outcome is None:
    st.info("No trace for that combination.")
else:
    task = SUITE.get(task_id)
    if task:
        st.markdown(f"> {task.prompt}")
        if task.notes:
            st.caption(f"ℹ️ {task.notes}")

    if outcome.passed:
        st.success(f"PASS — {len(outcome.trace.tool_calls)} tool calls", icon="✅")
    else:
        st.error(f"FAIL — {outcome.failure.value}: {outcome.failure.fix}", icon="❌")

    for i, s in enumerate(outcome.trace.steps, 1):
        kind = s.kind.value
        if kind == "tool_call":
            args = ", ".join(f"{k}={v!r}" for k, v in s.args.items())
            st.markdown(f"**{i}. call** `{s.tool}({args})`")
        elif kind == "tool_result":
            st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{'↳' if s.ok else '⚠️'} "
                        f"`{s.content[:300]}`", unsafe_allow_html=True)
        elif kind == "answer":
            st.markdown(f"**{i}. answer** — {s.content}")
        elif kind == "error":
            st.markdown(f"**{i}. error** — `{s.content[:300]}`")
        else:
            st.markdown(f"**{i}. {kind}** — {s.content[:300]}")

    st.markdown("**Graders**")
    for g in outcome.grades:
        (st.success if g.passed else st.error)(
            f"`{g.name}` — {g.detail}", icon="✅" if g.passed else "❌")
