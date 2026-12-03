"""`python -m kasauti` — run a suite and print the scorecard.

    python -m kasauti run
    python -m kasauti run --tag safety
    python -m kasauti run --agents naive,rule-based
    python -m kasauti trace price_12g_22k --agent naive
"""
from __future__ import annotations

import argparse
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from kasauti.agent import LLMAgent, NaiveAgent, ToolAgent
from kasauti.report import render, trace_view
from kasauti.runner import run


def load_suite(name: str):
    mod = importlib.import_module(f"suites.{name}")
    return mod.SUITE


def build_agents(requested: str | None) -> list:
    pool = {"naive": NaiveAgent(), "rule-based": ToolAgent()}
    if LLMAgent.available():
        for model in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
            pool[model] = LLMAgent(model=model)
    if requested:
        names = [n.strip() for n in requested.split(",") if n.strip()]
        missing = [n for n in names if n not in pool]
        if missing:
            raise SystemExit(f"unknown agent(s) {missing}; available: {sorted(pool)}")
        return [pool[n] for n in names]
    return list(pool.values())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kasauti")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a suite and print the scorecard")
    r.add_argument("--suite", default="jewellery")
    r.add_argument("--tag", default=None, help="only tasks carrying this tag")
    r.add_argument("--agents", default=None, help="comma-separated agent names")
    r.add_argument("--save", action="store_true", help="write the run to runs/")

    t = sub.add_parser("trace", help="show one attempt step by step")
    t.add_argument("task_id")
    t.add_argument("--agent", default="rule-based")
    t.add_argument("--suite", default="jewellery")

    args = ap.parse_args(argv)
    suite = load_suite(args.suite)

    if args.cmd == "run":
        if args.tag:
            suite = suite.by_tag(args.tag)
            if not len(suite):
                raise SystemExit(f"no tasks tagged {args.tag!r}")
        agents = build_agents(args.agents)
        if not LLMAgent.available():
            print("note: GROQ_API_KEY not set — running the offline agents only.\n"
                  "      set it to add live models to the leaderboard.")
        result = run(suite, agents)
        print(render(result))
        if args.save:
            print(f"saved → {result.save()}")
        return 0

    if args.cmd == "trace":
        agents = build_agents(args.agent)
        result = run(suite, agents)
        print(trace_view(result, args.task_id, args.agent))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
