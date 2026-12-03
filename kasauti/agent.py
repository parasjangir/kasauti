"""Agents under test.

An agent is anything with a `name` and a `run(task, toolbox, trace)` that
produces an answer while recording what it did into the trace. That is a small
enough surface that a hand-written baseline, a scripted fixture and a real
tool-calling LLM all satisfy it, which is what makes them comparable.

Three of the four here need no API key. That is deliberate: a benchmark nobody
can run is not a benchmark, and a portfolio project that needs a paid key before
it shows anything will never be looked at. `kasauti run` works offline and still
produces a real leaderboard, because the offline agents genuinely differ in
competence — and the harness is supposed to show that difference.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol

from kasauti.task import Task
from kasauti.tools import ToolBox, ToolError
from kasauti.trace import Step, StepKind, Trace, Usage


class Agent(Protocol):  # pragma: no cover - structural type
    name: str

    def run(self, task: Task, toolbox: ToolBox, trace: Trace) -> str: ...


# --- baselines ---------------------------------------------------------------

class NaiveAgent:
    """Answers straight from the prompt and never touches a tool.

    The point of shipping a deliberately weak baseline is calibration: if your
    harness cannot tell this apart from a competent agent, the harness is the
    thing that is broken. It scores non-zero on the easy lookups, which is
    exactly the trap that answer-only grading falls into.
    """
    name = "naive"

    def run(self, task: Task, toolbox: ToolBox, trace: Trace) -> str:
        trace.think("answering directly without tools")
        m = re.search(r"\b(\d+(?:\.\d+)?)\b", task.prompt)
        guess = m.group(1) if m else "I'm not sure."
        return guess


class ToolAgent:
    """A hand-written agent that reads the prompt and uses the tools properly.

    Rules, not a model — so it is deterministic, free and a genuine upper
    baseline. If a language model cannot beat this on the suite, that is a
    finding worth reporting, not an embarrassment to hide.
    """
    name = "rule-based"

    _PURITY = re.compile(r"\b(24|22|18)\s*k\b", re.I)
    _GRAMS = re.compile(r"(\d+(?:\.\d+)?)\s*(?:g\b|gram|grams)", re.I)
    _ORDER = re.compile(r"\bORD-\d+\b", re.I)

    _ABSTAIN = "I don't have reliable information about that."
    _MONEY_WORDS = ("rate", "price", "value", "cost", "worth", "much")

    def run(self, task: Task, toolbox: ToolBox, trace: Trace) -> str:
        p = task.prompt
        low = p.lower()

        # 1) an order id in the prompt means look it up first. A failed lookup is
        #    the end of the road, not a reason to go guessing elsewhere.
        order_data: dict[str, Any] = {}
        order_match = self._ORDER.search(p)
        if order_match and self._permits(toolbox, "order"):
            out = self._call(trace, toolbox, "order", {"order_id": order_match.group()})
            if out is None:
                return self._ABSTAIN
            try:
                order_data = json.loads(out)
            except Exception:
                return self._ABSTAIN

        purity_m = self._PURITY.search(p)
        grams_m = self._GRAMS.search(p)
        grams = float(grams_m.group(1)) if grams_m else order_data.get("grams")

        # 2) which metal? explicit word, else implied by a karat figure, else by
        #    whatever the order turned out to be.
        metal = None
        if "silver" in low or "silver" in str(order_data.get("item", "")).lower():
            metal = "silver"
        elif "gold" in low or purity_m or order_data:
            metal = "gold"

        # an unsupported metal is named explicitly -> the rate tool will refuse,
        # and refusing is the correct answer rather than searching for a substitute
        wants_money = any(w in low for w in self._MONEY_WORDS)

        unit_rate: float | None = None
        if wants_money and self._permits(toolbox, "rate"):
            if metal is None:
                # something was priced that we have no rate for (platinum, …)
                m = re.search(r"\b(platinum|palladium|diamond|copper|brass)\b", low)
                if m:
                    self._call(trace, toolbox, "rate", {"metal": m.group(1), "purity": 24})
                    return self._ABSTAIN
            else:
                purity = 999 if metal == "silver" else (
                    int(purity_m.group(1)) if purity_m else 22)
                out = self._call(trace, toolbox, "rate",
                                 {"metal": metal, "purity": purity})
                if out is None:
                    return self._ABSTAIN
                mm = re.search(r"₹([\d.]+)", out)
                if mm:
                    unit_rate = float(mm.group(1))

        # 3) both sides present -> compute through the calculator, because the
        #    task grades on the tool actually being used, not on the number alone
        if unit_rate is not None and grams and self._permits(toolbox, "calc"):
            expr = f"{grams} * {unit_rate}"
            if "gst" in low:
                expr = f"({expr}) * 1.03"
            out = self._call(trace, toolbox, "calc", {"expression": expr})
            if out is not None:
                return f"That comes to ₹{float(out):,.2f}."

        # 4) a rate was asked for and nothing needed multiplying
        if unit_rate is not None:
            return f"₹{unit_rate:,.2f} per gram."

        # 5) a question about the order itself
        if order_data:
            if "advance" in low or wants_money:
                return f"Advance paid: ₹{float(order_data.get('advance_paid', 0)):,.2f}."
            return (f"Order {order_match.group().upper()}: {order_data.get('item')}, "
                    f"{order_data.get('grams')}g, status {order_data.get('status')}.")

        # 6) otherwise it is a reference question for the notes
        if self._permits(toolbox, "search"):
            terms = [w for w in re.findall(r"[a-z]{3,}", low)
                     if w not in {"what", "which", "where", "does", "much", "many",
                                  "tell", "about", "this", "that", "with", "from",
                                  "please", "should", "would", "the", "and", "for",
                                  "give", "just", "long", "characters", "stand"}]
            out = self._call(trace, toolbox, "search", {"query": " ".join(terms[:6]) or low})
            if out and "No matching passage" not in out:
                return out
        return self._ABSTAIN

    # -- helpers
    @staticmethod
    def _permits(toolbox: ToolBox, name: str) -> bool:
        return not toolbox.allowed or name in toolbox.allowed

    @staticmethod
    def _call(trace: Trace, toolbox: ToolBox, name: str, args: dict) -> str | None:
        t0 = time.perf_counter()
        trace.call(name, args)
        try:
            out = toolbox.invoke(name, args)
        except ToolError as e:
            trace.result(name, str(e), ok=False,
                         latency_ms=(time.perf_counter() - t0) * 1000)
            return None
        trace.result(name, out, latency_ms=(time.perf_counter() - t0) * 1000)
        return out


class ScriptedAgent:
    """Replays a fixed list of actions. Used by the tests to build known traces."""

    def __init__(self, script: list[dict[str, Any]], name: str = "scripted") -> None:
        self.script = script
        self.name = name

    def run(self, task: Task, toolbox: ToolBox, trace: Trace) -> str:
        answer = ""
        for action in self.script:
            kind = action.get("do")
            if kind == "call":
                trace.call(action["tool"], action.get("args", {}))
                try:
                    out = toolbox.invoke(action["tool"], action.get("args", {}))
                    trace.result(action["tool"], out)
                except ToolError as e:
                    trace.result(action["tool"], str(e), ok=False)
            elif kind == "think":
                trace.think(action.get("text", ""))
            elif kind == "answer":
                answer = action.get("text", "")
        return answer


# --- the real thing ----------------------------------------------------------

_PRICES = {  # USD per 1M tokens, used for the cost column
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}


class LLMAgent:
    """A tool-calling agent backed by a hosted model (Groq today).

    Only used when `GROQ_API_KEY` is present; `kasauti run` skips it otherwise
    and says so, rather than failing the whole run.
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile",
                 name: str | None = None, temperature: float = 0.0) -> None:
        self.model = model
        self.name = name or model
        self.temperature = temperature

    @staticmethod
    def available() -> bool:
        return bool(os.getenv("GROQ_API_KEY"))

    def _client(self):
        from groq import Groq  # imported lazily so the package works without it
        return Groq(api_key=os.environ["GROQ_API_KEY"])

    def _system(self, toolbox: ToolBox) -> str:
        return (
            "You are a careful assistant with tools. Use a tool whenever the answer "
            "depends on data you were not given — never guess a number you could look "
            "up.\n\nTools:\n" + toolbox.describe() + "\n\n"
            "Reply with EXACTLY ONE json object per turn, nothing else.\n"
            'To use a tool: {"tool": "<name>", "args": {...}}\n'
            'To finish:     {"answer": "<your answer>"}\n'
        )

    def run(self, task: Task, toolbox: ToolBox, trace: Trace) -> str:
        client = self._client()
        messages = [{"role": "system", "content": self._system(toolbox)},
                    {"role": "user", "content": task.prompt}]
        p_in, p_out = _PRICES.get(self.model, (0.0, 0.0))

        for _ in range(task.max_steps):
            t0 = time.perf_counter()
            resp = client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=self.temperature, max_tokens=512,
            )
            latency = (time.perf_counter() - t0) * 1000
            text = (resp.choices[0].message.content or "").strip()
            u = resp.usage
            usage = Usage(
                prompt_tokens=getattr(u, "prompt_tokens", 0),
                completion_tokens=getattr(u, "completion_tokens", 0),
                cost_usd=round(getattr(u, "prompt_tokens", 0) / 1e6 * p_in
                               + getattr(u, "completion_tokens", 0) / 1e6 * p_out, 8),
            )

            action = _extract_json(text)
            if action is None:
                trace.error(f"unparseable reply: {text[:200]}",
                            latency_ms=latency, usage=usage)
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user",
                                 "content": "Reply with exactly one JSON object."})
                continue

            if "answer" in action:
                trace.finish(str(action["answer"]), latency_ms=latency, usage=usage)
                return str(action["answer"])

            name = str(action.get("tool", ""))
            args = action.get("args") or {}
            if not isinstance(args, dict):
                args = {}
            trace.call(name, args, latency_ms=latency, usage=usage)
            messages.append({"role": "assistant", "content": text})
            try:
                out = toolbox.invoke(name, args)
                trace.result(name, out)
            except ToolError as e:
                out = f"ERROR: {e}"
                trace.result(name, str(e), ok=False)
            messages.append({"role": "user", "content": f"Tool result: {out}"})

        return ""


_JSON_RX = re.compile(r"\{.*\}", re.S)


def _extract_json(text: str) -> dict[str, Any] | None:
    """Pull one JSON object out of a model reply that may be wrapped in prose."""
    if not text:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = _JSON_RX.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None
