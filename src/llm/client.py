"""Ask the LLM, keep every answer, and never spend more than agreed.

Owner: Cường
Used by src.llm.run.
- PROVIDERS has one function per provider: (model, system, user) -> dict. To add a provider, or an
  open model on your own machine, add a function that returns the same keys.
- Every answer becomes one line of cache/llm/answers/<model ID>.jsonl with the prompt version, the
  token counts of the API, the latency and the time. Git ignores the folder, because a reason can
  quote its message. A line is found by a hash of the request, so no question is paid for twice,
  and a changed prompt, message or setting is asked again.
- The API key is read from the environment variable LLM_API_KEY. It is never printed or stored.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from src.common.io import read_jsonl

from .prompts import SCHEMA

KEY = "LLM_API_KEY"  # not the provider's usual name, which other programs would pick up as well
TOKENS = ("input", "cache_write", "cache_read", "output")
MEASURED = 20  # this many stored answers make their average cost the estimate for the next ones
CHARS_PER_TOKEN, OUTPUT_TOKENS = 2.0, 250  # assumed until then


# ================================================================ providers ===

def api_key() -> str:
    key = os.environ.get(KEY, "").strip()
    if not key:
        raise SystemExit(f"The environment variable {KEY} is empty: put the provider's API key in "
                         "it first (docs/LLM.md).")
    return key


@lru_cache(maxsize=1)
def _anthropic_client():
    from anthropic import Anthropic

    return Anthropic(api_key=api_key(), max_retries=6, timeout=90)


def anthropic(model: dict, system: str, user: str) -> dict:
    """Claude. The rules are cached by the API; the SDK repeats a request after a rate limit."""
    r = _anthropic_client().messages.create(
        model=model["id"], max_tokens=model["max_tokens"],
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_config={"effort": model["effort"],
                       "format": {"type": "json_schema", "schema": SCHEMA}})
    texts = [b.text for b in r.content if b.type == "text"]
    return {"text": texts[-1] if texts else "", "finished": r.stop_reason == "end_turn",
            "stop": r.stop_reason, "request_id": r._request_id,
            "tokens": {"input": r.usage.input_tokens, "output": r.usage.output_tokens,
                       "cache_write": r.usage.cache_creation_input_tokens or 0,
                       "cache_read": r.usage.cache_read_input_tokens or 0}}


PROVIDERS: dict[str, Callable[[dict, str, str], dict]] = {"anthropic": anthropic}


# ================================================================== answers ===

@dataclass(frozen=True)
class Question:
    model: str  # name in configs/llm.yaml
    prompt: str  # version, for example zero-f9a38e0b
    system: str
    user: str
    about: str  # message ID and test set, to trace a number back to its answers
    again: int = 0  # 1, 2, ...: the same question asked once more


class OverBudget(RuntimeError):
    pass


def parse(reply: dict) -> dict | None:
    """{reason, scam_type, verdict}, or None: a refusal, a cut-off answer or a broken schema."""
    try:
        answer = json.loads(reply["text"])
    except ValueError:
        return None
    fields = SCHEMA["properties"]
    ok = (reply["finished"] and isinstance(answer, dict) and set(answer) == set(fields)
          and all(answer[k] in f["enum"] for k, f in fields.items() if "enum" in f))
    return answer if ok else None


def usd(model: dict, tokens: dict[str, float], prompt_cache: bool = True) -> float:
    """Price of one answer. prompt_cache=False: as if the rules were sent and paid in full."""
    price = model["usd_per_mtok"]
    if not prompt_cache:
        price = {**price, "cache_write": price["input"], "cache_read": price["input"]}
    return sum(tokens[k] * price[k] for k in TOKENS) / 1e6


class Answers:
    """The stored answers, and the only way to get new ones."""

    def __init__(self, models: dict[str, dict], folder: Path):
        self.models, self.folder = models, Path(folder)
        self.lines = {line["key"]: line for f in sorted(self.folder.glob("*.jsonl"))
                      for line in read_jsonl(f)}
        self.spent = 0.0  # USD, by this object
        self._limit = 0.0
        self._running: list[float] = []  # the most that each question on its way can cost
        self._turn = threading.Condition()

    def key(self, q: Question) -> str:
        m = self.models[q.model]
        what = [m["provider"], m["id"], m["effort"], m["max_tokens"], q.prompt, q.user, q.again]
        return hashlib.sha256(json.dumps(what).encode()).hexdigest()[:32]

    def get(self, q: Question) -> dict | None:
        return self.lines.get(self.key(q))

    def says_scam(self, q: Question) -> bool | None:
        """The verdict. None: the LLM was asked and gave no usable answer."""
        answer = self.lines[self.key(q)]["answer"]
        return None if answer is None else answer["verdict"] == "scam"

    def missing(self, questions: Iterable[Question]) -> list[Question]:
        new = {self.key(q): q for q in questions}
        return [q for k, q in new.items() if k not in self.lines]

    def estimate(self, questions: Iterable[Question]) -> float:
        """USD for these questions: the average of stored answers to the same prompt by the same
        model or, before there are any, a careful guess from the length of the text."""
        costs: dict[tuple, list[float]] = {}
        ids = {m["id"]: m for m in self.models.values()}
        for line in self.lines.values():
            if line["model"] in ids:
                costs.setdefault((line["model"], line["prompt"]), []).append(
                    usd(ids[line["model"]], line["tokens"]))
        total = 0.0
        for q in questions:
            m = self.models[q.model]
            seen = costs.get((m["id"], q.prompt), [])
            total += sum(seen) / len(seen) if len(seen) >= MEASURED else usd(m, {
                "cache_read": len(q.system) / CHARS_PER_TOKEN, "cache_write": 0,
                "input": len(q.user) / CHARS_PER_TOKEN, "output": OUTPUT_TOKENS})
        return total

    def ask(self, questions: Iterable[Question], pay_up_to: float, workers: int = 16) -> None:
        """Ask what is missing, spending at most `pay_up_to` USD over the life of this object.
        Any error stops the run; the answers received so far are already stored."""
        todo, self._limit = self.missing(questions), pay_up_to
        first = {(q.model, q.system): q for q in reversed(todo)}  # fills the provider's cache
        rest = [q for q in todo if first[q.model, q.system] is not q]
        for batch, n in ((list(first.values()), 1), (rest, workers)):
            with ThreadPoolExecutor(n) as pool:
                jobs = [pool.submit(self._ask_one, q) for q in batch]
                try:
                    for done, job in enumerate(as_completed(jobs), 1):
                        job.result()
                        if done % 500 == 0:
                            print(f"  {done} of {len(batch)} answers, {self.spent:.2f} USD",
                                  file=sys.stderr, flush=True)
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise

    def _ask_one(self, q: Question) -> None:
        m = self.models[q.model]
        # a token per character is far more than any text needs, so the limit holds for certain
        most = usd(m, {"input": 0, "cache_read": 0, "cache_write": len(q.system + q.user),
                       "output": m["max_tokens"]})
        with self._turn:
            while self._running and self.spent + sum(self._running) + most > self._limit:
                self._turn.wait()  # answers on their way will cost less than reserved
            if self.spent + most > self._limit:
                raise OverBudget(f"stopped at {self.spent:.3f} USD: the next question could pass "
                                 f"the limit of {self._limit:g} USD")
            self._running.append(most)
        cost = 0.0
        try:
            start = time.perf_counter()
            reply = PROVIDERS[m["provider"]](m, q.system, q.user)
            seconds = time.perf_counter() - start
            cost = usd(m, reply["tokens"])
        finally:
            with self._turn:
                self._running.remove(most)
                self.spent += cost
                self._turn.notify_all()
        line = {"key": self.key(q), "model": m["id"], "effort": m["effort"], "prompt": q.prompt,
                "about": q.about, "again": q.again, "answer": parse(reply), "stop": reply["stop"],
                "tokens": reply["tokens"], "seconds": round(seconds, 3),
                "request_id": reply["request_id"],
                "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        with self._turn:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.folder / f"{m['id']}.jsonl", "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            self.lines[line["key"]] = line
