"""Ask the LLM, keep every answer, and stay within the limits of its host.

Owner: Cường
Used by src.llm.run.
- `chat` asks one question in the OpenAI format. Servers for your own computer understand it
  (llama.cpp, Ollama, vLLM), and so do most hosts of open models (Google AI Studio, Groq,
  OpenRouter), so another host is only another `url` in configs/llm.yaml.
- Every answer becomes one line of cache/llm/answers/<model ID>.jsonl with the prompt version, the
  token counts of the host, the latency and the time. Git ignores the folder, because a reason can
  quote its message. A line is found by a hash of the request, so no question is asked twice, and
  a changed prompt, message or setting is asked again.
- The API key is read from the environment variable LLM_API_KEY. It is never printed or stored. A
  server on this computer needs none.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import requests

from src.common.io import read_jsonl

from .prompts import SCHEMA

KEY = "LLM_API_KEY"  # not the provider's usual name, which other programs would pick up as well
TIMEOUT = 300  # seconds for one answer: a free API can let it wait in a queue
PAUSE = 10  # seconds before a question is asked again when the host was busy
PATIENCE = 3600  # seconds without any answer from a model, after which the run stops
TOKENS = ("input", "output")
GENUINE_LABELS = ("promo", "legitimate")  # the prompt says that they mean not_scam
CHARS_PER_TOKEN, OUTPUT_TOKENS = 3.5, 300  # to plan with; reported numbers use the host's counts


# =============================================================== one question ===

class Busy(RuntimeError):
    """Too many questions, or trouble on the side of the host: the same question can work later."""


class UsedUp(RuntimeError):
    """The questions that are free per day are used up."""


def chat(model: dict, system: str, user: str) -> dict:
    """{text, stop, tokens, request_id}. `model` is an entry of `models` in configs/llm.yaml: its
    `request` is sent as it is (null leaves a field out), its `system_start` begins the prompt."""
    local = urlsplit(model["url"]).hostname in ("127.0.0.1", "localhost")
    key = "" if local else os.environ.get(KEY, "").strip()
    if not (key or local):
        raise SystemExit(f"The environment variable {KEY} is empty: put the API key in it first "
                         "(docs/LLM.md).")
    system = model.get("system_start", "") + system
    body = {"model": model["id"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": SCHEMA}}} | model["request"]
    try:
        r = requests.post(model["url"], json={k: v for k, v in body.items() if v is not None},
                          headers={"Authorization": f"Bearer {key}"} if key else {},
                          timeout=TIMEOUT)
        data = r.json() if r.status_code == 200 else {}
    except requests.RequestException as e:  # no connection, no answer in time, a broken answer
        raise Busy(f"{model['id']}: {type(e).__name__}") from None
    if r.status_code != 200:
        if "does not match the expected" in r.text:  # llama.cpp could not read what the LLM wrote,
            return {"text": r.text[:600], "stop": "format", "request_id": None,  # and would not
                    "tokens": dict.fromkeys(TOKENS, 0)}  # be able to next time
        error = f"{model['id']}: HTTP {r.status_code}: {r.text[:600]}"
        if key:
            error = error.replace(key, "***")
        if r.status_code == 429 and re.search(r"per.?day|quota_exceeded", r.text, re.IGNORECASE):
            raise UsedUp(error)
        raise (Busy if r.status_code == 429 or r.status_code >= 500 else SystemExit)(error)
    choice = (data.get("choices") or [{}])[0]
    used = data.get("usage") or {}
    asked = used.get("prompt_tokens") or 0
    return {"text": (choice.get("message") or {}).get("content") or "",
            "stop": choice.get("finish_reason") or "blocked", "request_id": data.get("id"),
            # the total holds the thinking, which some hosts leave out of completion_tokens
            "tokens": {"input": asked, "output": (used.get("total_tokens") or asked) - asked}}


def parse(reply: dict) -> dict | None:
    """{reason, scam_type, verdict}, or None: a refusal, a cut-off answer or a broken format. Not
    every host enforces the schema: some models think aloud first, put ```json around it or give the
    label of the rules as verdict."""
    text = re.sub(r"<(think|thought)>.*?</\1>", "", reply["text"], flags=re.DOTALL)
    try:
        answer = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if isinstance(answer, dict) and answer.get("verdict") in GENUINE_LABELS:
        answer["verdict"] = "not_scam"
    fields = SCHEMA["properties"]
    ok = (reply["stop"] == "stop" and isinstance(answer, dict) and set(answer) == set(fields)
          and all(answer[k] in f["enum"] for k, f in fields.items() if "enum" in f))
    return answer if ok else None


def usd(model: dict, tokens: dict[str, float]) -> float:
    """What a paid host charges for these tokens."""
    return sum(tokens[k] * model["usd_per_mtok"][k] for k in TOKENS) / 1e6


# =================================================================== answers ===

@dataclass(frozen=True)
class Question:
    model: str  # name in configs/llm.yaml
    prompt: str  # version, for example zero-f9a38e0b
    system: str
    user: str
    about: str  # message ID and test set, to trace a number back to its answers
    again: int = 0  # 1, 2, ...: the same question asked once more

    @property
    def tokens(self) -> dict[str, float]:
        """About how many it takes."""
        return {"input": len(self.system + self.user) / CHARS_PER_TOKEN, "output": OUTPUT_TOKENS}


class Pace:
    """Lets a question go while the last 60 seconds are below the limits of its model. Refused
    questions count too, so there is no point in asking faster when the host is busy."""

    def __init__(self, requests: float = math.inf, input_tokens: float = math.inf):
        self.requests, self.input_tokens = requests, input_tokens
        self._sent: deque[tuple[float, float]] = deque()  # (time, tokens) of the last 60 seconds
        self._lock = threading.Lock()

    def wait(self, tokens: float, stop: threading.Event) -> None:
        with self._lock:
            while not stop.is_set():
                now = time.monotonic()
                while self._sent and self._sent[0][0] <= now - 60:
                    self._sent.popleft()
                if (len(self._sent) < self.requests
                        and sum(n for _, n in self._sent) < self.input_tokens):
                    self._sent.append((now, tokens))
                    return
                stop.wait(self._sent[0][0] + 60 - now)


class Answers:
    """The stored answers, and the only way to get new ones."""

    def __init__(self, models: dict[str, dict], folder: Path):
        self.models, self.folder = models, Path(folder)
        self.lines = {line["key"]: line for f in sorted(self.folder.glob("*.jsonl"))
                      for line in read_jsonl(f)}
        # entries that ask the same model on the same host, in two modes, share its limits
        self._host = {name: (m["url"], m["id"]) for name, m in models.items()}
        self._pace = {self._host[name]: Pace(**m.get("per_minute", {}))
                      for name, m in models.items()}
        self._answered: dict[tuple, float] = {}  # host -> time of its last answer
        self._write = threading.Lock()

    def key(self, q: Question) -> str:
        m = self.models[q.model]
        what = [m["url"], m["id"], m["request"], m.get("system_start"), q.prompt, q.user, q.again]
        return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:32]

    def get(self, q: Question) -> dict | None:
        return self.lines.get(self.key(q))

    def says_scam(self, q: Question) -> bool | None:
        """The verdict. None: the LLM was asked and gave no usable answer."""
        answer = self.lines[self.key(q)]["answer"]
        return None if answer is None else answer["verdict"] == "scam"

    def missing(self, questions: Iterable[Question]) -> list[Question]:
        new = {self.key(q): q for q in questions}
        return [q for k, q in new.items() if k not in self.lines]

    def estimate(self, questions: Iterable[Question]) -> tuple[float, float]:
        """Hours at the limits of the hosts, which work side by side, and USD at a paid host.
        0 hours: there are no limits, so it depends on the computer."""
        minutes, cost = Counter(), 0.0
        for q in questions:
            m, tokens = self.models[q.model], q.tokens
            limits = m.get("per_minute", {})
            minutes[self._host[q.model]] += max(
                1 / limits.get("requests", math.inf),
                tokens["input"] / limits.get("input_tokens", math.inf))
            cost += usd(m, tokens)
        return max(minutes.values(), default=0) / 60, cost

    def ask(self, questions: Iterable[Question], workers: int = 1,
            spare: Iterable[Question] = ()) -> None:
        """Ask what is missing, `workers` questions at a time for each host, in the given order.
        A host that is done goes on with its `spare` questions until the others are done too. An
        error stops all of them; the answers received so far are already stored."""
        todo, stop = self.missing(questions), threading.Event()
        if not todo:
            return
        pools = {host: ThreadPoolExecutor(workers) for host in self._host.values()}
        start = time.monotonic()
        self._answered = dict.fromkeys(pools, start)
        # each question once: `missing` keeps the first place of one that is in both lists
        jobs = [pools[self._host[q.model]].submit(self._ask_one, q, stop)
                for q in self.missing([*todo, *spare])][:len(todo)]
        try:
            for done, job in enumerate(as_completed(jobs), 1):
                job.result()
                if done % 100 == 0:
                    hours = (time.monotonic() - start) / done * (len(jobs) - done) / 3600
                    print(f"  {dt.datetime.now():%H:%M} {done:,} of {len(jobs):,} answers, about "
                          f"{hours:.1f} hours left for this step", file=sys.stderr, flush=True)
        finally:
            stop.set()
            for pool in pools.values():
                pool.shutdown(cancel_futures=True)

    def _ask_one(self, q: Question, stop: threading.Event) -> None:
        m, host, reply, tries = self.models[q.model], self._host[q.model], None, 0
        while reply is None:
            self._pace[host].wait(q.tokens["input"], stop)
            if stop.is_set():
                return
            start, tries = time.perf_counter(), tries + 1
            try:
                reply = chat(m, q.system, q.user)
            except Busy:
                if time.monotonic() - self._answered[host] > PATIENCE:
                    raise
                stop.wait(PAUSE)
        seconds, answer = time.perf_counter() - start, parse(reply)
        self._answered[host] = time.monotonic()
        line = {"key": self.key(q), "model": m["id"], "request": m["request"], "prompt": q.prompt,
                "about": q.about, "again": q.again, "answer": answer, "stop": reply["stop"],
                "tokens": reply["tokens"], "seconds": round(seconds, 3), "tries": tries,
                "request_id": reply["request_id"],
                "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
        if answer is None:
            line["text"] = reply["text"]  # to see what went wrong
        with self._write:
            self.folder.mkdir(parents=True, exist_ok=True)
            with open(self.folder / f"{m['id']}.jsonl", "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
            self.lines[line["key"]] = line
