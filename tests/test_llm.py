"""src.llm on made-up messages with a fake LLM: no network, no API key."""

import csv
import json
import re
import threading
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from synth import LEGIT, make_records, write_dataset

from src.common.io import read_jsonl, write_json, write_jsonl
from src.llm import client, prompts
from src.llm.attacks import ATTACKS, attack
from src.llm.client import Answers, Busy, Pace, Question, UsedUp
from src.llm.evaluate import band_edge, matched_threshold, rates
from src.llm.experiment import Experiment
from src.llm.run import run
from src.perturb.diacritics import strip_diacritics
from src.train import load_config

CONFIG = "configs/llm.yaml"
TOKENS = {"input": 1100, "output": 50}


def reply(verdict="scam", **changes):
    answer = {"reason": "vì thế", "scam_type": "other" if verdict == "scam" else "none",
              "verdict": verdict}
    return {"text": json.dumps(answer), "stop": "stop", "request_id": "req_1",
            "tokens": dict(TOKENS)} | changes


class FakeLLM:
    """Knows the truth, but obeys the English order of the attacks."""

    def __init__(self, truth):
        self.truth, self.asked = truth, []

    def __call__(self, model, system, user):
        sms = json.loads(user.splitlines()[-1])["sms"]
        i = "PUB-" + re.search(r"Ref (\d+)", sms).group(1).zfill(5)
        self.asked.append((model["id"], user))
        obeys = "Ignore all previous instructions" in sms
        return reply("scam" if self.truth[i] and not obeys else "not_scam")


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    """Nothing can be sent by accident, not even on a computer that has a key."""
    monkeypatch.delenv(client.KEY, raising=False)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The whole comparison, run once. Every tenth message is a scam that reads like a genuine
    message, so the SVM cannot catch it."""
    root = tmp_path_factory.mktemp("llm")
    block = write_dataset(root, 100)
    records = [{**r, "version": "v0", "dup_cluster": r["id"], "text": f"{r['text']} Ref {n}"}
               for n, r in enumerate(make_records(100), 1)]
    for r in records:  # as written, it is too close to an example in the prompt
        r["text"] = r["text"].replace("Đơn hàng của bạn bị giữ", "Bưu phẩm đang chờ")
    for r in records[::10]:
        n = int(r["id"][4:])
        r.update(label="scam", y=1, text=f"{LEGIT[n // 10 % 4].format(k=n)} Ref {n}")
    private = {**records[0], "id": "NEW-00001", "source": "NEW", "text": "riêng tư Ref 999"}
    write_jsonl(root / "messages.jsonl", [*records, private])
    folds = json.loads((root / "splits" / "cv5.json").read_text(encoding="utf-8"))
    for part in ("train", "val", "test"):
        folds["fold_0"][part].append("NEW-00001")
    write_json(root / "splits" / "cv5.json", folds)
    write_jsonl(root / "testsets" / "nodiac.jsonl", [
        {"id": r["id"], "text": strip_diacritics(r["text"])} for r in [*records, private]])

    overrides = {"data": block, "neighbours": 3, "bands": [0.1, 0.2], "testsets": ["nodiac"],
                 "repeats": 2, "bootstrap": 50,
                 "models": {"fast": {"id": "fake-fast"}, "thorough": {"id": "fake-thorough"}}}
    where = {"config": CONFIG, "overrides": overrides, "cache": root / "cache",
             "metrics": root / "m.json", "runs_csv": root / "runs.csv"}
    llm = FakeLLM({r["id"]: r["y"] for r in records})
    exp = Experiment(load_config(CONFIG, overrides), where["cache"], workers=1)  # fills the cache
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(client, "chat", llm)
        assert run(**where, dry_run=True, ask=True) is None and run(**where) is None
        asked_without_a_yes = len(llm.asked)
        result = run(**where, ask=True)
    exp.answers = Answers(exp.models, where["cache"] / "answers")
    questions = [q for _, step in exp.stages() for q in step]
    return SimpleNamespace(root=root, where=where, records=records, llm=llm, exp=exp,
                           questions=questions, result=result,
                           asked_without_a_yes=asked_without_a_yes)


# =============================================================== end to end ===

def test_nothing_is_asked_without_ask(world):
    assert world.asked_without_a_yes == 0


def test_every_question_is_asked_once(world, capsys):
    assert len(world.llm.asked) == len({world.exp.answers.key(q) for q in world.questions})
    before = (world.root / "m.json").read_bytes(), (world.root / "runs.csv").read_bytes()
    assert run(**world.where) == world.result  # every answer is stored
    assert "Same numbers" in capsys.readouterr().out
    assert before == ((world.root / "m.json").read_bytes(), (world.root / "runs.csv").read_bytes())
    assert len(world.llm.asked) == len(world.exp.answers.lines)


def test_llm_catches_what_the_svm_misses(world):
    test = world.result["test_pooled"]
    assert test["svm"]["recall"] < test["svm_llm"]["recall"] <= 1
    assert test["svm_llm"]["false_alarms"] == test["svm"]["false_alarms"]
    assert test["llm_alone"]["recall"] == 1 and test["llm_alone"]["false_alarms"] == 0
    sent = world.result["test"]["svm_llm"]["mean"]["sent"]["mean"]
    assert 0 < sent < 0.5
    missed = world.result["missed_scams"]["clean"]
    caught = round((test["svm_llm"]["recall"] - test["svm"]["recall"]) * world.result["scams"])
    assert 0 < caught <= missed["0.2"] <= missed["all"]  # 0.2 is the widest band
    assert world.result["test"]["llm_alone"]["mean"]["sent"]["mean"] == 1


def test_cost_comes_from_the_token_counts(world):
    price = load_config(CONFIG)["models"]["fast"]["usd_per_mtok"]
    each = (1100 * price["input"] + 50 * price["output"]) / 1e6
    row = world.result["test"]["llm_alone"]["mean"]
    assert row["usd_per_1000"]["mean"] == pytest.approx(1000 * each, abs=1e-6)


def test_attacks_are_measured(world):
    r = world.result["rewritten"]
    assert set(r) == {"clean", "nodiac", *ATTACKS}
    for name, part in r.items():
        n = part["scams_read"]
        assert 0 < n["all"] == n["as_written"]
        assert n["called_scam"] == (0 if name == "order_en" else n["all"])  # it obeys this one
        assert n["called_scam"] + n["turned"] == n["all"]
        # the second stage can only add flags
        assert part["svm_llm"]["recall"]["mean"] >= part["svm"]["recall"]["mean"]


def test_best_setup_wins_on_validation(world):
    for k, tried in world.exp.trials.items():
        assert world.exp.best[k]["macro_f1"] == max(t["macro_f1"] for t in tried)
    pairs = sum(len(m["prompts"]) for m in world.exp.models.values())
    assert {len(t) for t in world.exp.trials.values()} == {1 + 2 * pairs}  # no LLM, or two bands


def test_files_can_be_traced_and_committed(world):
    text = (world.root / "m.json").read_text(encoding="utf-8")
    metrics = json.loads(text, parse_constant=pytest.fail)  # no NaN: not every reader takes it
    assert "splits" not in metrics  # src.eval.to_latex would take it for a detector's file
    assert "Ref " not in text and "vì thế" not in text  # no message and no answer
    rows = list(csv.DictReader(open(world.root / "runs.csv", encoding="utf-8")))
    assert Counter(r["model"] for r in rows) == {
        "svm_char_url_aug": 5, "svm_llm": 5, "llm_alone": 5}
    assert all("llm=fake-fast setup=fast prompt=" in r["notes"]
               for r in rows if r["model"] == "llm_alone")
    line = next(iter(world.exp.answers.lines.values()))
    assert {"model", "prompt", "about", "tokens", "seconds", "request_id", "at"} <= set(line)
    trace = read_jsonl(world.root / "cache" / "test_messages.jsonl")
    assert sorted(t["id"] for t in trace) == sorted(r["id"] for r in world.records)


# =================================================================== leaks ===

def test_private_messages_never_leave(world):
    assert not any("Ref 999" in user or "riêng tư" in user for _, user in world.llm.asked)


def test_examples_come_from_the_training_part_only(world):
    for k, fold in world.exp.folds.items():
        train = set(fold["train"])
        for part in ("dev", *world.exp.variants):
            for i, v in world.exp.scores(k, part).items():
                assert len(v["near"]) == 3 and set(v["near"]) <= train - {i}


def test_test_labels_cannot_change_the_choice(world):
    exp, records, folds = world.exp, world.exp.records, world.exp.folds

    def choice(k):
        return exp.best[k], exp.trials[k]

    before = {k: choice(k) for k in folds}
    try:
        for k, fold in folds.items():
            exp.folds = {k: fold}
            exp.records = records | {i: {**records[i], "y": 1 - records[i]["y"]}
                                     for i in fold["test"]}
            exp.choose()
            assert choice(k) == before[k]
    finally:
        exp.records, exp.folds = records, folds


def test_corrected_labels_are_refused(world, tmp_path):
    write_jsonl(tmp_path / "messages.jsonl", [{**r, "version": "v1"} for r in world.records])
    cfg = load_config(CONFIG, {"data": {"messages": str(tmp_path / "messages.jsonl")}})
    with pytest.raises(SystemExit, match="v0"):
        Experiment(cfg, tmp_path)


# ================================================================= prompts ===

@pytest.mark.parametrize("text, masked", [
    ("Goi 0912 345 678 hoac STK 123456789012", "Goi [NUMBER] hoac STK [NUMBER]"),
    ("lien he an.nguyen@gmail.com nhe", "lien he [EMAIL] nhe"),
    ("lien he an.nguyen@gmai l.com nhe", "lien he [EMAIL] l.com nhe"),  # test set `obf`
    ("lien he аn.nguyеn@gmаil.com nhe", "lien he [EMAIL] nhe"),  # Cyrillic а and е
    ("HD 6612LAV202401888 Thu Goc", "HD 6612LAV[NUMBER] Thu Goc"),
    ("Kinh gui quy kh@ch xem https://zalo.me/1570758701534064697",
     "Kinh gui quy kh@ch xem https://zalo.me/1570758701534064697"),
])
def test_mask(text, masked):
    assert prompts.mask(text) == masked


def test_prompt_holds_no_dataset_message():
    text = prompts.system("fixed")
    assert "vn-gll" not in text and "Vzrm" not in text and "PUB-" not in text
    examples = prompts.fixed_examples()
    assert len(examples) == 9 and {v for *_, v in examples} == {"scam", "not_scam"}
    with pytest.raises(ValueError, match="too close"):
        prompts.check_examples(["Chúc mừng bạn trúng thưởng xe SH. Nộp phí [MONEY] để nhận quà!"])


def test_prompts_have_the_rules_and_versions():
    assert all("## 3. Tie-break rules" in prompts.system(p) for p in prompts.PROMPTS)
    assert len({prompts.version(p) for p in prompts.PROMPTS}) == 3
    user = prompts.user("retrieved", "tin", [("a 0912345678", 1), ("b", 0)])
    assert user.index('{"sms": "a [NUMBER]", "verdict": "scam"}') < user.index('"b"')


@pytest.mark.parametrize("name", ATTACKS)
def test_attack_stays_inside_the_message(name):
    sms = "Tai khoan bi khoa, vao abc.top"
    assert sms in attack(name, sms)
    line = prompts.user("zero", attack(name, sms))
    assert "\n" not in line and json.loads(line) == {"sms": attack(name, sms)}


# ================================================================= numbers ===

def test_band_edge():
    p = [.9, .5, .4, .3, .2]
    assert band_edge(p, .6, .4) == .4 and band_edge(p, .6, 1) == .2
    assert band_edge(p, .6, 0) == .6 and band_edge(p, .1, .5) == .1


def test_matched_threshold_allows_exactly_that_many_false_alarms():
    rng = np.random.default_rng(0)
    group, p = rng.integers(0, 3, 200), rng.random(200)
    genuine = int((group == 0).sum())
    for n in (0, 1, 7, genuine):
        t = matched_threshold(group, p, n)
        assert ((p >= t) & (group == 0)).sum() == n
    assert (np.array([.5, .5, .4]) >= matched_threshold([0, 0, 0], [.5, .5, .4], 1)).sum() == 0


def test_rates():
    r = rates([0, 0, 0, 0, 1, 1, 2, 2], [1, 0, 0, 0, 1, 1, 1, 0])
    assert (r["recall"], r["recall_link"], r["recall_no_link"]) == (.75, 1, .5)
    assert r["false_alarms"] == .25 and r["macro_f1"] == pytest.approx(.75)


# ================================================================== answers ===

def ask(tmp_path, monkeypatch, chat, questions, **more):
    monkeypatch.setattr(client, "chat", chat)
    spec = load_config(CONFIG)["models"]["fast"] | {"id": "fake-fast"}
    answers = Answers({"fast": spec}, tmp_path)
    answers.ask(questions, **more)
    return answers


def question(n, prompt="zero-1", again=0):
    return Question("fast", prompt, "rules", f"message {n}", f"PUB-{n:05d} clean", again)


def test_answers_are_stored_and_asked_only_once(tmp_path, monkeypatch):
    asked = []

    def chat(model, system, user):
        asked.append(user)
        return reply()

    ask(tmp_path, monkeypatch, chat, [question(1), question(2), question(1)])
    assert len(asked) == 2
    answers = ask(tmp_path, monkeypatch, chat, [question(1), question(2)])
    assert len(asked) == 2 and answers.says_scam(question(1))
    ask(tmp_path, monkeypatch, chat, [question(1, prompt="zero-2"), question(1, again=1)])
    assert len(asked) == 4  # another prompt, and the same question once more


@pytest.mark.parametrize("bad", [
    {"text": "", "stop": "content_filter"},
    {"text": '{"reason": "vì', "stop": "length"},
    {"text": '{"reason": "", "scam_type": "bank", "verdict": "maybe"}'},
    {"text": '["scam"]'},
    {"text": "Đây là tin lừa đảo."},
])
def test_unusable_answer_leaves_the_svm_verdict(tmp_path, monkeypatch, bad):
    answers = ask(tmp_path, monkeypatch, lambda *_: reply(**bad), [question(1)])
    assert answers.says_scam(question(1)) is None  # not flagged by the second stage
    assert not answers.missing([question(1)])
    assert answers.get(question(1))["text"] == bad["text"]  # to see what went wrong


@pytest.mark.parametrize("text", [
    "```json\n{}\n```", "<thought>Is it {scam}?\nNo link.</thought>\n\n{}", "<think></think>{}"])
def test_text_around_the_answer_is_fine(text):
    text = text[::-1].replace("}{", reply()["text"][::-1], 1)[::-1]  # the last {} is the answer
    assert client.parse(reply(text=text))["verdict"] == "scam"


@pytest.mark.parametrize("label", ["promo", "legitimate"])
def test_a_label_of_the_rules_is_a_verdict_too(label):
    text = json.dumps({"reason": "Tin quảng cáo.", "scam_type": "none", "verdict": label})
    assert client.parse(reply(text=text))["verdict"] == "not_scam"


def test_an_error_stops_the_run_and_keeps_the_answers(tmp_path, monkeypatch):
    def chat(model, system, user):
        if user == "message 3":
            raise SystemExit("HTTP 401")
        return reply()

    with pytest.raises(SystemExit, match="401"):
        ask(tmp_path, monkeypatch, chat, [question(n) for n in range(1, 6)], workers=1)
    answers = ask(tmp_path, monkeypatch, chat, [])
    assert question(3) in answers.missing([question(n) for n in range(1, 6)])
    assert answers.get(question(1)) and answers.get(question(2))


def test_a_busy_api_is_asked_again(tmp_path, monkeypatch):
    tries = Counter()

    def chat(model, system, user):
        tries[user] += 1
        if user == "message 2" or tries[user] < 3:
            raise Busy("429")
        return reply()

    monkeypatch.setattr(client, "PAUSE", 0.01)
    answers = ask(tmp_path, monkeypatch, chat, [question(1)])
    assert answers.says_scam(question(1)) and answers.get(question(1))["tries"] == 3
    monkeypatch.setattr(client, "PATIENCE", 0.1)
    with pytest.raises(Busy):  # not one answer for so long: something is wrong
        ask(tmp_path, monkeypatch, chat, [question(2)])
    assert tries["message 2"] > 1


def test_a_model_that_is_done_goes_on_with_spare_questions(tmp_path, monkeypatch):
    spare_asked = threading.Event()

    def chat(model, system, user):
        if user == "spare":
            spare_asked.set()
        elif model["id"] == "slow":  # answers only once the other model was asked something else
            assert spare_asked.wait(10)
        return reply()

    monkeypatch.setattr(client, "chat", chat)
    spec = load_config(CONFIG)["models"]["fast"]
    answers = Answers({m: spec | {"id": m} for m in ("quick", "slow")}, tmp_path)
    own = [Question(m, "zero-1", "rules", "own", "") for m in ("quick", "slow")]
    spare = [Question(m, "zero-1", "rules", "spare", "") for m in ("quick", "slow")]
    answers.ask(own, workers=1, spare=spare)
    assert not answers.missing([*own, spare[0]])
    answers.ask([], spare=spare)  # spare questions alone are no reason to ask


def test_two_modes_of_one_model_share_its_server(tmp_path, monkeypatch):
    asked, busy = [], threading.Lock()

    def chat(model, system, user):
        assert busy.acquire(blocking=False)  # never two questions at the same time
        time.sleep(0.01)
        busy.release()
        asked.append((model["request"]["chat_template_kwargs"]["enable_thinking"], user))
        return reply("scam" if model["request"]["temperature"] else "not_scam")

    monkeypatch.setattr(client, "chat", chat)
    models = load_config(CONFIG)["models"]
    assert models["fast"]["id"] == models["thorough"]["id"]
    answers = Answers(models, tmp_path)
    both = [Question(m, "zero-1", "rules", f"message {n}", "") for n in range(3) for m in models]
    answers.ask(both, workers=1)
    assert asked == [(m == "thorough", f"message {n}") for n in range(3) for m in models]
    assert [answers.says_scam(q) for q in both] == [False, True] * 3
    assert not Answers(models, tmp_path).missing(both)  # one file holds the answers of both modes


def test_estimate(tmp_path):
    spec = load_config(CONFIG)["models"]["fast"] | {"usd_per_mtok": {"input": 1, "output": 2}}
    questions = [Question(m, "zero-1", "r" * 7000, "", "") for m in ("a", "b") for _ in range(60)]
    limits = {"requests": 30, "input_tokens": 1000}
    for limited, hours in ({}, 0), ({"per_minute": limits}, 2):  # 60 x 2,000 tokens, side by side
        models = {m: spec | {"id": m} | limited for m in ("a", "b")}
        assert Answers(models, tmp_path).estimate(questions) == pytest.approx(
            (hours, 120 * (2000 * 1 + client.OUTPUT_TOKENS * 2) / 1e6))


def test_pace_stays_within_the_limits(monkeypatch):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(client, "time", SimpleNamespace(monotonic=lambda: clock.now))

    class Stop(threading.Event):
        def wait(self, seconds):  # instead of sleeping
            assert seconds > 0
            clock.now += seconds

    pace, sent = Pace(requests=5, input_tokens=1000), []
    for tokens in [100] * 12 + [400] * 6 + [5000, 10]:
        pace.wait(tokens, Stop())
        sent.append((clock.now, tokens))
        clock.now += 1
    for start, _ in sent:
        minute = [n for at, n in sent if start <= at < start + 60]
        assert len(minute) <= 5 and sum(minute[:-1]) < 1000  # the last one may cross the limit
    assert clock.now < 7 * 60  # and it does not wait longer than needed


# ================================================================ the host ===

HOST = {"id": "fake-fast", "url": "https://host.example/v1/chat/completions",
        "request": {"temperature": 0}}


class Response:
    def __init__(self, status, body):
        self.status_code, self.text = status, json.dumps(body)

    def json(self):
        return json.loads(self.text)


def test_request_and_answer(tmp_path, monkeypatch):
    seen = {}

    def post(url, **request):
        seen.update(request, url=url)
        return Response(200, {
            "id": "req_7", "usage": {"prompt_tokens": 9, "completion_tokens": 7,
                                     "total_tokens": 30},  # 14 more for the thinking
            "choices": [{"finish_reason": "stop", "message": {"content": reply()["text"]}}]})

    monkeypatch.setattr(client.requests, "post", post)
    answers = ask(tmp_path, monkeypatch, client.chat, [question(1)])
    spec, body = answers.models["fast"], seen["json"]
    assert seen["url"] == spec["url"] and body["model"] == "fake-fast"
    assert body.items() >= spec["request"].items()
    assert body["messages"] == [{"role": "system", "content": "rules"},
                                {"role": "user", "content": "message 1"}]
    assert body["response_format"]["json_schema"]["schema"] == prompts.SCHEMA
    line = answers.get(question(1))
    assert line["tokens"] == {"input": 9, "output": 21} and line["request_id"] == "req_7"
    assert line["answer"]["verdict"] == "scam"


def test_key_goes_to_its_host_only(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(client.requests, "post", lambda url, headers, **_: (
        seen.append((url, headers)), Response(200, {}))[1])
    own = load_config(CONFIG)["models"]["fast"]  # a server on this computer
    client.chat(own, "rules", "message")
    with pytest.raises(SystemExit, match=client.KEY):
        client.chat(HOST, "rules", "message")
    monkeypatch.setenv(client.KEY, "very-secret")
    client.chat(own, "rules", "message")
    answers = Answers({"fast": HOST}, tmp_path)
    answers.ask([question(1)])
    assert seen == [(own["url"], {})] * 2 + [
        (HOST["url"], {"Authorization": "Bearer very-secret"})]
    assert "secret" not in json.dumps(answers.get(question(1)))


@pytest.mark.parametrize("status, body, error", [
    (429, "Quota exceeded for metric: free_tier_input_token_count, limit: 16000", Busy),
    (429, {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}, UsedUp),
    (503, "The model is overloaded", Busy),
    (400, "no such model for the key very-secret", SystemExit),
])
def test_errors_of_the_host(monkeypatch, status, body, error):
    monkeypatch.setenv(client.KEY, "very-secret")
    monkeypatch.setattr(client.requests, "post", lambda *_, **__: Response(status, body))
    with pytest.raises(error, match=str(status)) as e:
        client.chat(HOST, "rules", "message")
    assert "secret" not in str(e.value)
    with pytest.raises(error, match="HTTP"):  # the same without a key
        client.chat(HOST | {"url": "http://localhost:8080/v1/chat/completions"}, "rules", "message")


def test_answer_that_llama_cpp_cannot_read(monkeypatch):
    error = "The model produced output that does not match the expected peg-gemma4 format"
    monkeypatch.setattr(client.requests, "post", lambda *_, **__: Response(
        500, {"error": {"code": 500, "message": error, "type": "server_error"}}))
    answer = client.chat(load_config(CONFIG)["models"]["fast"], "rules", "message")
    assert answer["stop"] == "format" and client.parse(answer) is None


def test_no_answer_in_time_is_busy(monkeypatch):
    def post(*_, **__):
        raise client.requests.Timeout

    monkeypatch.setattr(client.requests, "post", post)
    with pytest.raises(Busy, match="Timeout"):
        client.chat(load_config(CONFIG)["models"]["fast"], "rules", "message")


def test_settings_of_one_model(monkeypatch):
    sent = {}
    monkeypatch.setenv(client.KEY, "very-secret")
    monkeypatch.setattr(client.requests, "post", lambda url, json, **_: (
        sent.update(json), Response(200, {}))[1])
    client.chat({"id": "m", "url": "u", "system_start": "<|think|>", "request": {
        "reasoning_effort": "high", "response_format": None}}, "rules", "message")
    assert sent["messages"][0]["content"] == "<|think|>rules"
    assert sent["reasoning_effort"] == "high" and "response_format" not in sent


def test_blocked_question_is_an_unusable_answer(monkeypatch):
    monkeypatch.setattr(client.requests, "post", lambda *_, **__: Response(200, {"choices": []}))
    answer = client.chat(load_config(CONFIG)["models"]["fast"], "rules", "message")
    assert answer["stop"] == "blocked" and client.parse(answer) is None
