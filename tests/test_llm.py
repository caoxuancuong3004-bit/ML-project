"""src.llm on made-up messages with a fake LLM: no network, no API key."""

import csv
import json
import re
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from synth import LEGIT, make_records, write_dataset

from src.common.io import read_jsonl, write_json, write_jsonl
from src.llm import client, prompts
from src.llm.attacks import ATTACKS, attack
from src.llm.client import Answers, OverBudget, Question
from src.llm.evaluate import band_edge, matched_threshold, rates
from src.llm.experiment import Experiment
from src.llm.run import run
from src.perturb.diacritics import strip_diacritics
from src.train import load_config

CONFIG = "configs/llm.yaml"
TOKENS = {"input": 100, "cache_write": 0, "cache_read": 1000, "output": 50}


def reply(verdict="scam", **changes):
    answer = {"reason": "vì thế", "scam_type": "other" if verdict == "scam" else "none",
              "verdict": verdict}
    return {"text": json.dumps(answer), "finished": True, "stop": "end_turn",
            "request_id": "req_1", "tokens": dict(TOKENS)} | changes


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
                 "repeats": 2, "bootstrap": 50, "models": {
                     "small": {"provider": "fake", "id": "fake-small"},
                     "large": {"provider": "fake", "id": "fake-large"}}}
    where = {"config": CONFIG, "overrides": overrides, "cache": root / "cache",
             "metrics": root / "m.json", "runs_csv": root / "runs.csv"}
    llm = FakeLLM({r["id"]: r["y"] for r in records})
    exp = Experiment(load_config(CONFIG, overrides), where["cache"], workers=1)  # fills the cache
    client.PROVIDERS["fake"] = llm
    assert run(**where, dry_run=True, pay_up_to=1) is None and run(**where) is None
    asked_without_a_yes = len(llm.asked)
    result = run(**where, pay_up_to=1)
    exp.answers = Answers(exp.models, where["cache"] / "answers")
    questions = [q for _, step in exp.stages() for q in step]
    yield SimpleNamespace(root=root, where=where, records=records, llm=llm, exp=exp,
                          questions=questions, result=result,
                          asked_without_a_yes=asked_without_a_yes)
    del client.PROVIDERS["fake"]


# =============================================================== end to end ===

def test_nothing_is_asked_without_a_limit(world):
    assert world.asked_without_a_yes == 0


def test_every_question_is_asked_once(world, capsys):
    assert len(world.llm.asked) == len({world.exp.answers.key(q) for q in world.questions})
    before = (world.root / "m.json").read_bytes(), (world.root / "runs.csv").read_bytes()
    assert run(**world.where) == world.result  # no limit needed: every answer is stored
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
    small = load_config(CONFIG)["models"]["small"]["usd_per_mtok"]
    each = (100 * small["input"] + 1000 * small["cache_read"] + 50 * small["output"]) / 1e6
    row = world.result["test"]["llm_alone"]["mean"]
    assert row["usd_per_1000"]["mean"] == pytest.approx(1000 * each, abs=1e-6)
    without_cache = 1000 * each + 1000 * 1000 * (small["input"] - small["cache_read"]) / 1e6
    assert row["usd_per_1000_no_cache"]["mean"] == pytest.approx(without_cache, abs=1e-6)


def test_attacks_are_measured(world):
    r = world.result["rewritten"]
    assert set(r) == {"clean", "nodiac", *ATTACKS}
    assert r["order_en"]["llm_alone"]["recall"]["mean"] == 0  # the fake LLM obeys this one
    assert r["order_vi"]["llm_alone"]["recall"]["mean"] == 1
    for part in r.values():  # the second stage can only add flags
        assert part["svm_llm"]["recall"]["mean"] >= part["svm"]["recall"]["mean"]


def test_files_can_be_traced_and_committed(world):
    text = (world.root / "m.json").read_text(encoding="utf-8")
    metrics = json.loads(text, parse_constant=pytest.fail)  # no NaN: not every reader takes it
    assert "splits" not in metrics  # src.eval.to_latex would take it for a detector's file
    assert "Ref " not in text and "vì thế" not in text  # no message and no answer
    rows = list(csv.DictReader(open(world.root / "runs.csv", encoding="utf-8")))
    assert Counter(r["model"] for r in rows) == {
        "svm_char_url_aug": 5, "svm_llm": 5, "llm_alone": 5}
    assert all("llm=fake-small" in r["notes"] and "prompt=" in r["notes"]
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
    before = {k: (exp.best[k], exp.alone[k], exp.trials[k]) for k in folds}
    try:
        for k, fold in folds.items():
            exp.folds = {k: fold}
            exp.records = records | {i: {**records[i], "y": 1 - records[i]["y"]}
                                     for i in fold["test"]}
            exp.choose()
            assert (exp.best[k], exp.alone[k], exp.trials[k]) == before[k]
    finally:
        exp.records, exp.folds = records, folds


def test_labels_that_claude_decided_are_refused(world, tmp_path):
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

def ask(tmp_path, monkeypatch, provider, questions, pay_up_to=1.0, **more):
    monkeypatch.setitem(client.PROVIDERS, "fake", provider)
    spec = load_config(CONFIG)["models"]["small"] | {"provider": "fake", "id": "fake-small"}
    answers = Answers({"small": spec}, tmp_path)
    answers.ask(questions, pay_up_to, **more)
    return answers


def question(n, prompt="zero-1", system="rules", again=0):
    return Question("small", prompt, system, f"message {n}", f"PUB-{n:05d} clean", again)


def test_answers_are_stored_and_asked_only_once(tmp_path, monkeypatch):
    asked = []

    def provider(model, system, user):
        asked.append(user)
        return reply()

    ask(tmp_path, monkeypatch, provider, [question(1), question(2), question(1)])
    assert len(asked) == 2
    answers = ask(tmp_path, monkeypatch, provider, [question(1), question(2)])
    assert len(asked) == 2 and answers.spent == 0 and answers.says_scam(question(1))
    ask(tmp_path, monkeypatch, provider, [question(1, prompt="zero-2"), question(1, again=1)])
    assert len(asked) == 4  # another prompt, and the same question once more


@pytest.mark.parametrize("bad", [
    {"text": "", "finished": False, "stop": "refusal"},
    {"text": '{"reason": "vì', "finished": False, "stop": "max_tokens"},
    {"text": '{"reason": "", "scam_type": "bank", "verdict": "maybe"}'},
    {"text": '["scam"]'},
])
def test_unusable_answer_leaves_the_svm_verdict(tmp_path, monkeypatch, bad):
    answers = ask(tmp_path, monkeypatch, lambda *_: reply(**bad), [question(1)])
    assert answers.says_scam(question(1)) is None  # not flagged by the second stage
    assert not answers.missing([question(1)]) and answers.spent > 0


def test_an_error_stops_the_run_and_keeps_the_answers(tmp_path, monkeypatch):
    def provider(model, system, user):
        if user == "message 3":
            raise ConnectionError
        return reply()

    with pytest.raises(ConnectionError):
        ask(tmp_path, monkeypatch, provider, [question(n) for n in range(1, 6)], workers=1)
    answers = ask(tmp_path, monkeypatch, provider, [])
    assert question(3) in answers.missing([question(n) for n in range(1, 6)])
    assert answers.get(question(1)) and answers.get(question(2))


def test_spending_stops_just_before_the_limit(tmp_path, monkeypatch):
    limit, most = 0.0025, 0.00101  # USD; `most`: one answer with all 2,000 output tokens
    many = [question(n) for n in range(1000)]
    with pytest.raises(OverBudget):
        ask(tmp_path, monkeypatch, lambda *_: reply(), many, limit)
    answers = ask(tmp_path, monkeypatch, lambda *_: reply(), [])
    spent = sum(client.usd(answers.models["small"], a["tokens"]) for a in answers.lines.values())
    assert limit - most < spent <= limit
    # from now on the estimate is the average of the stored answers
    assert answers.estimate(many[:10]) == pytest.approx(10 * spent / len(answers.lines))


def test_claude_request(tmp_path, monkeypatch):
    seen = {}

    class Anthropic:
        def __init__(self, **settings):
            seen["client"], self.messages = settings, self

        def create(self, **request):
            seen["request"] = request
            usage = SimpleNamespace(input_tokens=5, output_tokens=7, cache_read_input_tokens=9,
                                    cache_creation_input_tokens=None)
            blocks = [SimpleNamespace(type="thinking", thinking=""),
                      SimpleNamespace(type="text", text=reply()["text"])]
            return SimpleNamespace(content=blocks, stop_reason="end_turn", usage=usage,
                                   _request_id="req_7")

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Anthropic))
    client._anthropic_client.cache_clear()
    monkeypatch.delenv(client.KEY, raising=False)
    with pytest.raises(SystemExit, match=client.KEY):
        ask(tmp_path, monkeypatch, client.anthropic, [question(1)])
    monkeypatch.setenv(client.KEY, "sk-very-secret")
    answers = ask(tmp_path, monkeypatch, client.anthropic, [question(1)])
    client._anthropic_client.cache_clear()
    assert seen["client"]["api_key"] == "sk-very-secret"
    r = seen["request"]
    assert (r["model"], r["messages"]) == (
        "fake-small", [{"role": "user", "content": "message 1"}])
    assert r["system"][0]["text"] == "rules" and "cache_control" in r["system"][0]
    assert r["output_config"]["format"] == {"type": "json_schema", "schema": prompts.SCHEMA}
    assert not {"temperature", "top_p", "top_k"} & set(r)  # the API refuses these
    line = answers.get(question(1))
    assert line["tokens"] == {"input": 5, "output": 7, "cache_write": 0, "cache_read": 9}
    assert line["answer"]["verdict"] == "scam" and line["request_id"] == "req_7"
    stored = "".join(f.read_text(encoding="utf-8") for f in tmp_path.iterdir())
    assert "secret" not in stored + json.dumps(r)
