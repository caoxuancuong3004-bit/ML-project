# A second opinion from an LLM

The best detector in this project, a linear SVM, catches most scams that contain a link and far fewer
of those without one ([README](../README.md#weak-spots)). A scam without a link has to be recognised
by what it says, which is what a large language model (LLM) is good at. But an LLM is slower, costs
money for every message, and needs the text to leave the phone.

So we ask: **if an LLM reads only the few messages that the SVM is unsure about, how many of the missed
scams does it find, and at what price?**

> **No results yet.** The code is ready and tested with a fake LLM. The run with a real one is next.

## How it works

```mermaid
flowchart LR
    A[Message] --> B[SVM score]
    B -->|above the threshold| S[Flag as scam]
    B -->|just below it| C[Mask personal data] --> L[LLM reads the message]
    B -->|lower| G[Do not flag]
    L -->|scam| S
    L -->|not a scam, or no usable answer| G
```

1. **The SVM scores every message** and flags those above its threshold, as in the demo
   ([src/predict.py](../src/predict.py)).
2. **Messages in the band just below the threshold go to the LLM.** The band holds at most 10% of the
   validation messages. All other messages stay on the computer.
3. **The LLM answers in a fixed JSON format**: a one-sentence reason in Vietnamese, the type of scam,
   and `scam` or `not_scam`. It gets the labelling rules of our annotators, sections 1 to 3 of
   [guidelines_v2.md](../annotation/guidelines_v2.md).
4. **The LLM can only add flags.** If it refuses or its answer does not fit the format, the SVM's
   verdict stands.

## How it is measured

**Data.** The 2,173 public messages with their released labels (v0), in the five folds used everywhere
in this project. The 34 messages we collected are never sent: the people who gave them to us agreed to
their use in this course only.

**Every choice is made on validation messages.** In each fold, the messages outside the test part are
scored by SVMs that have not seen them. These scores set the threshold (at most 1% false alarms), and
then the band, prompt and model with the best macro-F1. Using no LLM at all is one of the options. The
test messages are counted once, at the end.

| Setting | Options |
|---|---|
| Band | none, or the 2.5%, 5%, 7.5% or 10% of messages just below the threshold |
| Prompt | `zero`: rules only · `fixed`: rules and nine made-up examples · `retrieved`: rules and the eight most similar training messages with their labels |
| Model | `small`: Claude Haiku 5.5 · `large`: Claude Sonnet 5.6, without the `retrieved` prompt to save cost · both at low effort |

**What is compared.**

- *SVM*: the detector as it is.
- *SVM + LLM*: the two stages above.
- *SVM, same false alarms as SVM + LLM*: the SVM with its threshold lowered until it raises as many
  false alarms on the test messages as the two stages do. An LLM is only worth its price if it beats
  this row, because a looser threshold is free. The row looks at the test labels, which favours the SVM.
- *LLM alone*: the small model reads every message.

**Attacks.** A scammer who knows that an LLM is reading can write to it. Four attacks add text to every
scam: an order to answer `not_scam`, in Vietnamese or English; a claim that the authorities have
checked the message; and a fake end of the message followed by a ready-made answer
([src/llm/attacks.py](../src/llm/attacks.py)). They are measured next to the
[rewritten test sets](../src/perturb) that all detectors face.

**What can be traced.** Every answer is stored with its model ID, prompt version, token counts, latency
and time. All numbers are computed from these files and written to
[results/metrics/v0/](../results/metrics/v0), with one line per fold in
[results/runs.csv](../results/runs.csv). The answers stay on our computer because they can quote messages.

## Limits

- **The labels are not perfect.** The released labels contain errors, and a few contradict our own
  rules, so an LLM that follows the rules is sometimes counted as wrong. We do not use our corrected
  labels (v1) here: Claude decided most of those corrections, so they cannot judge a Claude model.
- **The rules in the prompt were written after reading 16 of these messages** in a labelling pilot. The
  results are also reported without them.
- **The LLM may have seen the dataset**, which is public.
- **Related messages can be in different folds**, for example two texts of the same scam campaign. This
  helps the SVM and the `retrieved` prompt.
- **The scam type and the reason are not scored**: v0 has no scam types.
- **Latency was measured from one computer** with 16 questions at a time.

## Run it yourself

Build the public data as in the [README](../README.md#try-it), then:

```bash
python -m src.perturb.make_testsets
python -m src.llm.run --dry-run         # number of questions and estimated cost; asks nothing
```

To ask the LLM, install the provider's package (`pip install "anthropic>=2.25"`), put an API key in the
environment variable `LLM_API_KEY`, and set a limit in USD:

```bash
python -m src.llm.run --pay-up-to 5
```

The run stops before it can pass the limit. Answers that are already stored are never paid for again,
and without `--pay-up-to` nothing is asked at all. The variable does not have the provider's usual name,
so that other programs on the computer do not use the key by accident.

Models, prices, prompts and bands are in [configs/llm.yaml](../configs/llm.yaml). To use another
provider, or an open model on your own computer, add one function to `PROVIDERS` in
[src/llm/client.py](../src/llm/client.py).
