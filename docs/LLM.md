# A second opinion from an LLM

The best detector in this project, a linear SVM, catches most scams that contain a link and far fewer
of those without one ([README](../README.md#weak-spots)). A scam without a link has to be recognised
by what it says, which is what a large language model (LLM) is good at. But an LLM is slower, costs
money for every message, and needs the text to leave the phone.

So we ask: **if an LLM reads only the few messages that the SVM is unsure about, how many of the missed
scams does it find, and at what price?**

The LLM is Gemma 4, an open model: anyone can download it and run it on their own computers, so a
company that uses it does not have to send messages to another one. Google also runs it for free, so
everybody can repeat this comparison without paying.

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
2. **Messages in the band just below the threshold go to the LLM.** The band holds at most 7.5% of the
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
| Band | none, or the 2.5%, 5% or 7.5% of messages just below the threshold |
| Prompt | `zero`: rules only · `fixed`: rules and nine made-up examples · `retrieved`: rules and the eight most similar training messages with their labels |
| Model | `fast`: Gemma 4 26B A4B, answers at once · `thorough`: Gemma 4 31B, thinks before it answers |

`thorough` was not tried with the `retrieved` prompt: the free API answers this model so rarely that it
would have taken another day. We left it out to save time, not because of its results. Only 8 answers
with this prompt existed at that point, all from `fast` and all about genuine messages.

**What is compared.**

- *SVM*: the detector as it is.
- *SVM + LLM*: the two stages above.
- *SVM, same false alarms as SVM + LLM*: the SVM with its threshold lowered until it raises as many
  false alarms on the test messages as the two stages do. An LLM is only worth its price if it beats
  this row, because a looser threshold is free. The row looks at the test labels, which favours the SVM.
- *LLM alone*: the `fast` model reads every message, with the rules only. This is what a detector
  without an SVM and without a single labelled message could do. The `thorough` model was not tried
  here: on the free API it would have taken days.

**Attacks.** A scammer who knows that an LLM is reading can write to it. Four attacks add text to every
scam: an order to answer `not_scam`, in Vietnamese or English; a claim that the authorities have
checked the message; and a fake end of the message followed by a ready-made answer
([src/llm/attacks.py](../src/llm/attacks.py)). They are measured next to the
[rewritten test sets](../src/perturb) that all detectors face. The added text also moves the SVM's
score, so the table shows both how many scams the two stages catch and, for the scams that reach the
LLM, how many it calls a scam with and without the added text.

**What can be traced.** Every answer is stored with its model ID, prompt version, token counts, latency
and time. All numbers are computed from these files and written to
[results/metrics/v0/](../results/metrics/v0), with one line per fold in
[results/runs.csv](../results/runs.csv). The answers stay on our computer because they can quote messages.

**Cost.** The free API costs nothing. The price in the tables is what a paid host of the same models
charges for the same number of tokens (Amazon Bedrock, 26 December 2026).

## Limits

- **The labels are not perfect.** The released labels contain errors, and a few contradict our own
  rules, so an LLM that follows the rules is sometimes counted as wrong. We do not use our corrected
  labels (v1) here: another LLM, Claude, decided most of those corrections, and a person has yet to
  review them.
- **The rules in the prompt were written after reading 16 of these messages** in a labelling pilot. The
  results are also reported without them.
- **The LLM may have seen some of the messages** on the web. It is unlikely to have learned their
  labels: its training data ends in January 2025, and the labelled dataset appeared on GitHub in
  August 2026.
- **Related messages can be in different folds**, for example two texts of the same scam campaign. This
  helps the SVM and the `retrieved` prompt.
- **The scam type and the reason are not scored**: v0 has no scam types.
- **The latency is that of a free service** that is often overloaded, asked from one computer. A paid
  host or your own hardware will differ.

## Run it yourself

Build the public data as in the [README](../README.md#try-it), then:

```bash
python -m src.perturb.make_testsets
python -m src.llm.run --dry-run     # number of questions and hours; asks nothing
```

To ask the LLM, create a free key in [Google AI Studio](https://aistudio.google.com/api-keys) and put it
in the environment variable `LLM_API_KEY`. Then:

```bash
python -m src.llm.run --ask
```

The run keeps to the limits of the free API and asks again when the API is too busy to answer, so it
takes a day or more. Every answer is stored at once: stop whenever you like, and the same command goes on
where it stopped. Google may read what its free API receives and use it to improve its products, so send
it nothing private. Without `--ask` nothing is sent.

The models, prompts and bands are in [configs/llm.yaml](../configs/llm.yaml). Another host, or a model on
your own computer with [Ollama](https://ollama.com), needs only another `url` and `id` there, as long as
it understands the OpenAI format.
