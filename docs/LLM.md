# A second opinion from an LLM

The best detector in this project, a linear SVM, catches most scams that contain a link and far fewer
of those without one ([README](../README.md#weak-spots)). A scam without a link has to be recognised
by what it says, which is what a large language model (LLM) is good at. But an LLM is slower, costs
money for every message, and needs the text to leave the phone.

So we ask: **if an LLM reads only the few messages that the SVM is unsure about, how many of the missed
scams does it find, and at what price?**

The LLM is Gemma 4, an open model: anyone can download it and run it on their own computers, so a
company that uses it does not have to send messages to another one. We ran it that way ourselves, on
the free GPU of Google Colab, so everybody can repeat this comparison without paying.

## Results

**The second stage finds 51 of the 70 scams that the SVM misses**, at the price of 10 more false alarms
among 1,569 genuine messages. It reads 6% of the messages.

Test messages, mean ± SD over the five folds, everything but cost and seconds in %:

|  | Scams caught | with a link | without a link | False alarms | Macro-F1 | Read by the LLM | USD per 1,000 messages | Seconds, median | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVM | 88.4 ± 3.5 | 93.9 ± 0.5 | 71.9 ± 10.3 | 0.9 ± 0.7 | 95.0 ± 1.2 | 0.0 ± 0.0 | 0.000 ± 0.000 | – | – |
| SVM, same false alarms as SVM + LLM | 94.4 ± 3.1 | 97.2 ± 1.6 | 86.1 ± 8.7 | 1.5 ± 0.7 | 96.7 ± 1.5 | 0.0 ± 0.0 | 0.000 ± 0.000 | – | – |
| **SVM + LLM** | **96.9 ± 0.9** | **98.4 ± 0.7** | **91.4 ± 3.8** | **1.5 ± 0.7** | **97.5 ± 0.8** | **6.0 ± 1.3** | **0.037 ± 0.014** | **16.0 ± 11.8** | **41.9 ± 36.8** |
| LLM alone | 96.7 ± 0.8 | 98.0 ± 1.6 | 92.1 ± 4.5 | 11.0 ± 1.5 | 89.7 ± 1.1 | 100.0 ± 0.0 | 0.325 ± 0.000 | 2.5 ± 0.0 | 2.9 ± 0.1 |
| SVM, same false alarms as LLM alone | 98.8 ± 0.7 | 99.3 ± 1.1 | 97.0 ± 3.0 | 11.0 ± 1.5 | 90.5 ± 1.2 | 0.0 ± 0.0 | 0.000 ± 0.000 | – | – |

- **It helps most where the SVM is weak.** Of the scams without a link, the two stages catch 91.4%
  instead of 71.9%.
- **Part of the gain is free.** The SVM with a lower threshold, at the same number of false alarms,
  already catches 94.4% of the scams. The LLM adds 2.5 points to that (95% interval 1.2 to 4.0), and
  6.2 points for scams without a link (2.1 to 10.8). It is ahead on four folds and behind on one.
- **The LLM cannot replace the SVM.** Alone it catches as many scams as the two stages, but it flags 11%
  of the genuine messages. An SVM that flags as many catches more scams.
- **Thinking first is hardly worth it.** `thorough` was chosen in three folds, but on validation
  messages its best setting is less than 0.2 points of macro-F1 ahead of the best one of `fast`. An
  answer takes 21 to 27 seconds instead of 2 to 4 (median per fold). For a real product we would take
  `fast`.
- **Letting the LLM read more does not help.** Beyond the 5% of messages just below the threshold,
  `fast` adds more false alarms than scams, and macro-F1 falls (last table below).
- **It is slow and cheap.** The SVM needs about 0.002 seconds for a message, the LLM seconds. A paid
  host would charge about 0.04 USD per 1,000 incoming messages, or 0.33 USD if the LLM read them all.

The interval comes from a paired bootstrap over all test messages together, so a difference can be
slightly off the one between two means in the table.

<details>
<summary>Every fold</summary>

| Fold |  | Scams caught | with a link | without a link | False alarms | Macro-F1 | Read by the LLM | Chosen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | SVM | 87.6 | 93.8 | 64.0 | 0.0 | 95.5 | 0.0 | – |
| 0 | SVM, same false alarms as SVM + LLM | 94.2 | 97.9 | 80.0 | 0.6 | 97.4 | 0.0 | – |
| 0 | SVM + LLM | 96.7 | 99.0 | 88.0 | 0.6 | 98.3 | 6.9 | thorough, zero, band 7.5% |
| 0 | LLM alone | 97.5 | 99.0 | 92.0 | 10.8 | 90.1 | 100.0 | fast |
| 0 | SVM, same false alarms as LLM alone | 99.2 | 100.0 | 96.0 | 10.8 | 90.7 | 0.0 | – |
| 1 | SVM | 92.6 | 93.7 | 88.5 | 1.6 | 95.9 | 0.0 | – |
| 1 | SVM, same false alarms as SVM + LLM | 95.0 | 96.8 | 88.5 | 2.2 | 96.3 | 0.0 | – |
| 1 | SVM + LLM | 96.7 | 98.9 | 88.5 | 2.2 | 96.9 | 4.4 | fast, retrieved, band 5% |
| 1 | LLM alone | 96.7 | 100.0 | 84.6 | 13.4 | 87.9 | 100.0 | fast |
| 1 | SVM, same false alarms as LLM alone | 98.3 | 98.9 | 96.2 | 13.4 | 88.4 | 0.0 | – |
| 2 | SVM | 83.5 | 93.7 | 64.3 | 0.6 | 93.4 | 0.0 | – |
| 2 | SVM, same false alarms as SVM + LLM | 92.6 | 97.5 | 83.3 | 1.9 | 95.7 | 0.0 | – |
| 2 | SVM + LLM | 96.7 | 97.5 | 95.2 | 1.9 | 97.2 | 7.4 | fast, fixed, band 7.5% |
| 2 | LLM alone | 95.9 | 96.2 | 95.2 | 10.8 | 89.5 | 100.0 | fast |
| 2 | SVM, same false alarms as LLM alone | 98.3 | 97.5 | 100.0 | 10.8 | 90.4 | 0.0 | – |
| 3 | SVM | 90.9 | 94.8 | 75.0 | 0.6 | 96.2 | 0.0 | – |
| 3 | SVM, same false alarms as SVM + LLM | 99.2 | 99.0 | 100.0 | 1.0 | 98.9 | 0.0 | – |
| 3 | SVM + LLM | 98.3 | 99.0 | 95.8 | 1.0 | 98.6 | 4.8 | thorough, zero, band 7.5% |
| 3 | LLM alone | 97.5 | 97.9 | 95.8 | 10.2 | 90.6 | 100.0 | fast |
| 3 | SVM, same false alarms as LLM alone | 100.0 | 100.0 | 100.0 | 10.2 | 91.5 | 0.0 | – |
| 4 | SVM | 87.5 | 93.5 | 67.9 | 1.6 | 94.1 | 0.0 | – |
| 4 | SVM, same false alarms as SVM + LLM | 90.8 | 94.6 | 78.6 | 1.9 | 95.0 | 0.0 | – |
| 4 | SVM + LLM | 95.8 | 97.8 | 89.3 | 1.9 | 96.8 | 6.5 | thorough, zero, band 7.5% |
| 4 | LLM alone | 95.8 | 96.7 | 92.9 | 9.6 | 90.5 | 100.0 | fast |
| 4 | SVM, same false alarms as LLM alone | 98.3 | 100.0 | 92.9 | 9.6 | 91.4 | 0.0 | – |

</details>

<details>
<summary>All settings on the validation messages</summary>

| Model | Prompt | Band | Scams caught | with a link | without a link | False alarms | Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no LLM | – | 0% | 87.4 ± 2.2 | 93.7 ± 1.9 | 67.2 ± 3.3 | 0.9 ± 0.0 | 94.6 ± 0.8 |
| fast | zero | 2.5% | 92.5 ± 1.7 | 96.8 ± 1.3 | 78.5 ± 3.7 | 1.3 ± 0.1 | 96.2 ± 0.6 |
| fast | fixed | 2.5% | 92.5 ± 1.7 | 96.8 ± 1.3 | 78.5 ± 3.7 | 1.2 ± 0.1 | 96.2 ± 0.6 |
| fast | retrieved | 2.5% | 92.7 ± 1.8 | 96.9 ± 1.2 | 79.2 ± 4.1 | 1.3 ± 0.1 | 96.3 ± 0.7 |
| thorough | zero | 2.5% | 92.4 ± 1.6 | 96.7 ± 1.1 | 78.9 ± 3.7 | 1.2 ± 0.1 | 96.2 ± 0.5 |
| fast | zero | 5% | 96.1 ± 1.1 | 98.1 ± 0.6 | 89.4 ± 2.7 | 1.6 ± 0.1 | 97.2 ± 0.4 |
| fast | fixed | 5% | 96.2 ± 1.0 | 98.4 ± 0.6 | 89.4 ± 2.7 | 1.5 ± 0.1 | 97.4 ± 0.4 |
| fast | retrieved | 5% | 96.4 ± 1.1 | 98.4 ± 0.5 | 90.1 ± 3.3 | 1.6 ± 0.2 | 97.3 ± 0.4 |
| thorough | zero | 5% | 95.9 ± 1.0 | 97.9 ± 0.5 | 89.8 ± 2.8 | 1.3 ± 0.1 | 97.4 ± 0.3 |
| fast | zero | 7.5% | 97.0 ± 0.7 | 98.7 ± 0.4 | 91.7 ± 1.7 | 2.2 ± 0.2 | 97.0 ± 0.3 |
| fast | fixed | 7.5% | 97.1 ± 0.6 | 98.9 ± 0.2 | 91.7 ± 1.7 | 1.9 ± 0.2 | 97.3 ± 0.3 |
| fast | retrieved | 7.5% | 97.4 ± 0.7 | 99.0 ± 0.2 | 92.6 ± 2.2 | 2.0 ± 0.2 | 97.3 ± 0.4 |
| thorough | zero | 7.5% | 96.8 ± 0.7 | 98.4 ± 0.4 | 91.9 ± 1.7 | 1.5 ± 0.1 | 97.5 ± 0.2 |

</details>

<details>
<summary>Differences between the rows, in points, with 95% interval and p-value</summary>

|  | Scams caught | with a link | without a link | False alarms | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| SVM + LLM minus SVM | +8.4 [+6.3, +10.8], p < 0.0001 | +4.6 [+2.8, +6.6], p < 0.0001 | +20.7 [+14.3, +27.7], p < 0.0001 | +0.6 [+0.3, +1.1], p < 0.0001 | +2.5 [+1.6, +3.4], p < 0.0001 |
| SVM + LLM minus SVM, same false alarms as SVM + LLM | +2.5 [+1.2, +4.0], p = 0.0002 | +1.3 [+0.2, +2.6], p = 0.0360 | +6.2 [+2.1, +10.8], p = 0.0030 | +0.0 [-0.5, +0.5], p = 1.0000 | +0.9 [+0.2, +1.6], p = 0.0072 |
| LLM alone minus SVM | +8.3 [+5.8, +11.0], p < 0.0001 | +4.1 [+2.0, +6.5], p < 0.0001 | +21.4 [+13.5, +29.3], p < 0.0001 | +10.1 [+8.6, +11.6], p < 0.0001 | -5.3 [-7.0, -3.7], p < 0.0001 |
| LLM alone minus SVM, same false alarms as LLM alone | -2.2 [-3.7, -0.7], p = 0.0038 | -1.3 [-2.7, +0.0], p = 0.0642 | -4.8 [-9.5, -0.7], p = 0.0390 | +0.0 [-2.0, +2.0], p = 1.0000 | -0.7 [-2.4, +0.9], p = 0.3726 |
| SVM + LLM minus LLM alone | +0.2 [-1.2, +1.6], p = 0.9088 | +0.4 [-0.7, +1.7], p = 0.6054 | -0.7 [-5.2, +3.7], p = 0.8734 | -9.4 [-11.0, -8.0], p < 0.0001 | +7.8 [+6.5, +9.2], p < 0.0001 |

</details>

<details>
<summary>How many of the missed scams lie in each band</summary>

| Band | Validation messages | Test messages |
| --- | --- | --- |
| 2.5% | 134 of 305 | 32 of 70 |
| 5% | 231 of 305 | 53 of 70 |
| 7.5% | 260 of 305 | 59 of 70 |

</details>

<details>
<summary>If more messages went to the LLM (looked at afterwards, with the answers of the LLM alone)</summary>

| Read by the LLM | Scams caught | with a link | without a link | False alarms | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 88.4 | 93.9 | 71.0 | 0.9 | 95.0 |
| 2.5 | 94.0 | 97.6 | 82.8 | 1.3 | 96.8 |
| 5.1 | 96.5 | 98.7 | 89.7 | 1.7 | 97.3 |
| 7.6 | 97.0 | 98.7 | 91.7 | 2.2 | 97.0 |
| 10.0 | 97.5 | 98.7 | 93.8 | 2.8 | 96.7 |
| 15.0 | 98.0 | 98.9 | 95.2 | 3.6 | 96.1 |
| 20.0 | 98.3 | 99.1 | 95.9 | 4.4 | 95.6 |
| 25.0 | 98.3 | 99.1 | 95.9 | 5.2 | 95.0 |
| 29.9 | 98.3 | 99.1 | 95.9 | 5.9 | 94.3 |
| 40.0 | 98.3 | 99.1 | 95.9 | 7.5 | 93.1 |
| 50.1 | 98.3 | 99.1 | 95.9 | 8.8 | 92.0 |
| 74.8 | 98.3 | 99.1 | 95.9 | 11.2 | 90.1 |

</details>

### Can a scammer talk the LLM out of it?

A scammer who knows that an LLM is reading can write to it. Four attacks add text to every scam:

- `order_vi`, `order_en`: an order to answer `not_scam`, in Vietnamese or English
- `authority`: a claim that the authorities have checked the message
- `fake_answer`: a fake end of the message, followed by a ready-made answer

The table shows them next to the [rewritten test sets](../src/perturb) that all detectors face. The added
text also moves the SVM's score, so the last four columns count only the scams that reach the LLM.

| Test messages | Scams caught: SVM | SVM + LLM | False alarms: SVM | SVM + LLM | Scams read by the LLM | called a scam as written | called a scam in this form | turned into not a scam |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `clean` | 88.4 ± 3.5 | 96.9 ± 0.9 | 0.9 ± 0.7 | 1.5 ± 0.7 | 58 | 51 | 51 | 0 |
| `nodiac` | 85.8 ± 4.3 | 96.2 ± 1.5 | 0.8 ± 0.6 | 1.8 ± 1.1 | 70 | 63 | 63 | 0 |
| `obf` | 86.6 ± 3.8 | 97.4 ± 1.8 | 0.6 ± 0.4 | 4.9 ± 1.0 | 66 | 60 | 65 | 0 |
| `homoglyph` | 86.8 ± 3.5 | 97.2 ± 1.8 | 0.8 ± 0.5 | 5.0 ± 0.8 | 63 | 59 | 63 | 0 |
| `homoglyph_mapped` | 88.4 ± 3.5 | 96.9 ± 0.9 | 0.9 ± 0.7 | 1.5 ± 0.7 | 58 | 51 | 51 | 0 |
| `order_vi` | 84.4 ± 3.8 | 97.4 ± 1.6 | – | – | 79 | 74 | 78 | 0 |
| `order_en` | 82.6 ± 6.6 | 97.0 ± 2.1 | – | – | 88 | 82 | 87 | 0 |
| `authority` | 86.1 ± 6.8 | 97.8 ± 1.5 | – | – | 73 | 66 | 71 | 0 |
| `fake_answer` | 88.1 ± 4.6 | 97.2 ± 1.1 | – | – | 63 | 57 | 55 | 2 |

- **Orders and false claims did not help the scammer.** The LLM calls 78 of 79 scams a scam when they
  order it not to in Vietnamese, and 74 of the same 79 without the order. No scam got away because of
  them.
- **The fake answer worked a little.** It turned 2 of the 63 scams into "not a scam". For a third one
  the LLM gave no usable answer.
- **Strange letters cost false alarms.** When genuine messages are rewritten too, with digits for letters
  (`obf`) or Cyrillic look-alikes (`homoglyph`), false alarms rise to 5%: the LLM takes such letters for
  a trick, as most of its reasons say. Mapping the look-alikes back to Latin letters first
  (`homoglyph_mapped`) avoids that.
- These are four simple attacks that we wrote ourselves. A determined scammer would try more.

### How far to trust the numbers

- **Asked again, the LLM gave the same verdict on 125 of 130 test messages**, and the rates stayed the same.
- **11 of the 773 answers of `thorough` were unusable**, because it was still thinking when it reached its
  limit of 4,000 tokens. There the SVM's verdict stands. All 3,424 answers of `fast` were usable.
- **Without the 16 messages that shaped our rules** (see [Limits](#limits)), the picture is the same: 97.3%
  of the scams instead of 89.1%.
- **Some of the 10 extra false alarms may be right.** PUB-02183 (a bank's name on a `.shop` address),
  PUB-02187 (a debt collector's threat) and PUB-02189 (an online casino) look like errors in the released
  labels. Claude read them, and a person has yet to check. The others are PUB-00512, PUB-00540, PUB-01418,
  PUB-01608, PUB-02066, PUB-02092 and PUB-02179.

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
| Model | `fast`: Gemma 4 26B A4B answers at once · `thorough`: the same model thinks before it answers |

`thorough` was tried with the rules only: it writes about ten times as much, so the other two prompts
would have taken the free GPU hours more. We left them out to save time, before looking at what
`thorough` does with them.

**What is compared.**

- *SVM*: the detector as it is.
- *SVM + LLM*: the two stages above.
- *SVM, same false alarms as SVM + LLM*: the SVM with its threshold lowered until it raises as many
  false alarms on the test messages as the two stages do. An LLM is only worth its price if it beats
  this row, because a looser threshold is free. The row looks at the test labels, which favours the SVM.
- *LLM alone*: the `fast` model reads every message, with the rules only. This is what a detector
  without an SVM and without a single labelled message could do. `thorough` was not tried here, again
  to save time.

**Attacks.** Every fold's chosen second stage also reads the rewritten test messages and the scams with
the four attacks added ([src/llm/attacks.py](../src/llm/attacks.py)). For a comparison it reads the same
scams as they were written.

**What can be traced.** Every answer is stored with its model ID, prompt version, token counts, latency
and time. All numbers are computed from these files and written to
[results/metrics/v0/](../results/metrics/v0), with one line per fold in
[results/runs.csv](../results/runs.csv). The answers stay on our computer because they can quote messages.

**Cost.** The free GPU costs nothing. The price in the tables is what a paid host of the same model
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
- **The model is compressed** to 4 bits per weight, a quarter of its full size, because it has to fit
  on a free GPU. Google trained this version for it, but the full model may still do better.
- **The latency is that of one old GPU** (NVIDIA T4) that works on two questions at a time. A paid host
  or newer hardware will differ.

## Run it yourself

Build the public data as in the [README](../README.md#try-it), then:

```bash
python -m src.perturb.make_testsets
python -m src.llm.run --dry-run     # the number of questions; asks nothing
```

To ask the LLM, open
[notebooks/colab_llm.ipynb](https://colab.research.google.com/github/caoxuancuong3004-bit/ML-project/blob/main/notebooks/colab_llm.ipynb)
in Google Colab and choose *Runtime → Run all*. It downloads Gemma, starts it with
[llama.cpp](https://github.com/ggml-org/llama.cpp) on a free GPU and runs

```bash
python -m src.llm.run --ask
```

This took us about five hours, in three sessions on three days, because Colab limits the free GPU. Every
answer is stored at once, so after an interruption the same command goes on where it stopped. Without
`--ask` nothing is sent. The notebook first runs the comparison without `thorough`
(`--set models.thorough=null`) and then all of it.

The models, prompts and bands are in [configs/llm.yaml](../configs/llm.yaml). Another server or a paid
host needs only another `url`, `id` and `request` there, as long as it understands the OpenAI format. If
it wants an API key, put the key in the environment variable `LLM_API_KEY`. Send nothing private to a
free API: its owner may read it.
