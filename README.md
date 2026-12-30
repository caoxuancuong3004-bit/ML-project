# Is this text a scam?

[![CI](https://github.com/caoxuancuong3004-bit/ML-project/actions/workflows/ci.yml/badge.svg)](https://github.com/caoxuancuong3004-bit/ML-project/actions/workflows/ci.yml)

This project compares 12 ways to flag scam SMS in Vietnamese, from keyword rules to fine-tuned
PhoBERT, on normal messages and on messages rewritten to get past filters. The best detector is
also one of the cheapest: a linear SVM on character n-grams and link features, which trains in
seconds on a laptop. An open LLM, Gemma 4, as a [second opinion](#a-second-opinion-from-an-llm) on the 6%
of messages just below its threshold finds most of the scams that it misses.

<img src="docs/demo.png" width="560" alt="The demo page flags a fake Vietcombank message, marks the words that raised its score and explains what is wrong with the link">

## Results

5-fold cross-validation on 2,200 messages, 579 of them scams. In each fold, a trained model gets the
threshold that flags at most 1% of the genuine validation messages.

| Detector | Macro-F1 | PR-AUC | False alarms | No diacritics | Obfuscated | Look-alike letters |
|---|---|---|---|---|---|---|
| Rules: keywords and links | 64.9 ± 1.7 | 40.4 | 39.0% | −0.1 | −1.1 | 0.0 |
| Naive Bayes, words | 84.2 ± 6.1 | 93.1 | 2.0% | 22.9 | −2.6 | 1.2 |
| Logistic regression, words | 91.6 ± 2.5 | 96.9 | 1.6% | 12.3 | −1.5 | 0.1 |
| SVM, words | 92.4 ± 1.7 | 97.1 | 1.4% | 11.1 | −0.9 | 1.1 |
| Naive Bayes, characters | 86.8 ± 2.6 | 93.1 | 2.6% | 19.7 | 0.1 | −0.3 |
| Logistic regression, characters | 91.8 ± 3.3 | 97.1 | 1.4% | 8.8 | 1.6 | 1.1 |
| SVM, characters | 93.2 ± 1.7 | 97.2 | 1.3% | 7.8 | 2.4 | 1.2 |
| SVM, characters + links | 93.4 ± 2.5 | 97.9 | 1.5% | 5.4 | 0.9 | 0.5 |
| **SVM, characters + links, augmented** | **94.3 ± 2.6** | **98.1** | **1.5%** | 1.0 | 1.6 | 1.3 |
| PhoBERT | 91.7 ± 6.4 | 97.0 | 1.4% | 5.7 | 4.0 | 15.7 |
| PhoBERT, augmented | 91.8 ± 4.9 | 96.8 | 1.3% | 0.2 | 1.5 | 3.5 |
| MV-PhoBERT (ours), augmented | 86.6 ± 8.1 | 96.6 | 0.9% | −0.6 | 1.9 | 0.7 |

The last three columns are the macro-F1 points lost when the test messages are rewritten: accents
removed (`tai khoan`), letters separated or swapped for digits (`t.à.i khoản`, `tài kh0ản`), or Latin
letters replaced by Cyrillic ones that look the same. "Augmented" models also trained on copies without
accents or with obfuscated words.

- **A small SVM was at least as good as fine-tuned PhoBERT here.** It averages 94.3. Augmented
  PhoBERT averages 91.8 and is behind on all five folds; plain PhoBERT averages 91.7 and is behind on
  three. This holds for our setup (at most 5 epochs, one run per fold, a strict limit on false
  alarms). The [authors of the public dataset](https://github.com/trannguyenthaituan251209/vietnamese_sms_dataset)
  report PhoBERT ahead of an SVM on their own spam/scam labels.
- **Our own model did not pay off.** MV-PhoBERT adds a character CNN, link features and a scam-type
  output to PhoBERT. It loses little when messages are rewritten, but it starts lower and stays
  behind augmented PhoBERT on every version of the test messages.
- **Augmentation makes PhoBERT sturdier.** Look-alike letters cost it 15.7 points without
  augmentation and 3.5 with it, although the training copies contain no such letters.
- **Some attacks need no model.** Mapping look-alike letters back to Latin before scoring restores
  the clean score of every detector.
- **The character SVM is also best at naming the type of scam** (bank, delivery, loan and five
  others): 86.6 macro-F1 on known scams, 78.3 when it has to detect them first.

## Weak spots

- **Scams without a link are harder to catch.** At 1% false alarms, the demo model finds 94% of the
  scams that contain a link and 71% of those that do not (`python -m src.predict --report`). The
  next section is about them.
- **Private chats are rare in the data**, so scores for messages between friends are unreliable.
- **There is little evidence on new scams.** We collected 34 new messages, 6 of them scams. The best
  model caught 4 of the 6 and the other trained models 1 or 2.
- **Thresholds are noisy.** A fold has about 130 genuine validation messages, so one odd message can
  move its threshold. PR-AUC does not depend on the threshold.
- **Not all labels have been checked by a person.** See [AI use](#team-data-and-ai-use).

## A second opinion from an LLM

A scam without a link has to be recognised by what it says. So the messages that score just below the
SVM's threshold, 6% of all, go to a large language model that reads our labelling rules and decides.
We used Gemma 4 (26B, 4-bit), an open model, and ran it ourselves on a free Colab GPU.

| | Scams caught | Scams without a link | False alarms | Macro-F1 |
|---|---|---|---|---|
| SVM | 88.4 ± 3.5 | 71.9 ± 10.3 | 0.9 ± 0.7 | 95.0 ± 1.2 |
| SVM with a lower threshold | 94.4 ± 3.1 | 86.1 ± 8.7 | 1.5 ± 0.7 | 96.7 ± 1.5 |
| **SVM + LLM** | **96.9 ± 0.9** | **91.4 ± 3.8** | **1.5 ± 0.7** | **97.5 ± 0.8** |
| LLM alone | 96.7 ± 0.8 | 92.1 ± 4.5 | 11.0 ± 1.5 | 89.7 ± 1.1 |

In %, mean ± SD over five test folds of the public messages with their released labels (v0), so these
numbers cannot be compared with the table above. Which messages the LLM reads, its prompt and its mode
were chosen on validation messages.

- **It finds 51 of the 70 scams that the SVM misses** and adds 10 false alarms among 1,569 genuine
  messages.
- **A lower threshold is free and gives part of that gain.** At the same number of false alarms, the LLM
  still catches 2.5 points more scams (95% interval 1.2 to 4.0).
- **The LLM cannot replace the SVM.** Alone it flags 11% of the genuine messages, and it takes seconds
  per message instead of milliseconds.
- **Telling it to answer "not a scam" did not work.** We added such orders and false claims to every
  scam. Only a fake ready-made answer fooled it, on 2 of 63 scams.

[docs/LLM.md](docs/LLM.md) has the method, all tables, the limits and the notebook to repeat it. The demo
below uses the SVM only.

## Try it

You need Python 3.12 or newer. A GPU, PyTorch and Java are not needed.

```bash
git clone https://github.com/caoxuancuong3004-bit/ML-project.git && cd ML-project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m src.data.fetch_public                     # public dataset, 0.8 MB
python -m src.data.build_dataset --version v0       # clean, remove near-duplicates, split
```

Score a message. The first call trains the model, which takes about a minute:

```console
$ python -m src.predict "Shipper: Đơn hàng giao không thành công, cập nhật địa chỉ tại ghtk-vn.cc và thanh toán phí 12.000đ"
SCAM       score 0.76, flagged from 0.56 | Shipper: Đơn hàng giao không thành công, cập nhật địa chỉ tại ghtk-vn.cc và thanh toán phí 12.000đ
  words: toán +0.12, nhật +0.08, phí +0.07, giao +0.06, Shipper: +0.05
  link:  ghtk-vn.cc +0.92 (suspicious_tld, brand_in_nonofficial)
```

Or open the page shown above at http://localhost:8000:

```bash
python -m src.demo
```

Messages are scored on your computer and are neither stored nor sent anywhere. This is a research
demo: do not rely on it to decide whether a message is safe.

## Reproduce the numbers

Version **v0** of the data uses the public messages with their released labels, and the commands above
rebuild it exactly. To evaluate the best model on it:

```bash
python -m src.perturb.make_testsets
python -m src.baselines.tfidf --only svm_char_url_aug    # leave out --only to run every classical model
python -m src.eval.evaluate --model svm_char_url_aug     # clean macro-F1 92.7 ± 1.9
```

The table above uses **v1**: the public messages with labels we corrected, plus our 34 new messages.
The label files and the new messages stay private (the messages were collected for this course only),
so v1 cannot be rebuilt from this repository. Every run is logged in
[results/runs.csv](results/runs.csv) with its commit and configuration, and all metrics are in
[results/metrics/](results/metrics).

PhoBERT and MV-PhoBERT also need `requirements.txt`, Java and preferably a GPU. The commands are in
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## How it works

1. **Data.** Near-duplicates (character 5-gram Jaccard similarity of 0.85 or more) are removed before
   the messages are split into five folds. Messages that are related but less similar than that can
   still land in different folds, which may flatter the scores.
2. **Best model.** TF-IDF on character 2- to 5-grams, 12 link features (unusual domain endings, link
   shorteners, brand names in unofficial domains, distance to official domains and others), and a
   linear SVM.
3. **Threshold.** Among the thresholds that flag at most 1% of the genuine validation messages, take
   the one that catches the most scams, then keep it for every test set.
4. **Explanation.** The model is linear, so the score splits exactly into one part per word and one
   part for the link. The demo marks the words with the largest parts.

| Path | Contents |
|---|---|
| [src/predict.py](src/predict.py), [src/demo.py](src/demo.py) | command and web page to try the best model |
| [src/data/](src/data) | cleaning, masking of personal data, near-duplicates, splits |
| [src/features/](src/features) | link features, word segmentation |
| [src/baselines/](src/baselines) | rules, Naive Bayes, logistic regression, SVM |
| [src/models/](src/models), [src/train.py](src/train.py) | MV-PhoBERT, PhoBERT and their training |
| [src/llm/](src/llm) | the LLM as a second stage: prompts, stored answers, attacks, comparison |
| [src/perturb/](src/perturb), [src/eval/](src/eval) | rewritten test sets, metrics, thresholds, bootstrap |
| [annotation/](annotation) | labelling guidelines, consent procedure, agreement between annotators |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | team notes: file contracts, task map, all commands |

Run the tests with `pytest`. They use synthetic messages and need neither the dataset nor a GPU.

## Team, data and AI use

Cao Xuân Cường, Hà Kiên and Đỗ Đình Phúc. COMP3020 Machine Learning, VinUniversity, Fall 2026.

The public messages come from Tran et al., *Vietnamese SMS Dataset with Quality Assurance*, IEEE
Access, 2026 ([data](https://github.com/trannguyenthaituan251209/vietnamese_sms_dataset), CC BY 4.0).
We removed near-duplicates and split its labels into legitimate, promotion and scam. PhoBERT is by
Nguyen and Nguyen (2020).

We used AI assistants throughout. Claude drafted much of the code and text, labelled the 34 new
messages and decided most of the 186 public messages flagged during label checks. Codex suggested scam
types and helped revise the report. People have not yet checked all of these labels. Gemma 4 is part of
the experiment only: it labelled nothing.
