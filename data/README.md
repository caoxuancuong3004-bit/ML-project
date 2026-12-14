# data/

Everything here except this README, `resources/` and the empty `.gitkeep` placeholders is **git-ignored**. Data and annotation
CSVs live in the team's **restricted Google Drive** folder. Never commit raw messages, PII,
screenshots or consent records.

| Folder | Contents | Producer |
|---|---|---|
| `raw/` | `sources.csv`, `public_*.csv`, `collection_sheet.csv`, `pilot_100.csv`, `new_messages.csv` (masked only) | Phúc |
| `interim/` | merged + normalized records | Phúc |
| `processed/messages.jsonl` | **the** dataset (schema: `src/common/schema.py`) | Phúc |
| `splits/` | `cv5.json`, `cross_source.json` (frozen) | Phúc |
| `testsets/` | `clean / nodiac / obf / homoglyph / homoglyph_mapped .jsonl` (frozen, seed 2026) | Kiên |
| `resources/` | allow-lists, shorteners, TLDs, keywords (in git) | Cường, Kiên |

To get the data locally or on Colab, copy the Drive folder into `data/` so the paths above match.

## Building a dataset version (Phúc, D05–D07, D13)

```bash
# put public_tran2026.csv (and later new_messages.csv) in data/raw/, then:
python -m src.data.build_dataset --version v0   # v0 = PUB only; v1 adds NEW + final labels
python -m src.data.stats                        # Table 1 -> results/tables/dataset_stats.tex
```

`build_dataset` runs merge → near-dedup (char 5-gram Jaccard ≥ 0.85) → 5-fold CV splits
(+ cross-source when NEW exists) → leak checks, and writes `processed/messages.jsonl`,
`splits/cv5.json`, `splits/cross_source.json`, `interim/merged.jsonl` and
`interim/dedup_conflicts.jsonl` (clusters whose members disagree on the label, for adjudication).
It is deterministic: rebuilding gives byte-identical files.

**v0 (2026-12-10):** 2,991 public messages → 2,173 after near-dedup
(1,406 legitimate, 163 promo, 604 scam; the D3 paper reports 2,172 / 604 scam / 163 promo).
Scams have `scam_type: null` until the public re-check. 3 clusters had conflicting labels.
To mask NEW messages before they go into the sheet: `python -m src.data.mask_pii --help`.

## Checking the NEW collection sheet (Phúc, D11)

Download the Drive sheet `collection/new_messages` as CSV to `data/raw/new_messages.csv`, then:

```bash
python -m src.data.check_new      # errors, warnings, and usable rows per source vs the plan of 300
```

- **Errors** (exit code 1): bad or repeated id, empty text, unknown `sub_source`, PII that
  `mask_pii` would still mask, live links, a volunteer row without `consent_id`, a published-page
  row without `source_url`, and a public message sent again with other numbers: another OTP,
  date or amount, or masked another way (Tran et al. masked `5 phut`, `48h` and short codes such as
  `9345`; `mask_pii` does not). Such a row scores below 0.85 as it is (an OTP from PUB-01294 with
  another code: 0.77), so the build keeps it. The checker compares `skeleton()`s, with every number,
  its unit and every tag as `#`.
- **Warnings:** not yet checked by hand, screenshot not deleted, missing fields, and
  near-duplicates. A row with Jaccard ≥ 0.85 to a public message is dropped by the build and does
  not count. A row with 0.70–0.85 is flagged as well: a public message re-typed from a screenshot
  lands there (PUB-02239 re-typed with one typo fixed scored 0.82), the build keeps it, and it would
  leak into the cross-source test set. Older warning pages and news screenshots are where Tran et
  al. collected from, so check those rows first. Two NEW rows that differ only in their numbers
  count once.
- `src.data.check_new.prepare(text)` is the first pass for a new transcription: normalize,
  `mask_pii`, then `defang` (`https://abc.vn` → `hxxps://abc[.]vn`; `merge` refangs it back).
