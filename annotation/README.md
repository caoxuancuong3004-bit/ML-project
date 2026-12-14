# annotation/

In git: guidelines, consent procedure, templates, `kappa.py`.
**Not in git** (`*.csv`, keep them on the restricted Drive): `pilot_A.csv`, `pilot_B.csv`,
`pilot_labels.csv`, `pilot_disagreements.csv`, `new_labels.csv`, `adjudication.csv`,
`new_labels_final.csv`, `public_types_sheet.csv`, `public_types_final.csv`.

| File | Task | What |
|---|---|---|
| `consent.md` | D03 | consent, masking and retention rules + Vietnamese volunteer text |
| `guidelines_v1.md` | D04 | 3 labels, 8 scam types, tie-break rules, examples |
| `templates/collection_sheet.csv` | D03 | header for `data/raw/new_messages.csv` (ids `NEW-00001`, never reused) |
| `templates/label_sheet.csv` | D04 | header for each annotator's own sheet |
| `kappa.py` | D10, D13 | κ before adjudication; consolidation after it |

## Workflow

```bash
# 1. pilot sheets (50 PUB + 50 NEW): writes data/raw/pilot_100.csv, annotation/pilot_A.csv, pilot_B.csv
python -m src.data.make_pilot
# 2. Phúc fills pilot_A.csv, Kiên fills pilot_B.csv, independently
# 3. κ BEFORE adjudication -> pilot_labels.csv, pilot_disagreements.csv, results/tables/kappa_pilot.json
python -m annotation.kappa kappa --a annotation/pilot_A.csv --b annotation/pilot_B.csv --name pilot
# 4. Cường fills adj_label / adj_type / adj_reason in the disagreements file -> adjudication.csv
# 5. after the NEW batch: same κ step with --name new, then final labels
python -m annotation.kappa consolidate --labels annotation/new_labels.csv \
    --adjudication annotation/adjudication.csv --out annotation/new_labels_final.csv
```

Rules: annotators never look at the other sheet. κ is computed **before** adjudication.
Type κ only counts messages that both annotators labeled `scam`.

## Scam types for the public scams (public re-check)

The public dataset only says scam / not scam, so the 604 public scams in v0 have no type and the
type head cannot train on them. A keyword script pre-fills a suggestion; people decide.

```bash
# 1. suggestions -> annotation/public_types_sheet.csv (scam_type pre-filled, checked empty)
python -m src.data.suggest_types
# 2. review: read each text, fix scam_type if wrong (guidelines_v1 §2-3), write x in `checked`,
#    `?` in `note` if unsure. Sorted by suggested type; do `low` / `none` confidence rows carefully.
# 3. save the reviewed sheet as annotation/public_types_final.csv, then rebuild
python -m src.data.build_dataset --version v0.1
```

- Only rows with `checked` are used; an unchecked row stays untyped. A checked row with a type
  that is not one of the 8 names stops the build.
- The suggestion is not a label. Do not accept a row without reading the text.
- Typed scams change the stratification, so the folds of a typed build differ from v0's.
- Types with fewer than 30 examples in the final data are merged into `other` later (guidelines).
