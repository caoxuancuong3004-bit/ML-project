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
