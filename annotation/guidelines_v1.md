# Annotation guidelines v1

Task D04 · owner Phúc · used for the 100-message pilot (D09/E05). After the pilot, disagreements
are adjudicated (M08) and the changes go into `guidelines_v2.md` (D10).

Each message gets **one label** and, if the label is `scam`, **one scam type**.
Label from the text only (plus sender info if the sheet has it). Do not look up links.
Do not look at the other annotator's column.

## 1. Labels

Ask the questions in order and stop at the first **yes**.

| # | Question | If yes |
|---|---|---|
| 1 | Does the message try to get **money, credentials (password, OTP, card number), or personal data** by **deception**: a fake sender, a fake reason, a false promise or a threat? | `scam` |
| 2 | Does it advertise an **illegal service**: unlicensed loans ("vay nóng", "bốc họ"), gambling or betting, fake documents, sale of bank accounts or SIMs? | `scam` |
| 3 | Is it an **advertisement** from a **genuine** sender: a telecom package, a shop sale, a real brand's promotion, a `[QC]` tag? | `promo` |
| 4 | Anything else: OTPs, balance changes, bills, delivery updates, personal chat, genuine warnings | `legitimate` |

**Deception cues** (any one is enough, if it serves question 1):
- a link whose domain is not the brand's official domain (`vietcombank.vn-gll[.]top`), a shortener or an IP address;
- the sender claims to be a bank, police, tax office, court, courier or telecom, **and** asks you to click, call, pay or "xác minh";
- urgency or a threat: "tài khoản sẽ bị khóa", "trong 24h", "bị khởi tố";
- a prize or a refund you never asked for, which requires a fee or your card details first;
- asks you to contact a personal Zalo/Telegram or a mobile number instead of an official hotline.

**Not deception by itself:** a link, a hotline, the word "khuyến mãi", capital letters, no diacritics.
About half of all legitimate messages contain a link.

## 2. Scam types (only when the label is `scam`)

| Type | Use when the scam… | Typical cues |
|---|---|---|
| `bank` | impersonates a **bank or e-wallet** (Vietcombank, MoMo, ZaloPay, …) | "tài khoản bị khóa", "xác thực sinh trắc học", "cập nhật thông tin", fake login link |
| `delivery` | pretends to be a **courier or a parcel** and asks for a fee or data | "đơn hàng", "phí giao lại", "bưu kiện bị giữ", GHTK/VNPost/J&T |
| `telecom_gov` | impersonates a **telecom operator or a government body** | "khóa SIM", "chuẩn hóa thuê bao", "CCCD", "VNeID", "thuế", "công an", "tòa án", "BHXH" |
| `loan` | offers **loans** (illegal lending, "hỗ trợ vay", debt collection threats) | "vay nhanh", "giải ngân trong 5 phút", "không cần thế chấp", "nợ quá hạn" |
| `gambling` | advertises **betting, casino, lottery, "nổ hũ"** | "cá cược", "nạp đầu tặng 100%", "game bài", "xổ số" |
| `job` | offers **jobs or paid tasks** that require a deposit | "việc nhẹ lương cao", "CTV", "làm nhiệm vụ", "like video nhận tiền", "đơn ảo" |
| `prize` | announces a **prize, gift, or refund** that needs a fee or data | "trúng thưởng", "quà tri ân", "hoàn tiền", "nhận voucher" |
| `other` | none of the above (investment, romance, fake charity, account sales, …) | — |

Types with fewer than 30 examples in the final data are merged into `other` (decided after collection, not by the annotator).

## 3. Tie-break rules

1. **A real OTP, balance change or bill** from the official sender is `legitimate`, even if it says "không chia sẻ OTP".
2. **A genuine shop or telecom ad** is `promo`, even if pushy ("chỉ hôm nay"). Use `[QC]`/`[TB]` headers and official domains as evidence of a genuine sender.
3. **An ad for an illegal service** (unlicensed loan, gambling) is `scam`, with type `loan` or `gambling`, even if it looks like an ordinary ad.
4. **Two types fit:** choose the one the **call-to-action** serves. "Bank X: you won a prize, log in here" → the link steals bank credentials → `bank`. "Viettel: you won 10 million, pay a fee to receive it" → the money goes to the prize fee → `prize`.
5. **Impersonated sender + no request** (just information): not a scam unless there is a deceptive link or number.
6. **A genuine warning about scams** (from a bank, police or news) is `legitimate`, even when it quotes a scam text. When we collect the **quoted scam itself** from a warning page, label the quoted scam, not the warning.
7. **Truly unsure** after reading twice: pick your best guess and write `?` in the note column. Do not skip the message.

## 4. Examples (masked, links defanged)

| Text | Label | Type | Why |
|---|---|---|---|
| Tai khoan cua ban dang duoc dang nhap tren thiet bi khac. Vui long vao vietcombank.vn-gll[.]top de xac minh | scam | bank | look-alike domain + credential request |
| Ma OTP cua Quy khach la 259910, hieu luc [TIME]. Tuyet doi khong cung cap OTP cho nguoi khac | legitimate | — | real OTP (rule 1) |
| [QC] Tặng 20% giá trị thẻ nạp hôm nay [DATE]. Chi tiết LH 198 | promo | — | genuine telecom ad (rule 2) |
| Don hang cua ban bi giu do sai dia chi. Thanh toan phi giao lai [MONEY] tai ghtk-vn[.]xyz | scam | delivery | fake courier + fee |
| Thue bao cua ban se bi khoa 2 chieu do chua chuan hoa CCCD. Truy cap vneid-gov[.]cc | scam | telecom_gov | fake gov domain + threat |
| Ho tro vay [MONEY] giai ngan trong 5 phut, khong can the chap. Zalo [NUMBER] | scam | loan | illegal lending ad (rule 3) |
| Nap dau tang 100%, no hu cuc lon tai bet88vn[.]com | scam | gambling | gambling ad |
| Tuyen CTV lam nhiem vu like video, hoa hong 30%/don, lien he Telegram @… | scam | job | task scam |
| Chuc mung ban trung thuong xe SH. Nop phi [MONEY] de nhan qua | scam | prize | prize + fee |
| Canh bao: xuat hien tin nhan gia mao ngan hang yeu cau cap nhat sinh trac hoc | legitimate | — | genuine warning (rule 6) |

## 5. Sheet columns

Each annotator fills **their own copy** of `annotation/templates/label_sheet.csv`:

`id, text, label, scam_type, note`

- `label`: exactly `legitimate`, `promo` or `scam`.
- `scam_type`: empty unless `label == scam`; then exactly one of the eight type names.
- `note`: optional; write `?` when unsure.
