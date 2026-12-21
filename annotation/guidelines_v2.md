# Annotation guidelines v2

Task D10 · owner Phúc · drafted after the 50-message pilot; final after Cường's adjudication of the 8
pilot disagreements (2026-12-21), which also settled the three open rules. The section "Changes from v1" at the end lists every change and the pilot
message that prompted it.

Pilot behind this version: 50 public positives, annotator A = Phúc, annotator B = Claude standing
in for Kiên (Kiên had not labeled yet). Label κ 0.66 (target 0.70), type κ 0.88 on the 42
messages both called `scam`, 8 disagreements (4 label, 4 type).

Each message gets **one label** and, if the label is `scam`, **one scam type**.
Label from the text only (plus sender info if the sheet has it). Do not look up links.
Do not look at the other annotator's column.

## 1. Labels

Ask the questions in order and stop at the first **yes**.

| # | Question | If yes |
|---|---|---|
| 1 | Does the message try to get **money, credentials (password, OTP, card number), or personal data** by **deception**: a fake sender, a fake reason, a false promise (miracle cures, guaranteed profit, "risk insured 100%") or a threat? | `scam` |
| 2 | Does it advertise an **illegal service**: unlicensed loans ("vay nóng", "bốc họ"), gambling or betting, fake documents, sale or rental of bank accounts or SIMs, **sex services or pornographic content**? | `scam` |
| 3 | Is it an **advertisement** (it sells or promotes a product, service, course or event) and **none of the deception cues below apply**? | `promo` |
| 4 | Anything else: OTPs, balance changes, bills, delivery updates, personal chat, genuine warnings | `legitimate` |

**Question 3 does not require proof that the sender is genuine.** `[QC]`/`[TB]` headers and official
domains are evidence of a genuine sender, but an unknown sender with no deception cue is still
`promo`, not `legitimate`. Use `legitimate` for an ad only when it is part of a service message
(e.g. a bill that ends with one line about a new package).

**Deception cues** (any one is enough, if it serves question 1):
- a link whose domain is not the brand's official domain (`vietcombank.vn-gll[.]top`) or an IP address;
- a **link shortener**, but only when the message also claims to be a bank, police, tax office,
  court, courier, telecom or utility: there the shortener hides where the link goes. In an ordinary
  ad a shortener alone is not a cue (`bit[.]ly/...` for a course, `lzd[.]co/...` from Lazada);
- the sender claims to be a bank, police, tax office, court, courier, telecom or utility, **and** asks
  you to click, call, pay or "xác minh";
- urgency or a threat: "tài khoản sẽ bị khóa", "trong 24h", "bị khởi tố", "tạm ngừng cấp điện";
- a prize or a refund you never asked for, which requires a fee or your card details first;
- asks you to contact a personal Zalo/Telegram or a mobile number instead of an official hotline;
- **deliberate obfuscation**: random characters inserted into the words, or a domain, `zalo.me`
  link or handle hidden inside noise (`...Vzrm.anhcq[.]me>TéamTàám...`). Genuine senders never
  write like this. See tie-break 9.

**Not deception by itself:** a link, a hotline, the word "khuyến mãi", capital letters, no
diacritics, teen spelling ("k", "nk", "4" for "a"). About half of all legitimate messages contain a
link.

## 2. Scam types (only when the label is `scam`)

| Type | Use when the scam… | Typical cues |
|---|---|---|
| `bank` | impersonates a **bank, e-wallet, securities firm or other financial company** to take a login, OTP, card or account (Vietcombank, MoMo, ZaloPay, TCBS, …) | "tài khoản bị khóa", "xác thực sinh trắc học", "cập nhật thông tin", "trái phiếu", "chứng khoán", fake login link |
| `delivery` | pretends to be a **courier or a parcel** and asks for a fee or data | "đơn hàng", "phí giao lại", "bưu kiện bị giữ", GHTK/VNPost/J&T |
| `telecom_gov` | impersonates a **telecom operator, a government body or a public utility** | "khóa SIM", "chuẩn hóa thuê bao", "CCCD", "VNeID", "thuế", "công an", "tòa án", "BHXH", "CIC", "điện lực", "cắt điện/nước" |
| `loan` | offers **loans** (illegal lending, "hỗ trợ vay", debt collection threats) | "vay nhanh", "giải ngân trong 5 phút", "không cần thế chấp", "nợ quá hạn" |
| `gambling` | advertises **betting, casino, lottery, "nổ hũ"**, including its sign-up gifts | "cá cược", "nạp đầu tặng 100%", "game bài", "xổ số", "code tân thủ", "hoàn tiền cược", obfuscated "lộc/lì xì/tặng" spam with a hidden link |
| `job` | offers **jobs or paid tasks** that require a deposit | "việc nhẹ lương cao", "CTV", "làm nhiệm vụ", "like video nhận tiền", "đơn ảo" |
| `prize` | says you **already won** a prize, gift or refund and asks for a **fee or data** to receive it | "trúng thưởng", "quà tri ân", "hoàn tiền/hoàn thuế + phí", "nhận voucher" |
| `other` | none of the above | investment, real-estate deposits, romance or sex lures, fake charity, account sales or rental, fake documents, fake medicine, "chuyển nhầm tiền" |

**Organization not in the table:** pick the type whose call-to-action matches before using `other`.
A login/OTP link for a financial account → `bank`; a threat to cut a service, or a legal or tax
threat → `telecom_gov`. Use `other` only when no type's cues fit.

Types with fewer than 30 examples in the final data are merged into `other` (decided after
collection, not by the annotator).

## 3. Tie-break rules

1. **A real OTP, balance change or bill** from the official sender is `legitimate`, even if it says "không chia sẻ OTP".
2. **A genuine shop or telecom ad** is `promo`, even if pushy ("chỉ hôm nay"). Use `[QC]`/`[TB]` headers and official domains as evidence of a genuine sender. A `[QC]` ad from a **licensed** lender with an opt-out line ("Tu choi quang cao ... soan TC") is `promo`; rule 3 is for unlicensed lending.
3. **An ad for an illegal service** (unlicensed loan, gambling, sex services) is `scam`, with type `loan`, `gambling` or `other`, even if it looks like an ordinary ad.
4. **Two types fit:** choose the one the **call-to-action** serves. "Bank X: you won a prize, log in here" → the link steals bank credentials → `bank`. "Viettel: you won 10 million, pay a fee to receive it" → the money goes to the prize fee → `prize`.
5. **Impersonated sender + no request** (just information): not a scam unless there is a deceptive link or number. A hotline number on its own is not deceptive.
6. **A genuine warning about scams** (from a bank, police or news) is `legitimate`, even when it quotes a scam text. When we collect the **quoted scam itself** from a warning page, label the quoted scam, not the warning.
7. **Truly unsure** after reading twice: pick your best guess and write `?` in the note column. Do not skip the message.
8. **Gift wording: `prize` or `gambling`?** `prize` needs both "you have won/received" **and** a fee or data request. A gift code, "lì xì", welcome bonus or refund of bets on a site you must register or deposit on is `gambling`.
9. **Obfuscated text.** If you can read a hidden domain, handle or number, or bait words (nạp, tặng, quà, lộc, lì xì, thưởng, nổ hũ, 88), label `scam`: the obfuscation is the deception cue. Type: `gambling` unless the readable words clearly point to another type. If **nothing** can be read (no word, link, handle or number), write `unreadable` in the note: the message is **dropped from the dataset**, because its label cannot be judged from the text. Fill `legitimate` in the label column only to keep the sheet valid; that value is not used.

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
| **New in v2, from the pilot** | | | |
| r4t nk0 c4m gi4c ng0n tay Cu4 ah Vu0t ve nke tr3n ck4n e t3le: [HANDLE] | scam | other | sex lure to a personal Telegram (question 2) |
| Kíng gui Phu Huynh thong tin kiem tra tieng Anh ... cua con: Link https://bit[.]ly/[…] | promo | — | an ad; unknown sender and a shortener are not deception (question 3) |
| [Techcom_Securities] Cảnh báo bảo mật: Phát hiện yêu cầu thay đổi điều khoản thụ hưởng trên hợp đồng sở hữu trái phiếu ... vào chặn ngay: tcb.kiemtra-traiphieu[.]cc | scam | bank | fake login for a securities account |
| Điện lực thông báo: hóa đơn tiền điện kỳ này của quý khách quá hạn, sẽ tạm ngừng cấp điện trong hôm nay. Vui lòng liên hệ [NUMBER] để thanh toán. | scam | telecom_gov | utility + cut-off threat + pay by phone |
| zqnFTD^TCNhậzpMăãQuăàTặqg^gfVzrm.anhcq[.]me>TéamTàámNggan>…TàăiLlộcZôBijên… | scam | gambling | obfuscated gift code + hidden domain, no fee (rules 8, 9) |
| oPmNdBatNgOf,PBitSH.lqbiyw[.]de:;Lj;xjTamchujcCu"cda:jjyRtPv | scam | gambling | domain hidden in noise (rule 9) |
| DuAZjMSxLQeePthAORHkYoatRI.>. >.>751!!325<-<-<-gdGbGCChLQaKBQrhhmoHaHp | *(dropped)* | — | nothing readable; note `unreadable` (rule 9) |
| [QC]QK du dieu kien vay tieu dung den [MONEY] VND ... tu EASY CREDIT (EVN Finance) ... Tu choi quang cao ... soan TC ... | promo | — | licensed lender, `[QC]` + opt-out (rule 2) |
| Yeu cau ho tro nho thu cua Quy khach voi so tien [MONEY] ... co ket qua thu hoi khong thanh cong. TH can them thong tin Quy khach vui long LH [NUMBER] | legitimate | — | information only, hotline only (rule 5) |
| Xin lỗi, tôi vừa chuyển nhầm [MONEY] vào tài khoản của bạn. Mong bạn hoàn lại vào STK [NUMBER] | scam | other | fake reason to get money |

## 5. Sheet columns

Each annotator fills **their own copy** of `annotation/templates/label_sheet.csv`:

`id, text, label, scam_type, note`

- `label`: exactly `legitimate`, `promo` or `scam`.
- `scam_type`: empty unless `label == scam`; then exactly one of the eight type names.
- `note`: optional; write `?` when unsure, `unreadable` for tie-break 9.

## Changes from v1

| # | Where | Change | Pilot messages (A vs B) |
|---|---|---|---|
| 1 | §1 question 2, §3 rule 3 | Sex services and pornographic content added to illegal services → `scam`/`other`. v1's question 1 needs a money/data request, and its question 2 list stopped at loans, gambling, documents, accounts; so a sex lure fell to "anything else". | PUB-02279 (legitimate vs scam/other) |
| 2 | §1 question 3 | Question 3 now asks "is it an ad with no deception cue", and says an unknown sender is not evidence of a fake. v1's "advertisement from a **genuine** sender" gave no answer for an ad whose sender cannot be checked. | PUB-02420 (legitimate vs promo) |
| 3 | §1 deception cues | A shortener counts only when the message claims to be a bank, authority, courier, telecom or utility. v1 listed "a shortener" as a cue with no condition. | PUB-02420; PUB-02209 (agreed promo, both `?`) |
| 4 | §1 deception cues, §3 rule 9 | Deliberate obfuscation is a deception cue; a rule says what to do when a hidden domain or bait word can be read, and drops the message when nothing can. v1's "Label from the text only", "Not deception by itself: … capital letters, no diacritics" and question 4 "Anything else" sent unreadable spam to `legitimate` for one annotator. | PUB-02306, PUB-02283 (legitimate vs scam/gambling); PUB-02988 (agreed legitimate, both `?`) |
| 5 | §2 `gambling`, `prize`, §3 rule 8 | `prize` needs "you have won" plus a fee or data; sign-up gifts, lì xì and bet refunds from betting sites are `gambling`. v1's cues overlapped: "quà tri ân", "nhận voucher" under prize and "nạp đầu tặng 100%" under gambling, and rule 4 cannot help when the call-to-action is unreadable. | PUB-02301 (prize vs gambling), PUB-02320 (other vs gambling) |
| 6 | §2 `bank` | `bank` covers securities firms and other financial companies. v1 said only "a bank or e-wallet". | PUB-02583 (other vs bank) |
| 7 | §2 `telecom_gov` | `telecom_gov` covers public utilities and CIC. v1 said only "a telecom operator or a government body". | PUB-02807 (other vs telecom_gov); PUB-02682 (agreed, both `?`) |
| 8 | §2 | New rule for organizations missing from the table: match the call-to-action before using `other`. | PUB-02583, PUB-02807 |
| 9 | §1 question 1, §2 `other` | "False promise" now names miracle cures and guaranteed profit; `other` lists fake medicine, real estate, sex lures, "chuyển nhầm tiền". | PUB-02571, PUB-02591, PUB-02756 (agreed, examples only) |
| 10 | §3 rule 2 | A `[QC]` ad from a licensed lender with an opt-out line is `promo`; v1's rules 2 and 3 both seemed to apply. | PUB-02951 (agreed promo) |
| 11 | §3 rule 5 | A hotline number on its own is not a deceptive number. | PUB-02662 (agreed legitimate, both `?`) |
| 12 | §4 | Ten examples from the pilot added. | — |
| 13 | §5 | Note value `unreadable` added. | — |

**Settled at adjudication** (decided by Cường, 2026-12-21, from suggestions drafted by Claude):
- Obfuscated gift spam defaults to `gambling` (rules 8, 9). In v0, the messages of this form that can
  be read are mostly betting-site ads (first-deposit bonuses, refunds of lost bets).
- Fully unreadable messages are dropped, not labeled (rule 9). The report gives the number dropped.
- Securities firms stay in `bank` and utilities in `telecom_gov` (§2).

Type κ was 0.88, above 0.6, so no types need merging on this pilot.
