# Consent and privacy procedure

Task D03 · owner Phúc. This fills the "consent procedure: –" gap in D3 §3.2.

## 1. Sources and who consents

| Sub-source | Consent needed | How |
|---|---|---|
| `phone_own` (our own phones) | the team member who owns the phone | the member collects their own messages |
| `phone_volunteer` | each volunteer | the form text in §5, answered **yes** before they send anything |
| `antifraud_page`, `bank_warning`, `gov_warning`, `news`, `community` | none: the text was already published as a warning | we record the page URL and date in `sources.csv`; we transcribe only the scam text, not the page |

## 2. What we collect

- Only the **text** of SMS or chat messages that the volunteer **chooses** to forward. Never their whole inbox.
- The sender type (bank, telecom, shortcode, personal number, unknown), the channel (SMS, Zalo, Messenger, other) and the date received.
- No contacts, no phone numbers of the volunteer, no screenshots kept after transcription.

## 3. Masking (before the text enters the shared sheet)

1. The volunteer may mask the text themselves; otherwise the collector masks it **the same day**.
2. Replace PII with the same tags as the public data: `[NAME]`, `[NUMBER]` (phone, account, ID card, order numbers), `[MONEY]`, `[DATE]`, `[TIME]`, `[POINT]`. Run `python -m src.data.mask_pii` as a first pass, then **check every message by hand**, mainly for names and addresses.
3. **Keep URLs and sender brand names** (they are the evidence), but **defang** links: `abc.vn` → `abc[.]vn`, `https` → `hxxps`.
4. Short service codes (191, 888, 9029) and OTPs that are not linked to a person may stay.

## 4. Storage, use and retention

- Raw screenshots stay on the collector's device or in the restricted Drive folder `raw_screens/`, and are **deleted right after transcription**.
- **AI transcription.** Screenshots may be transcribed with Claude, Anthropic's AI assistant: it
  types the text, masks it (`mask_pii`), defangs links and prepares the sheet rows; a person still
  checks every row by hand. Screenshots from our own phones and from published pages need no extra
  consent. A volunteer's screenshots go to Claude **only if they ticked the second box in §5**
  (record it as `ai_ok` = yes in `consent_log`); otherwise the collector types them by hand.
  Before sending, crop out what is not needed (the volunteer's own name and number, other chats).
  Do volunteer batches in a separate Claude session and delete that session once the rows are in
  the sheet, so no copy of a screenshot stays in the chat history. Anyone who agreed under the
  earlier text (one box only) must see this version before their screenshots go to Claude.
- Consent answers are stored in a restricted Drive folder, **never in git**.
- Only masked text goes into `data/raw/new_messages.csv` (Drive). Git holds code and documents only.
- Use is limited to this course project (COMP3020, VinUni, Fall 2026). Any public release of the data would need a new decision by the team and the instructors.
- The data is deleted at the end of the project unless the team decides to release it under the rules above.

## 5. Volunteer consent text (Vietnamese)

> **Đóng góp tin nhắn cho nghiên cứu phát hiện tin nhắn lừa đảo**
>
> Nhóm sinh viên môn Học máy (COMP3020, VinUni) đang xây dựng bộ dữ liệu tin nhắn tiếng Việt để
> nghiên cứu cách phát hiện tin nhắn lừa đảo. Nếu đồng ý, bạn chỉ gửi những tin nhắn **bạn tự
> chọn** (tin lừa đảo, quảng cáo hoặc tin thông thường).
>
> - Chúng tôi **xóa mọi thông tin cá nhân** (tên, số điện thoại, số tài khoản, số CCCD, địa chỉ)
>   trước khi lưu. Ảnh chụp màn hình sẽ bị xóa ngay sau khi chép lại nội dung.
> - Dữ liệu chỉ dùng cho môn học này và được lưu trong thư mục giới hạn quyền truy cập.
> - Để chép lại nội dung và che thông tin cá nhân, nhóm có thể dùng **Claude**, trợ lý trí tuệ
>   nhân tạo (AI) của công ty Anthropic (Mỹ). Khi đó, ảnh chụp màn hình bạn gửi sẽ được tải lên
>   dịch vụ này để xử lý, theo chính sách dữ liệu của Anthropic (anthropic.com/legal/privacy).
>   Sau khi chép xong, nhóm xóa ảnh và phiên làm việc có chứa ảnh. Bạn vẫn có thể tham gia mà
>   không đồng ý việc này: khi đó nhóm sẽ tự chép tay tin nhắn của bạn.
> - Việc tham gia là **tự nguyện**. Bạn có thể **rút lại** bất cứ lúc nào bằng cách nhắn cho
>   [người thu thập]; chúng tôi sẽ xóa các tin nhắn của bạn khỏi bộ dữ liệu.
>
> ☐ Tôi đồng ý cho nhóm sử dụng các tin nhắn tôi gửi theo các điều kiện trên.
>
> ☐ Tôi đồng ý cho nhóm dùng Claude (trợ lý AI) để chép lại ảnh chụp màn hình tôi gửi.
> *(không bắt buộc)*
>
> Họ tên / biệt danh: ____  Ngày: ____

## 6. Withdrawal

Each volunteer gets a `consent_id` (e.g. `V07`). Every message they send carries that id in the
collection sheet. To withdraw, the collector deletes all rows with that `consent_id` from the Drive
sheet and from the next dataset version, and notes the withdrawal (id and date only) in the consent folder.

## 7. Checklist before a message enters the sheet

- [ ] consent recorded (volunteers) or source URL recorded (published warnings)
- [ ] volunteer screenshots went to Claude only if their `ai_ok` is yes (§4)
- [ ] PII masked and checked by hand
- [ ] URLs defanged
- [ ] `sub_source`, `channel`, `date_received` filled in
- [ ] screenshot deleted
- [ ] `python -m src.data.check_new` shows no error for the row (see data/README.md)
