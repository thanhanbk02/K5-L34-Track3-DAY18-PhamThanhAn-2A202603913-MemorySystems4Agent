# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Thanh An
- MSSV: 2A202603913
- Repo hiện tại: <https://github.com/thanhanbk02/K5-L3B-Track3-Day18-PhamThanhAn-2A202603913-MemorySystems4Agent>
- Python: 3.14.7; Windows 10 64-bit; dùng môi trường `.venv`.
- Lệnh kiểm tra: `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py lab/tests/autograder -q`, `python lab/tools/test_lab.py lab/tests/student -q`, `python lab/src/benchmark.py`.
- Commit nền trước các thay đổi CP5: `979221434bf4cfbcc52eacadd0a9c1302d0a93f8`. Các thay đổi CP5 và log của báo cáo này đang ở working tree; cần commit chúng trước khi nộp để log và báo cáo gắn với đúng commit cuối.

## Thiết kế CP1–CP3

### Ba lớp memory

1. **Lịch sử thread / recent messages:** Baseline giữ message trong RAM theo thread, còn Advanced giữ các message gần nhất trong `CompactMemoryManager`. Nội dung thread không được dùng lẫn giữa các user.
2. **Summary:** Khi phần context vượt ngưỡng, message cũ được thay bằng summary; các message gần nhất vẫn được giữ nguyên. Summary mang theo summary trước đó và fact ổn định để tránh quên khi compact nhiều lần.
3. **Persistent profile:** Advanced đọc/ghi `User.md` riêng cho từng user dưới thư mục profiles. Hồ sơ vẫn dùng được khi tạo instance mới hoặc hỏi trong thread mới.

### Lưu fact và an toàn

`estimate_tokens` dùng cùng một xấp xỉ xác định cho cả hai agent: chuỗi trắng cho 0, còn lại là `ceil(số ký tự sau strip / 4)`. Đây là con số để so sánh tương đối, không phải phép đo tokenizer thật hay chi phí API.

`UserProfileStore` ánh xạ user ID sang thư mục được mã hóa hex và file `User.md`; như vậy dấu phân cách đường dẫn trong ID không thể thoát khỏi root và hai ID khác nhau không bị gộp vì slug trùng. CRUD đọc/ghi UTF-8, edit thay một lần và báo kích thước byte.

`extract_profile_updates` dùng chuẩn hóa, tách câu và các heuristic cho tên, nơi ở, nghề, style, sở thích, đồ ăn/uống và thú cưng. Câu hỏi không được lưu như fact; câu đùa và nơi chỉ đi họp bị bỏ qua; correction mới cập nhật giá trị hiện tại thay vì giữ đồng thời giá trị cũ. Đây là heuristic theo mẫu câu, không phải bộ hiểu ngôn ngữ tổng quát.

Advanced đặt namespace bộ nhớ thread theo cặp user/thread; vì thế hai người dùng cùng một `thread_id` vẫn có context riêng. Prompt load tính profile, summary và message hiện tại trong context đúng một lần. Baseline không ghi hồ sơ.

## Benchmark CP4

Log đầy đủ: `lab/results/benchmark.txt`. Hai suite và hai agent nhận cùng input tương ứng; mỗi recall xảy ra ngay sau conversation trong thread riêng; state tạm mới được dùng cho từng suite/agent. Các counter bao gồm training lẫn recall.

### Standard — 10 conversations, 101 training turns, 14 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3,228 | 16,450 | 0.000 | 0.000 | 0 | 0 |
| Advanced | 3,630 | 25,643 | 0.929 | 4.643 | 523 | 0 |

### Long-Context Stress — 1 conversation, 16 training turns, 3 recall questions

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2,796 | 23,145 | 0.000 | 0.000 | 0 | 0 |
| Advanced | 2,791 | 9,813 | 1.000 | 5.000 | 457 | 17 |

Recall chấm theo từng câu: tất cả expected strings xuất hiện thì 1; một phần thì 0.5; không có thì 0; expected rỗng thì 0. Chuỗi được chuẩn hóa Unicode NFC và `casefold()` trước khi so khớp.

Quality là heuristic `5 × (số expected strings khớp / tổng expected strings)` cho mỗi câu recall, rồi lấy trung bình. Nó chỉ đo độ phủ chuỗi: không phát hiện fact mâu thuẫn, sai nghĩa, câu trả lời kém tự nhiên hoặc lỗi tóm tắt. Do đó không nên xem quality như đánh giá ngữ nghĩa của model thật.

Agent tokens cộng token user và assistant một lần; prompt tokens cộng context được xử lý ở từng lượt, gồm profile/summary/history và input hiện tại một lần; cả hai đều tính các lượt recall. Memory growth là tổng byte profile sau trừ trước; Baseline bằng 0. Compactions cộng mọi thread trong suite.

Kết quả cho thấy Standard có prompt lớn hơn ở Advanced (25,643 so với 16,450) vì hồ sơ được đưa vào context; đổi lại recall là 0.929 so với 0. Ở Stress, compact Advanced xử lý prompt ít hơn Baseline (9,813 so với 23,145), đạt recall 1.000 và compact 17 lần. Memory profile tăng 457 byte. Đây là trade-off của cấu hình và estimator hiện tại, không phải đảm bảo chung cho mọi hội thoại.

Benchmark được chạy hai lần từ state tạm sạch và cho output giống nhau. Số liệu ở trên được lấy từ log được chương trình ghi ra, không nhập tay làm kết quả giả.

## Kiểm chứng CP5 và lỗi đã xử lý

Bốn test cá nhân trong `lab/tests/student/test_agents.py` kiểm tra:

1. Tạo/đọc/sửa profile, chỉ thay một lần, cách ly user và kích thước byte.
2. Trigger compact nhiều lần, giữ fact đã có và giữ nguyên hai message gần đây; thread khác độc lập.
3. Baseline nhớ trong thread nhưng quên ở thread mới; Advanced recall sau khi restart, xử lý correction/nhiễu và giữ hồ sơ từng user riêng.
4. So sánh prompt load trên thread dài, đồng thời xác nhận Advanced compact và vẫn đếm token.

Một lỗi phát hiện khi tích hợp summary là chuẩn hóa cả summary thành một dòng làm mất ranh giới các bản ghi `[fact]`/`[note]` khi compact lần tiếp theo. Đã sửa để đọc từng dòng summary gốc trước khi chuẩn hóa nội dung từng dòng; test compact lặp lại xác nhận fact cũ còn trong summary. Log cuối của autograder và test cá nhân được lưu tại `lab/results/pytest-core.txt` và `lab/results/pytest-student.txt`.

## Bonus và tự đánh giá

- Bonus B1–B3: không thực hiện; không dùng live provider.
- Tự chấm sơ bộ theo checklist code/test/report: **phần bắt buộc 100/100; bonus 0/10**. Đây là tự đánh giá, không phải điểm TA; kết quả cuối phụ thuộc việc TA tái hiện và đọc code/báo cáo.
- Giới hạn còn lại: offline responder, fact extractor, summary và quality đều heuristic; test benchmark so khớp chuỗi có thể chấp nhận câu chứa cả giá trị cũ lẫn mới nếu test correction không kiểm tra negative match.

## AI, tài liệu tham khảo và khó khăn

- Công cụ AI: OpenCode coding assistant; hỗ trợ giải thích checkpoint, triển khai/gỡ lỗi code, thiết kế test và rà soát báo cáo. Tôi đã chạy lại checker, autograder, student tests và benchmark cục bộ; cần tự đọc code và có thể giải thích các quyết định trước khi nộp.
- Tài liệu: `README.md`, `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, `docs/RULES.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md` và các assertion trong `lab/tests/autograder/test_lab.py`.
- Khó khăn chính là giữ summary/fact qua nhiều lần compact mà vẫn giảm prompt load, và phân biệt nơi ở/nghề hiện tại với câu nói gây nhiễu. Các trường hợp này được kiểm tra bằng test correction, isolation và stress benchmark.
