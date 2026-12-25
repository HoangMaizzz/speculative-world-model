# Học sẵn trên cả toán và code rồi khóa: chốt trước khi chạy (25/12/2026)

**Câu hỏi.** Phiên 1 và 2 chỉ so học trực tuyến với trọng số khóa học từ toán. Nếu trọng số học sẵn trên cả hai miền đã đủ tốt thì học trực tuyến không phải là bắt buộc.

**Dữ liệu.** Log nháp cố định 16 token có sẵn, đếm lượt Q chính xác. Tập học: 100 câu toán dev (`drafter_swap_100`) và 100 câu code của bộ Main **không** nằm trong luồng đổi miền (mỗi bộ dữ liệu bỏ 50 câu đầu),
trộn một lần bằng seed 0. Tập chấm: luồng đổi miền của test 3, 200 câu, 10 thứ tự (seed 1–10). Hai tập không trùng câu nào. Không dùng bộ holdout ở bất kỳ bước nào.

**Hai cách đặt kho.** (a) Hai kho riêng như test 3; (b) một kho gộp toán và code, như test 6 sẽ dùng. Trọng số học và chấm trong cùng cách đặt kho.

**Cấu hình, W = 64, không luật dừng:** cố định; học liên tục từ trọng số khởi tạo; khóa sau 50 câu; học sẵn trên toán dev rồi khóa; **học sẵn hỗn hợp rồi khóa**; học sẵn hỗn hợp rồi học tiếp.

**Chấm.** Phần trăm lượt Q bớt trên cả 200 câu, trung bình theo câu qua 10 thứ tự, bootstrap theo câu 10.000 lần, phân tầng theo bộ dữ liệu, seed 20261224; kèm số thứ tự cùng chiều.

**Dự đoán P126 (cách đặt kho b):** học liên tục và học sẵn hỗn hợp chênh nhau không quá 3% lượt Q (cả CI 95% nằm trong [−3%; 3%]).

**Cách đọc, chốt trước.**
- CI của phần bớt nằm trên 0: học liên tục vẫn hơn dù đã có dữ liệu cả hai miền.
- CI chứa 0 hoặc nằm dưới 0: khi biết trước các miền, học sẵn là đủ. Khi đó lý do của học trực tuyến là không cần biết trước miền và không cần tập học, không phải nhanh hơn mọi trọng số khóa.
- Trọng số học sẵn hỗn hợp ở cách đặt kho (b) được khóa và đưa vào phiên 3 làm một cấu hình của test 6.
