# P69–P71: làm lại ba bước cốt lõi của đợt 1 (17/12/2026)

Replay CPU trên log GPU sẵn có, không chạy GPU. Kết quả và chấm điểm: `docs/MEMORY_E2E_PREDICTIONS.vi.md`, mục P69–P71.

- `redo_lib.py` — bước 2: chọn tài liệu tham lam cùng thông tin với oracle xếp hạng (`run_selection`).
- `redo_lib2x.py` — kiểm tra tham lam so với duyệt hết 3-trong-10 (Qwen toán).
- `redo_lib3.py` — bước 3: phân loại lý do dừng gói Q (thiếu phủ thô / cắt top-k / xếp hạng–ngân sách / hết horizon).
- `redo_lib5.py` — bước 5: đặc trưng độ phủ (như `jobB`), phần lợi còn lại sau 32 token đầu.
- `b1lib.py`, `rv3lib.py` — thư viện replay dùng chung (đường dẫn dữ liệu trỏ tới `.cache/data` của phiên phân tích).
- `redo_step2_*.json`, `redo_step2_summary.json`, `redo_step2_exhaustive_qwen.json`, `redo_step3_*.json`, `redo_step5_eval.json` — số liệu.
