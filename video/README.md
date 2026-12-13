# Bộ kịch bản thuyết trình & demo — Nhóm 09 (`CUDA Image Stitching`)

Thư mục này gom toàn bộ phần trình bày thành **2 file kịch bản chính** (tổng ~24 phút 30 giây, đồng bộ với bản [slides/](../slides/) tại commit `7026ec0` và notebook [Group09_Final.ipynb](../Group09_Final.ipynb) tại tag `v-final @ 5b5be0c` / commit `445b082`), kèm 1 file phụ lục hỏi đáp.

| File | Phạm vi | Thời lượng | Hình thức trình bày |
| :--- | :--- | :---: | :--- |
| [01_script_part1_slides.md](01_script_part1_slides.md) | **Phần 1** — Mở đầu, Bài toán, Pipeline P1–P6, Tổng quan V0–V7 & Dữ liệu | `00:00–04:45` | Chiếu **4 slide đầu** của bộ slide Beamer ([slides/main.tex](../slides/main.tex)) |
| [02_script_parts2_3_4_notebook.md](02_script_parts2_3_4_notebook.md) | **Phần 2, 3, 4** — Khởi tạo Colab, Kiểm chứng, Kết quả hiệu năng V0→V7, Hạn chế & Tổng kết | `04:45–24:30` | Bấm **Play ▶ từng cell theo thứ tự** trên Google Colab ([Group09_Final.ipynb](../Group09_Final.ipynb)), **không dùng Terminal, không Run all, không thêm lệnh** |
| [03_oral_defense_appendix.md](03_oral_defense_appendix.md) | **Phụ lục hỏi đáp (Q&A)** — Trả lời phản biện hội đồng | Tham khảo khi hỏi đáp | Dùng khi giảng viên đặt câu hỏi cuối buổi |

## Quy ước thuyết trình
- **Đại diện trình bày:** Xưng hô thống nhất là **`em`**, mở đầu và kết thúc có câu đại diện cho **Nhóm 09**.
- **Chuẩn bị trước khi quay Phần 2–4:** Chỉ cần mở sẵn file [Group09_Final.ipynb](../Group09_Final.ipynb) trên Google Colab (chọn GPU **T4**), không cần tải thêm mã nguồn hay ảnh thủ công vì cell thiết lập đầu tiên sẽ tự tải repo và dữ liệu.
- **Lưu ý khi quay cell đo CPU (`V0`):** Cell đo V0 trên GPU/CPU Colab mất khoảng `8 phút` thực tế cho CPU (đặc biệt ảnh 4K `10222.68 ms × 11 lượt`); các cell đo GPU mất khoảng `1,5–3 phút` mỗi cell; giữ nguyên vài giây đầu khi chạy để làm bằng chứng rồi cắt phần chờ trong hậu kỳ.
