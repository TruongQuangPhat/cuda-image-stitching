# Thay dữ liệu tạm bằng ảnh tự chụp

Notebook Final đang dùng **CMU/OpenPano làm dữ liệu phát triển tạm**, theo lựa chọn của nhóm. Các ảnh CMU được crop giữa thành 16:9 và resize, có thể phóng lên 4K để kiểm tra tải tính toán. Đây không phải ảnh nhóm tự chụp hoặc ảnh gốc 4K và chưa đáp ứng yêu cầu dataset để nộp bài.

## Cấu trúc giữ nguyên

```text
dataset/
├── pairs.csv
└── raw/
    ├── site1/a.jpg, b.jpg
    ├── site2/a.jpg, b.jpg
    ├── site3/a.jpg, b.jpg
    └── challenging/a.jpg, b.jpg
```

`pairs.csv` là điểm thay thế duy nhất, không cần sửa thuật toán hay cell benchmark:

```csv
pair_id,site,pair_type,a,b,temporary,source
site1_standard,site1,standard,raw/site1/a.jpg,raw/site1/b.jpg,false,Team09 self-captured
site2_standard,site2,standard,raw/site2/a.jpg,raw/site2/b.jpg,false,Team09 self-captured
site3_standard,site3,standard,raw/site3/a.jpg,raw/site3/b.jpg,false,Team09 self-captured
site1_challenging,site1,challenging,raw/challenging/a.jpg,raw/challenging/b.jpg,false,Team09 self-captured
```

Thay `site1`, `site2`, `site3` và `source` bằng địa điểm/người chụp/ngày chụp thực tế. Nhóm tự xác nhận địa điểm không trùng nhóm khác; cờ `temporary=false` không tự chứng minh nguồn ảnh.

1. Chụp ít nhất một cặp chuẩn tại mỗi địa điểm và một cặp khó. Đứng một chỗ, xoay máy, giữ overlap 30–50%.
2. Chọn ảnh đủ lớn để crop thành 16:9 ở 3840×2160. Giữ vùng chồng lấp khi chọn khung; nên crop ảnh gốc trước nếu crop giữa tự động làm mất vùng cần ghép.
3. Đặt ảnh và CSV theo cây trên; ZIP chứa chính thư mục `dataset/`, đặt tên `Group09_Dataset.zip`.
4. Trên Colab sạch, upload ZIP dataset trước Run all, hoặc chọn ZIP khi notebook yêu cầu. `Group09_Dataset.zip` được ưu tiên thay cache CMU kể cả trong session đang có dữ liệu tạm. Nếu sửa trực tiếp `pairs.csv` và ảnh trong repo, hãy cập nhật hoặc bỏ ZIP thay thế cũ để nó không ghi đè thay đổi thủ công ở lần chạy sau.
5. Chạy lại toàn notebook: helper tạo 720p, 1080p, 4K từ cùng khung crop; đo lại V0–V3, tạo gallery và lưu hashes mới.

Ảnh không gắn cờ tạm mà nhỏ hơn kích thước yêu cầu sẽ báo lỗi thay vì tự phóng lớn. Sau khi thay dữ liệu, không giữ speedup hoặc ảnh ghép của lần chạy CMU làm kết quả bộ ảnh mới.
