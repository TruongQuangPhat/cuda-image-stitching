# SCRIPT 2 — PHẦN 2–4: CHẠY TỪNG CELL & PHÂN TÍCH TRÊN `Group09_Final.ipynb`

> **Phạm vi:** `04:45–24:30` (**19 phút 45 giây** — ghép sau `00:00–04:45` của Slide Phần 1 thành tròn **24 phút 30 giây**)  
> **Hình thức thực hiện:** Mở **duy nhất 1 file [Group09_Final.ipynb](../Group09_Final.ipynb)** trên Google Colab (GPU **Tesla T4**), **KHÔNG mở Terminal, KHÔNG gõ thêm code ngoài, KHÔNG bấm `Run all`** — chỉ cuộn từ trên xuống dưới, giới thiệu từng mục và **bấm nút Play (▶) từng code cell một theo đúng thứ tự (`42/42` cell)**.
>
> *Lưu ý khi quay:*
> 1. **Cell đo `V0` (Mục 4 — `@title Đo V0`) chạy CPU mất khoảng 8 phút:** Bấm chạy để quay 5–10 giây thấy chương trình đang chạy thật, nói câu xin phép cắt đoạn chờ, rồi **cắt cảnh tới lúc chạy xong**. Các cell đo GPU (`V1–V7`) mất **khoảng 1,5–3 phút** (120 lượt làm nóng mỗi cấu hình và trace Nsight) nên bấm chạy trước rồi vừa chờ vừa giải thích; nếu cần, cắt bớt đoạn chờ.
> 2. **Đọc số theo màn hình vừa chạy:** Thời gian đo trên Colab T4 dùng chung có thể dao động nhẹ vài phần trăm giữa các phiên, nên khi đọc kết quả bảng vừa chạy hãy đọc theo số hiển thị trên màn hình *(các số trong ngoặc vuông `[...]` là mốc tham chiếu từ lần chạy trước)*.

---

## CHUẨN BỊ TRƯỚC KHI BẤM RECORD
1. Mở `Group09_Final.ipynb` trên Google Colab → **Runtime → Change runtime type → T4 GPU**.
2. Phóng to chữ trình duyệt lên **16–18pt**, đóng tab thừa, mở sẵn thanh **Mục lục (Table of Contents)** bên trái để dễ theo dõi vị trí.
3. *(Tùy chọn chống kẹt mạng):* Upload sẵn `Group09_Dataset.zip` vào `/content/` nếu mạng GitHub Release chậm (nếu không upload, cell Chuẩn bị dữ liệu sẽ tự tải).

---

# CHẶNG A: GIỚI THIỆU NOTEBOOK, THIẾT LẬP & KIỂM TRA BAN ĐẦU (`04:45–08:30`)

### Cảnh 6 — Giới thiệu Notebook & chạy Mục 1 Thiết lập (`04:45–06:00` | 1 phút 15 giây)
* **Thao tác màn hình:** Chuyển từ Slide 4 sang đầu file `Group09_Final.ipynb`. Lướt qua **Thông tin thành viên & Bảng phân công**, cuộn xuống **Mục 1** rồi bấm **▶ Play** ở cell **`@title Thiết lập: clone source tại tag ghim, cài thư viện, build`** *(⏱️ ~15–25s)*.
* **Lời thoại:**
  > Nối tiếp phần tổng quan trên slide, bây giờ em xin chuyển sang Google Colab để trình bày trực tiếp trên file notebook báo cáo của nhóm. Thay vì bấm chạy một lèo từ đầu đến cuối, em sẽ đi tuần tự từng mục, giải thích công dụng của từng phần và bấm chạy trực tiếp từng ô code để thầy cô theo dõi trọn vẹn quy trình thực nghiệm.
  >
  > Ngay ở đầu notebook là thông tin thành viên và bảng phân công công việc theo từng công đoạn cũng như từng phiên bản. Tiếp theo, em bấm chạy **ô Thiết lập đầu tiên**. Công dụng của ô này là tự động lấy đúng mã nguồn phiên bản nộp bài từ GitHub, cài đặt các thư viện còn thiếu, kiểm tra phần cứng GPU và biên dịch sẵn bộ mã nguồn C++ và CUDA.
  >
  > *(Khi cell chạy xong)* Như trên màn hình, hệ thống báo biên dịch thành công trên **GPU NVIDIA Tesla T4** với hơn 15 GB VRAM, kèm quy chuẩn đo: V0 chạy 1 lượt làm nóng, V1–V7 chạy 120 lượt làm nóng, rồi 10 lượt đo liên tiếp.

---

### Cảnh 7 — Giới thiệu Mục 2 & chạy ô Chuẩn bị dữ liệu (`06:00–07:05` | 1 phút 05 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 2 (`Giới thiệu và tổng quan pipeline`)**, chỉ nhanh bảng 6 bước và 4 cặp ảnh tự chụp, rồi bấm **▶ Play** ở cell **`@title Chuẩn bị dữ liệu`** *(⏱️ ~15–25s)*. Khi xong, chỉ 2 bảng: kích thước ảnh gốc và bảng đánh dấu phóng ảnh.
* **Lời thoại:**
  > Cuộn xuống **Mục 2**, phần bảng tóm tắt lại luồng xử lý 6 bước từ lúc nhận hai ảnh đầu vào cho đến lúc ghép thành panorama, cùng thông tin chi tiết địa điểm của 4 cặp ảnh đã giới thiệu ở slide trước.
  >
  > Bây giờ em bấm chạy ô **Chuẩn bị dữ liệu**. Ô này tự động tải bộ ảnh từ GitHub Release về, kiểm tra mã băm để đảm bảo đúng từng file gốc, rồi tự cắt khung 16:9 và tạo sẵn đủ 3 mức độ phân giải: 720p, 1080p và 4K.
  >
  > *(Khi cell chạy xong)* Bảng thứ nhất vừa in ra xác nhận kích thước ảnh gốc của cả 4 cặp, còn bảng thứ hai đánh dấu rất rõ: ngoại trừ cặp ban đêm có sẵn gốc 4K, cả 3 cặp chuẩn ở mức 4K đều là ảnh phóng to nội suy từ kích thước gốc nhỏ hơn.

---

### Cảnh 8 — Giới thiệu Mục 3 & chạy Kiểm tra hình học CPU–GPU (`07:05–08:30` | 1 phút 25 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 3 (`Phương pháp và tham số`)**, lướt qua bảng tham số chung, phần **Cách đo** và **Kiểm tra tính đúng**, rồi bấm **▶ Play** ở cell **`@title Kiểm tra hình học và CPU–GPU`** *(⏱️ ~15–20s)*. Chỉ bảng 28 dòng đều `pass = True`.
* **Lời thoại:**
  > Sang **Mục 3**, đây là phần khóa chặt tính công bằng cho toàn bộ thực nghiệm: tất cả 8 phiên bản từ V0 đến V7 đều dùng chung một bộ tham số thuật toán. Ở phần **Cách đo**, thời gian toàn trình (**End-to-End**) được tính đầy đủ từ phía CPU — bao gồm cả cấp phát bộ nhớ, gửi ảnh lên GPU, chạy 6 bước xử lý và tải ảnh kết quả về — chứ không chỉ lấy riêng thời gian nhân GPU để so sánh.
  >
  > Ngay bên dưới là các tiêu chí kiểm tra tính đúng đắn, và em bấm chạy ô **Kiểm tra hình học và CPU–GPU**. Ô này tự kiểm tra từng phép toán đơn vị bằng thư viện chuẩn của Python, sau đó tự tạo 4 cặp ảnh giả lập đã biết sẵn đáp án phép biến đổi (dịch chuyển, xoay, thu phóng, nghiêng phối cảnh) để chạy thử qua cả CPU lẫn 7 bản GPU.
  >
  > *(Khi cell chạy xong)* Kết quả hiện lên cho thấy toàn bộ **28 trên 28 phép thử** đều đạt chuẩn, sai số chiếu lớn nhất chỉ hơn 2 pixel, rất thấp so với ngưỡng cho phép 6 pixel. Riêng ở ca tịnh tiến lý tưởng, CPU và GPU chọn hai lượt thử ngẫu nhiên khác nhau nhưng đạt cùng điểm số, nên kết quả chiếu thực tế vẫn khớp nhau gần như tuyệt đối.

---

# CHẶNG B: CHẠY & PHÂN TÍCH TỪNG PHIÊN BẢN V0 → V7 (`MỤC 4 → MỤC 6`, `08:30–17:00`)

### Cảnh 9 — Mục 4: Bản tuần tự CPU V0 (`08:30–10:15` | 1 phút 45 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 4 (`V0 — Tuần tự`)**:
  1. Bấm **▶ Play** **`@title Mã chính V0`** *(⏱️ <1s)*.
  2. Bấm **▶ Play** **`@title Đo V0`** *(⏱️ ~8 phút — quay vài giây rồi cắt cảnh tới lúc xong)*.
  3. Bấm **▶ Play** **`@title Thời gian từng stage, stage chi phối và panorama V0`** *(⏱️ <1s)* và chỉ `Nhận xét V0`.
* **Lời thoại:**
  > Bắt đầu vào kết quả thực tế ở **Mục 4 – Phiên bản V0 chạy tuần tự trên CPU**. Trước tiên em bấm xem **Mã chính V0**: chỉ có một luồng CPU xử lý lần lượt ảnh trái rồi ảnh phải qua đủ 6 bước.
  >
  > Tiếp theo em bấm chạy ô **Đo V0**. Do phải chạy 1 lượt làm nóng và 10 lượt đo thực tế cho toàn bộ 12 cấu hình từ 720p tới 4K, việc chạy CPU mất khoảng 8 phút nên em xin phép cắt nhanh đoạn chờ đến lúc hoàn tất.
  >
  > *(Sau khi cắt cảnh tới lúc xong)* Quá trình đo đã xong. Em bấm tiếp ô tổng hợp ngay dưới để xem chi tiết từng bước và ảnh ghép của CPU. Trên bảng vừa hiện, V0 ghép thành công 9 trên 12 cấu hình; 3 cấu hình lỗi đều thuộc cặp ban đêm sẽ được phân tích kỹ ở Mục 8. Với ảnh 4K, CPU mất trung bình hơn 10 giây mỗi lượt *[tham chiếu ~10.223 ms]*, trong đó riêng **bước 2 dò điểm góc đã chiếm khoảng 70% tổng thời gian**, còn bước 6 trộn ảnh chiếm khoảng 15%. Ảnh ghép ra rất liền mạch và đây là mốc chuẩn để đối chiếu với GPU.

---

### Cảnh 10 — Mục 5: Bản GPU cơ bản V1 (`10:15–11:30` | 1 phút 15 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 5 (`V1 — CUDA cơ bản`)**:
  1. Bấm **▶ Play** **`@title Mã chính V1`** *(⏱️ <1s)*.
  2. Bấm **▶ Play** **`@title Đo, kiểm chứng với V0 và profile V1`** *(⏱️ ~3 phút — vừa chạy vừa giải thích)*.
  3. Bấm **▶ Play** **`@title Speedup V1 so V0`** *(⏱️ <1s)*.
* **Lời thoại:**
  > Chuyển sang **Mục 5 – Phiên bản V1 trên GPU CUDA**. Trong ô **Mã chính V1**, cả 6 bước được đưa lên GPU với cách ánh xạ cơ bản mỗi điểm ảnh hoặc mỗi điểm góc một luồng trên bộ nhớ toàn cục.
  >
  > Bây giờ em bấm chạy ô **Đo, kiểm chứng và profile V1**. Trong khoảng 3 phút, ô này vừa đo xong 120 lượt làm nóng và 10 lượt đo trên cả 12 cấu hình, vừa đối chiếu mọi kết quả trung gian với CPU V0, vừa thu thập dữ liệu **Nsight Systems** ở độ phân giải 4K.
  >
  > *(Khi chạy xong, bấm Speedup V1)* Nhìn vào bảng **Speedup V1 so với V0**: dù mới là bản GPU cơ bản chưa tối ưu, V1 đã nhanh hơn CPU hàng chục lần *[tham chiếu: ~36× ở 720p, ~46× ở 1080p, ~56× ở 4K]*. Toàn bộ 9 cấu hình ảnh thật đều đạt tiêu chuẩn khớp với CPU. Tuy nhiên, bảng Nsight chỉ ra khâu **sắp xếp điểm ảnh** ở bước 2 đang đứng hạng nhất về thời gian GPU với khoảng 36%, tiếp theo là bước tính điểm góc bằng số thực 64-bit khoảng 30%.

---

### Cảnh 11 — Mục 6.1 & 6.2: Tối ưu V2 (Gom góc) & V3 (Harris số nguyên) (`11:30–13:30` | 2 phút)
* **Thao tác màn hình:**
  1. **Mục 6.1 (`V2`):** Bấm **▶ Play** `(a) Bottleneck` *(⏱️ <1s)* → `(c) Mã chính V2` *(⏱️ <1s)* → `(d) Đo, kiểm chứng và profile V2` *(⏱️ ~2,5 phút)* → `(e) Tác động` *(⏱️ <1s)*.
  2. **Mục 6.2 (`V3`):** Bấm **▶ Play** `(a) Bottleneck` *(⏱️ <1s)* → `(c) Mã chính V3` *(⏱️ <1s)* → `(d) Đo, kiểm chứng và profile V3` *(⏱️ ~2 phút)* → `(e) Tác động` *(⏱️ <1s)*.
* **Lời thoại:**
  > Bước sang **Mục 6 – Chuỗi 6 phiên bản tối ưu**, mỗi bản đều đi đúng một quy trình: tìm điểm nghẽn đứng đầu từ Nsight của bản trước, tối ưu đúng chỗ đó, rồi đo lại và kiểm chứng với CPU.
  >
  > Tại **Mục 6.1 (V2)**, bảng Bottleneck cho thấy V1 mang toàn bộ hàng triệu điểm ảnh đi sắp xếp dù phần lớn chỉ là nền. Em bấm xem mã và chạy đo **V2**: thêm một bước nén song song để **gom riêng những điểm góc hợp lệ về đầu mảng** rồi mới sắp xếp, đồng thời dùng vị trí điểm ảnh để phân thứ tự khi điểm số bằng nhau. Kết quả ở ô tác động cho thấy bước 2 ở 4K **nhanh hơn khoảng 2,3 lần** *[tham chiếu ~2.3×]*, và khâu sắp xếp biến mất khỏi top đầu Nsight.
  >
  > Lúc này bảng Nsight chỉ ra hàm tính điểm góc bằng **số thực 64-bit** nhảy lên hạng nhất với khoảng 45% thời gian GPU. Xuống **Mục 6.2 (V3)**, em bấm chạy bản cải tiến tiếp theo: vì GPU Tesla T4 xử lý số thực 64-bit rất chậm, em thay phép cộng cửa sổ 7×7 bằng **số nguyên 32-bit**. Do điểm ảnh chỉ từ 0 đến 255, tổng lớn nhất chỉ khoảng 266 triệu nên hoàn toàn không tràn số, và đến cuối bước mới chia một lần. Kết quả ở 4K, bước 2 **giảm thêm hơn 3 lần** *[tham chiếu ~3.5×]* mà sai lệch điểm số so với CPU vẫn bằng **0** tuyệt đối.

---

### Cảnh 12 — Mục 6.3 & 6.4: Tối ưu V4 (Render 32-bit) & V5 (Vùng nhớ bền) (`13:30–15:15` | 1 phút 45 giây)
* **Thao tác màn hình:**
  1. **Mục 6.3 (`V4`):** Bấm lần lượt `(a)`, `(c)`, `(d)` *(⏱️ ~1,5–2 phút)*, `(e)`.
  2. **Mục 6.4 (`V5`):** Bấm lần lượt `(a)`, `(c)`, `(d)` *(⏱️ ~1,5–2 phút)*, `(e) Tác động`, và **`(e) Workspace bền: lượt đo, warm-up và phần tiết kiệm`**.
* **Lời thoại:**
  > Sau V3, bước dò góc đã rất gọn nên bước 6 biến đổi và trộn ảnh — cũng đang tính bằng số thực 64-bit — vọt lên hạng 1 Nsight với gần 50%. Xuống **Mục 6.3 (V4)**, em bấm chạy phiên bản chuyển toàn bộ khâu chiếu và trộn ảnh sang **số thực 32-bit**. Ô tác động cho thấy ở 4K, bước 6 **tăng tốc gần 17 lần** (xuống còn khoảng 1,35 mili-giây), trong khi độ lệch màu trung bình trên ảnh thật chỉ chưa tới **0,0033 mức xám** trên thang 255.
  >
  > Khi các nhân GPU đã chạy nhanh, bấm ô Bottleneck của **Mục 6.4 (V5)** cho thấy nút thắt chuyển hẳn ra ngoài nhân tính toán: **gần 48% tổng thời gian ở 4K** rơi vào việc xin cấp phát bộ nhớ tới 116 lần mỗi lượt, khởi tạo bộ đệm hơn 20 mili-giây trên CPU và tải ảnh qua bộ nhớ thường. Em bấm chạy **V5**, tổ chức một **vùng nhớ dùng chung bền vững** cấp phát một lần ở lượt làm nóng rồi tái sử dụng, kết hợp bộ nhớ ghim cố định để tải ảnh kết quả về nhanh hơn. Bảng thống kê cho thấy từ lượt đo thứ hai trở đi, số lần cấp phát bộ nhớ về **0**, thời gian chuẩn bị đầu ra giảm về gần 0, đường cấp phát nhanh hơn **gần 10 lần**, và kết quả **giống V4 từng byte một**.

---

### Cảnh 13 — Mục 6.5 & 6.6: Tối ưu V6 (Nhóm 32 luồng) & V7 (RANSAC hợp tác) (`15:15–17:00` | 1 phút 45 giây)
* **Thao tác màn hình:**
  1. **Mục 6.5 (`V6`):** Bấm lần lượt `(a)`, `(c)`, `(d)` *(⏱️ ~1,5 phút)*, `(e)`.
  2. **Mục 6.6 (`V7`):** Bấm lần lượt `(a)`, `(c)`, `(d)` *(⏱️ ~1,5 phút)*, `(e)`.
* **Lời thoại:**
  > Giải quyết xong bộ nhớ, bấm ô Bottleneck của **Mục 6.5 (V6)** ở ảnh nhỏ **720p** lộ ra bước tạo bộ mô tả điểm góc chiếm hạng nhất (~30%). Nguyên nhân là mỗi ảnh chỉ giữ tối đa 2.000 điểm góc nên cách cũ giao mỗi điểm cho 1 luồng không đủ lấp đầy GPU. Em bấm chạy **V6**: giao **một nhóm 32 luồng cùng xử lý một điểm góc**, chia nhau quét vùng ảnh lân cận, trao đổi tổng trực tiếp trong thanh ghi rồi cùng đóng gói 256 bit mô tả. Kết quả bước 3 ở 720p **nhanh hơn khoảng 3,3 lần** *[tham chiếu ~3.3×]* và vẫn khớp từng byte với V5.
  >
  > Cuối cùng ở **Mục 6.6 (V7)**, nút thắt lớn nhất ở 720p (~19,3%) là bước chọn và tinh chỉnh mô hình RANSAC vẫn chạy trên một luồng duy nhất. Em bấm chạy **V7**: giao **mỗi nhóm 32 luồng chấm song song một giả thuyết**, rồi **cả khối 256 luồng hợp tác trên bộ nhớ chia sẻ** để chọn mô hình tốt nhất và cộng dồn ma trận phương trình. Riêng bước giải hệ 9×9 rất nhỏ thì giữ lại trên một luồng để tránh chi phí đồng bộ thừa. Bước 5 nhờ vậy nhanh hơn khoảng **1,4 lần** ở 1080p và 4K, và tính chung cả 7 bản GPU đều đạt trọn vẹn **63 trên 63 phép thử trên ảnh thật**.

---

# CHẶNG C: PHÂN TÍCH TỔNG HỢP (`MỤC 7`, `17:00–21:00`)

### Cảnh 14 — So sánh tổng thể Speedup V0–V7 (`17:00–18:15` | 1 phút 15 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 7 (`So sánh cuối cùng`)** → bấm **▶ Play** **`@title Bảng speedup, charts và breakdown`** *(⏱️ ~1–2s)*. Chỉ vào dòng tóm tắt, bảng đầu tiên và **biểu đồ tổng hợp** (trái: thời gian chạy thang log, phải: mức tăng tốc).
* **Lời thoại:**
  > Sau khi đo đủ cả 8 phiên bản, em bấm chạy ô tổng hợp ở **Mục 7** để xem bức tranh hiệu năng toàn cục trên cả 3 độ phân giải.
  >
  > Như bảng và biểu đồ vừa vẽ *[đọc theo số vừa hiện — tham chiếu: 4K V7 ~36 ms đạt ~285×, 1080p V7 ~14 ms đạt ~186×, 720p V7 ~10 ms đạt ~126×]*: ở mức **4K**, thời gian chạy rút từ hơn 10 giây trên CPU xuống chỉ còn khoảng **36 mili-giây** trên V7, đạt mức tăng tốc **gần 285 lần**; ở **1080p** còn khoảng **14 mili-giây** (**hơn 185 lần**); còn ở **720p** khoảng **10 mili-giây** (**hơn 125 lần**). V7 là bản nhanh nhất ở cả ba mức.
  >
  > Em xin lưu ý hai điểm quan trọng: thứ nhất, speedup này tính từ **trung bình cộng cả 3 cặp ảnh chuẩn** chứ không chọn riêng một cặp cao nhất; thứ hai, mức tăng tốc ở 4K cao hơn 720p không phải vì GPU chạy 4K nhanh hơn (thực tế 4K chậm gấp khoảng 3,6 lần 720p), mà vì thời gian CPU tăng quá nhanh khi số điểm ảnh tăng gấp 9 lần.

---

### Cảnh 15 — Phân tách từng bước, quy luật mở rộng & Nhiễu đo (`18:15–21:00` | 2 phút 45 giây)
* **Thao tác màn hình:** Cuộn xuống **bảng thứ hai + biểu đồ cột chồng** trong Mục 7, rồi bấm **▶ Play** **`@title Các trường hợp bản sau chậm hơn`** *(⏱️ <1s)* và chỉ đoạn **Nhận xét so sánh cuối**.
* **Lời thoại:**
  > Nhìn xuống **biểu đồ phân tách từng bước** ngay bên dưới: trên V7 ở mức **4K**, toàn bộ 6 bước tính toán trên GPU cộng lại chỉ còn khoảng **21 mili-giây** (~59% tổng thời gian), nhưng phần màu cam là **thời gian truyền dữ liệu qua lại giữa CPU và GPU** (khoảng 11,3 ms gửi lên và 3,5 ms tải về) đã vọt lên chiếm tới **khoảng 41% tổng thời gian**, trở thành giới hạn lớn thứ hai chỉ sau bước tìm góc. Ngược lại ở **720p**, lượng dữ liệu truyền rất ít nên tính toán nhân GPU vẫn chiếm khoảng **81%**.
  >
  > Điều này giải thích quy luật mở rộng từ 720p lên 1080p rồi 4K: trên **CPU V0**, thời gian tăng gần tỉ lệ thuận với diện tích ảnh; còn trên **GPU V7**, 3 bước xử lý điểm đặc trưng và tìm phép biến đổi ở giữa chỉ chạy trên tối đa 2.000 điểm góc và 2.000 giả thuyết nên tạo thành một nền chi phí gần cố định khoảng **4–6 mili-giây** ở mọi cỡ ảnh. Nhờ vậy từ 720p lên 1080p, thời gian GPU chỉ tăng khoảng 4 mili-giây, trong khi CPU chậm đi gấp đôi nên speedup nhảy vọt.
  >
  > Tiếp theo, em bấm chạy ô **Các trường hợp bản sau chậm hơn**: bảng ghi nhận trung thực những cấu hình mà trung bình bản sau hơi nhỉnh hơn bản trước: chỉ còn hai cấu hình, cả hai ở cặp VNG Campus 720p (V4 so V3 và V6 so V5). Ở cả hai, thời gian chạy nhanh nhất của bản sau vẫn thấp hơn, còn giá trị trung bình tăng nhẹ đến từ dao động ngẫu nhiên giữa các lượt đo. *(Nếu số đo vừa chạy hơi chênh vài phần trăm so với đoạn nhận xét ghi từ lượt đo trước cũng chính là do dao động này).*

---

# CHẶNG D: GALLERY, CA THẤT BẠI & TỔNG KẾT (`MỤC 8 → MỤC 10`, `21:00–24:30`)

### Cảnh 16 — Gallery ảnh ghép & Ca thất bại ban đêm (`21:00–23:00` | 2 phút)
* **Thao tác màn hình:** Cuộn xuống **Mục 8 (`Ảnh trước và sau khi ghép`)**:
  1. Bấm **▶ Play** **`@title Các cặp ảnh và panorama`** *(⏱️ ~2–3s)* → lướt nhanh 3 cặp ảnh chuẩn và bảng đối chứng ảnh một màu.
  2. Cuộn xuống `Failure case: night_challenging` → bấm **▶ Play** **`@title So sánh bốn cặp và phân tán inlier`** *(⏱️ ~1–2s)* → bấm **▶ Play** **`@title Ảnh đầu vào của cặp ban đêm và keypoints V0`** *(⏱️ ~1–2s)*.
* **Lời thoại:**
  > Sang **Mục 8**, em bấm chạy ô **Các cặp ảnh và panorama**. Cả ba cặp ảnh chuẩn ban ngày ở độ phân giải 1080p đều ghép nối liền mạch tương đồng giữa CPU V0 và GPU V7: cặp cầu Phú Mỹ nối mượt mà vì cảnh ở xa ít lệch thị sai; cặp VNG Campus khớp đúng đường cong mái nhưng vẫn giữ một bóng người đi bộ mờ ở sân do chưa lọc vật chuyển động; còn cặp tòa F thể hiện rõ vùng biến đổi hình thang do chụp từ hai khoảng cách khác nhau. Ngay bên dưới, khi thử đưa vào hai ảnh một màu trơn, cả 8 phiên bản đều từ chối an toàn trước bước ghép ảnh.
  >
  > Tiếp theo, em bấm chạy hai ô phân tích **cặp thử thách mặt đường ban đêm**. Ở cặp này, cả CPU lẫn 7 bản GPU đều dừng ở bước tìm phép biến đổi vì đường chân trời chiếu bị cắt ngang ảnh. Bảng số liệu và bức ảnh tăng sáng 4 lần vừa hiển thị chỉ rõ ba nguyên nhân gốc:
  > 1. Ảnh quá tối (độ sáng trung bình chỉ khoảng 21 trên 255, chưa tới 1% điểm ảnh có độ tương phản mạnh) nên chỉ dò được vài chục đến hơn hai trăm điểm góc, bỏ trống toàn bộ mặt đường.
  > 2. Ánh đèn và vạch kẻ đường lặp lại làm chỉ còn 5 đến 9 cặp khớp nhiều nhiễu.
  > 3. Hai ảnh cắt từ hai lần quét panorama chiếu cong khác hướng nên không có phép biến đổi phẳng chung — 5 điểm đúng bị dồn vào chỉ **3 đến 5% diện tích ảnh**, làm ma trận bị suy biến. Điều này chứng minh **tăng tốc GPU không thể sửa được dữ liệu thiếu thông tin hay mô hình hình học không phù hợp**.

---

### Cảnh 17 — Bài học, Hạn chế, Hướng tiếp theo & Kết thúc (`23:00–24:30` | 1 phút 30 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 9 (`Kết luận`)** → bấm **▶ Play** **`@title Số liệu cho bài học`** *(⏱️ <1s)* và **`@title Số liệu cho hướng tiếp theo`** *(⏱️ <1s)*. Cuối cùng cuộn xuống **Mục 10** → bấm **▶ Play** **`@title Kiểm tra và lưu báo cáo`** *(⏱️ ~5–15s)*.
* **Lời thoại:**
  > Cuối cùng ở **Mục 9**, em bấm chạy hai ô tổng hợp số liệu cho **Bài học và Hướng tiếp theo**. Bốn bài học lớn rút ra được từ đồ án là: luôn dùng profiler dẫn đường trước khi tối ưu; kiểm soát chặt độ chính xác khi hạ từ 64-bit sang số nguyên hoặc 32-bit; biết chuyển từ chia theo điểm ảnh sang chia theo nhóm luồng và khối cho bài toán kích thước nhỏ; và coi trọng quản lý bộ nhớ bền vững ngang với tối ưu tính toán.
  >
  > Về hạn chế và hướng phát triển tiếp theo: mô hình phẳng chưa xử lý được ảnh chiếu trụ hai lần quét hoặc lệch thị sai gần; khâu trộn ảnh chưa bù sáng hay lọc vật động; và ảnh 4K chuẩn hiện là ảnh phóng. Số đo V7 ở 4K vừa in ra gợi ý trực tiếp 4 hướng cải tiến tương lai: dùng bộ nhớ ghim cố định cho chiều gửi ảnh lên (hiện tốn ~31% ở 4K), dùng bộ nhớ chia sẻ cho bước làm mờ ảnh (đang đứng đầu Nsight 4K), dùng 2 luồng CUDA song song cho hai ảnh ở 3 bước đầu (hiện chạy nối tiếp gần một nửa thời gian), cũng như song song hóa khâu đếm điểm góc và nâng cấp mô hình thích nghi cho ảnh đêm.
  >
  > Cuối cùng ở **Mục 10**, tài liệu tham khảo và vai trò hỗ trợ của công cụ AI đều được khai báo minh bạch. Em bấm chạy ô **Kiểm tra và lưu báo cáo** cuối cùng — hệ thống xác nhận đủ 42 ô đã chạy, toàn bộ mã nguồn, dữ liệu, tính đúng đắn **28/28 & 63/63** và profiling đều hợp lệ. Em xin đại diện Nhóm 09 chân thành cảm ơn thầy cô và các bạn đã theo dõi!
