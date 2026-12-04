# KỊCH BẢN QUAY VIDEO: PHẦN 2, 3, 4 TRÊN COLAB & NOTEBOOK

> **Cách dùng file này khi quay:**
> 1. Phần 1 (*Tổng quan & Phương pháp*, `00:00–04:45`) nhóm trình bày bằng **Slide**.
> 2. Ngay sau khi hết Slide, chuyển màn hình sang **Google Colab** (đã chạy sẵn toàn bộ `Group09_Final.ipynb` từ trên xuống dưới và mở sẵn 1 tab **Terminal**), rồi đọc/thao tác tuần tự từ trên xuống dưới theo đúng **19 cảnh** dưới đây (`04:45–24:30`).
> 3. Mọi ký hiệu code rườm rà đã được chuyển thành **ngôn ngữ tự nhiên** để đọc trôi chảy khi thu âm. Phần lệnh chạy ở Phần 2 để sẵn khối copy-paste gọn gàng.

---

## CHUẨN BỊ TRƯỚC KHI BẤM RECORD
* Kiểm tra Colab đang dùng **GPU Tesla T4**, đã chạy sẵn bước thiết lập và tải dữ liệu ở đầu notebook (`river_standard` mức `medium` có sẵn trong thư mục dữ liệu).
* Phóng to cỡ chữ trình duyệt lên **16–18pt**, đóng các tab thừa và dọn thư mục `output/demo/` nếu đã chạy nháp trước đó.
* Mở mục lục **(Table of Contents)** bên trái notebook để bấm nhảy nhanh giữa các mục khi quay Phần 3 và Phần 4.

---

## MỤC LỤC NHẢY NHANH KHI QUAY

* **Phần 2 – Demo chạy thực tế (`04:45–12:15`):** chủ yếu thao tác trên **Colab Terminal**, lướt nhanh qua phần Thiết lập, Dữ liệu và Kiểm tra ở đầu notebook.
* **Phần 3 – Kết quả & Phân tích (`12:15–19:30`):** Mục **3** *(Cách đo & Kiểm tra tính đúng)* → Mục **4** *(V0)* → Mục **7** *(So sánh cuối cùng)* → Lướt bảng Nsight đầu mỗi mục **6.1–6.6** → Quay lại cuối Mục **7**.
* **Phần 4 – Tối ưu V2–V7 & Tổng kết (`19:30–24:30`):** Lướt lần lượt Mục **6.1 → 6.6** → Mục **8** *(Gallery & Ca thất bại ban đêm)* → Mục **9** *(Kết luận)* → Mục **10 / Đầu notebook** để kết video.

---

# PHẦN 2: DEMO CHẠY CHƯƠNG TRÌNH THỰC TẾ (`04:45–12:15`)

### Cảnh 6 — Kiểm tra phần cứng & mã nguồn (`04:45–05:30` | 45 giây)
* **Thao tác màn hình:** Chuyển từ Slide sang cửa sổ Google Colab, chỉ nhanh vào kết quả mục **1. Thiết lập** ở đầu notebook, rồi chuyển sang **Colab Terminal** và chạy lệnh:
  ```bash
  cd /content/cuda-image-stitching && git rev-parse --short HEAD && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader && nvcc --version
  ```
  *(Nếu chưa có thư mục repo: `git clone --depth 1 --branch v-final https://github.com/TruongQuangPhat/cuda-image-stitching /content/cuda-image-stitching`)*
* **Lời thoại:**
  > Kết thúc phần slide tổng quan, bây giờ nhóm xin chuyển sang Google Colab để demo chạy chương trình thực tế. Đầu tiên, nhóm kiểm tra nhanh phần cứng và mã nguồn đang chạy trên máy ảo Colab. Như trên màn hình, hệ thống cấp cho chúng em GPU **NVIDIA Tesla T4** với hơn 15 GB VRAM, trình biên dịch CUDA đã sẵn sàng, và mã nguồn đang ở đúng phiên bản nộp bài cuối kỳ. Việc kiểm tra trực tiếp ngay đầu phiên giúp đảm bảo mọi lượt chạy demo sau đây khớp hoàn toàn với môi trường đo trong báo cáo.

---

### Cảnh 7 — Biên dịch chương trình & xem các tùy chọn (`05:30–06:20` | 50 giây)
* **Thao tác màn hình:** Ngay trên **Colab Terminal**, chạy lệnh biên dịch và xem hướng dẫn sử dụng:
  ```bash
  mkdir -p build output/demo && python3 -c "import sys; sys.path.insert(0,'src'); import final_support as r; print(' '.join(r.runner.build()))" && ./build/stitch --help
  ```
  Dùng chuột quét qua dòng lệnh biên dịch vừa in ra (chỉ 6 file nguồn và 2 cờ tắt gộp phép nhân-cộng số thực), sau đó chỉ phần hướng dẫn các tham số bên dưới.
* **Lời thoại:**
  > Tiếp theo, nhóm biên dịch 6 file nguồn C++ và CUDA của bản chính thức thành một file thực thi duy nhất. Trên dòng lệnh vừa in ra, các bạn có thể thấy nhóm tắt chế độ tự động gộp phép nhân-cộng của trình biên dịch. Lý do là vì CPU và GPU có thể làm tròn khác nhau rất nhỏ nếu bật tính năng này; tắt nó đi giúp chúng em kiểm chứng độ chính xác giữa hai bên công bằng và sát nhất.
  >
  > Chương trình cho phép chọn phiên bản từ 0 (tức chạy tuần tự trên CPU) đến 7 (bản GPU tối ưu cao nhất), chọn số lượt đo sau lượt khởi động, ngưỡng lọc điểm đúng và xuất file thống kê thời gian.

---

### Cảnh 8 — Xem cặp ảnh đầu vào (`06:20–07:00` | 40 giây)
* **Thao tác màn hình:** Lướt sang mục **Chuẩn bị dữ liệu** ở đầu notebook để chỉ vào bảng cặp `river_standard` mức `medium` (cột `upscaled` là `False`), rồi chạy nhanh cell phụ hiển thị 2 ảnh đầu vào:
  ```python
  from PIL import Image
  from IPython.display import display
  a = Image.open('dataset/final/river_standard/medium/a.ppm')
  b = Image.open('dataset/final/river_standard/medium/b.ppm')
  print('A:', a.size, 'B:', b.size)
  display(a.resize((640, 360)), b.resize((640, 360)))
  ```
  Dùng chuột chỉ phần nhịp cầu Phú Mỹ và hàng cây ven sông xuất hiện ở cả hai ảnh.
* **Lời thoại:**
  > Để phần demo trực tiếp chạy gọn và dễ quan sát chất lượng ảnh, nhóm chọn cặp ảnh cầu Phú Mỹ ở độ phân giải **Full HD 1920×1080**. Như bảng dữ liệu trong notebook xác nhận, đây là ảnh gốc tự nhiên, không hề bị phóng to nội suy. Trên màn hình là hai ảnh đầu vào bên trái và bên phải chụp từ hai lượt quét khác nhau; các bạn có thể thấy phần nhịp cầu dây văng và bờ sông trùng nhau ở giữa chính là vùng để thuật toán tìm điểm tương ứng và ghép lại.

---

### Cảnh 9 — Chạy bản tuần tự trên CPU (`07:00–08:00` | 1 phút)
* **Thao tác màn hình:** Quay lại **Colab Terminal**, chạy phiên bản 0 (để chạy thật không tua nhanh để thấy CPU mất vài giây):
  ```bash
  ./build/stitch dataset/final/river_standard/medium/a.ppm dataset/final/river_standard/medium/b.ppm output/demo/pano_v0.png --version 0 --runs 1 --threshold 7.2 --metrics output/demo/v0.json
  ```
  Sau khi chạy xong, chỉ vào dòng kết quả vừa in trên terminal rồi mở xem nhanh ảnh `output/demo/pano_v0.png`.
* **Lời thoại:**
  > Bây giờ nhóm chạy thử phiên bản 0, tức toàn bộ 6 bước xử lý đều chạy tuần tự trên một luồng CPU. Vì chương trình luôn chạy một lượt làm nóng trước khi bắt đầu tính giờ, các bạn thấy chúng ta phải chờ hơn 4 giây mới xong — trong kết quả đo chính thức của notebook trên cặp ảnh Full HD này, CPU mất trung bình khoảng **2,11 giây** mỗi lượt. Kết quả in ra tìm được 165 cặp điểm đúng trên tổng số 181 cặp khớp, và ảnh ghép ra rất liền mạch. Đây chính là mốc chuẩn để đánh giá cả độ chính xác lẫn mức tăng tốc của GPU.

---

### Cảnh 10 — Chạy bản tối ưu V7 trên GPU (`08:00–08:45` | 45 giây)
* **Thao tác màn hình:** Ngay trên **Colab Terminal**, chạy tiếp đúng cặp ảnh đó bằng phiên bản 7 với **5 lượt đo** và in các thông số chính:
  ```bash
  ./build/stitch dataset/final/river_standard/medium/a.ppm dataset/final/river_standard/medium/b.ppm output/demo/pano_v7.png --version 7 --runs 5 --threshold 7.2 --metrics output/demo/v7.json && python3 -c "import json; d=json.load(open('output/demo/v7.json')); print({k:d[k] for k in ('version','runs','keypoints_a','keypoints_b','matches','inliers','mean_reprojection_px','canvas_width','canvas_height','e2e_mean_ms','e2e_min_ms','timed_workspace_allocations')})"
  ```
  Chỉ chuột ngay vào thời gian chạy trung bình (~14–16 ms) và số lần cấp phát bộ nhớ bằng 0.
* **Lời thoại:**
  > Giờ nhóm chuyển sang phiên bản 7 trên GPU với hẳn 5 lượt đo liên tiếp sau lượt làm nóng. Như các bạn thấy, lệnh hoàn tất gần như ngay lập tức! Nhìn vào số liệu vừa xuất ra, thời gian chạy toàn trình từ lúc đưa ảnh lên GPU đến lúc nhận kết quả về chỉ còn khoảng **14 đến 16 mili-giây** mỗi lượt (trong benchmark của notebook là gần 14 mili-giây). Đặc biệt, số lần cấp phát bộ nhớ trong cả 5 lượt đo đều bằng **0**, chứng tỏ toàn bộ vùng nhớ tạm đã được chuẩn bị một lần và tái sử dụng hoàn toàn.

---

### Cảnh 11 — So sánh ảnh kết quả CPU và GPU (`08:45–10:00` | 1 phút 15 giây)
* **Thao tác màn hình:** Chạy nhanh cell phụ hiển thị 2 ảnh kết quả và bảng đối chiếu thông số cạnh nhau:
  ```python
  import json
  from PIL import Image
  from IPython.display import display
  v0 = json.load(open('output/demo/v0.json'))
  v7 = json.load(open('output/demo/v7.json'))
  print('Canvas:', (v0['canvas_width'], v0['canvas_height']), 'vs', (v7['canvas_width'], v7['canvas_height']))
  print('Matches/Inliers:', (v0['matches'], v0['inliers']), 'vs', (v7['matches'], v7['inliers']))
  print('Mean reprojection px:', round(v0['mean_reprojection_px'], 6), 'vs', round(v7['mean_reprojection_px'], 6))
  print('E2E mean ms:', round(v0['e2e_mean_ms'], 2), 'vs', round(v7['e2e_mean_ms'], 2))
  display(Image.open('output/demo/pano_v0.png'), Image.open('output/demo/pano_v7.png'))
  ```
  Rê chuột kiểm tra các vùng nối cầu, mặt sông trên 2 ảnh và đối chiếu các con số ở trên.
* **Lời thoại:**
  > Đặt hai bức ảnh panorama của CPU và GPU cạnh nhau: bằng mắt thường, cả khu vực cầu dây văng, tòa nhà xa lẫn mặt nước đều nối mượt mà như nhau, không có hiện tượng bóng đôi hay gãy hình. Nhìn lên các thông số đối chiếu: hai bản cho **cùng kích thước khung ảnh, cùng 181 cặp khớp và 165 điểm đúng**, sai số chiếu hình học gần như đồng nhất, trong khi thời gian xử lý rút từ hơn **2 giây xuống chỉ còn khoảng 14 mili-giây**.
  >
  > Có một điểm kỹ thuật nhóm muốn nói rõ: do từ phiên bản 4 trở đi bước trộn ảnh dùng số thực 32-bit thay vì 64-bit, một số rất ít điểm ảnh sát ranh giới làm tròn có thể chênh 1 mức sáng so với CPU. Vì vậy thay vì khẳng định cảm tính bằng mắt là giống nhau tuyệt đối, nhóm luôn dùng bộ kiểm thử tự động để đo chính xác độ lệch ở bước tiếp theo.

---

### Cảnh 12 — Chạy bộ kiểm thử tự động (`10:00–12:15` | 2 phút 15 giây)
* **Thao tác màn hình:** Chạy lệnh kiểm thử trên **Colab Terminal**:
  ```bash
  python3 src/check_final.py
  ```
  Khi terminal in từng dòng `PASS`, chỉ vào từng kết quả; sau đó kéo sang bảng kiểm chứng trong notebook (**Mục 3 — Kiểm tra hình học và CPU–GPU**) để nối mạch sang Phần 3.
* **Lời thoại:**
  > Để đảm bảo cả 7 phiên bản GPU không hề làm sai lệch thuật toán gốc, nhóm viết một bộ kiểm thử tự động chạy 4 lớp kiểm tra liên hoàn:
  > * Lớp thứ nhất kiểm tra từng phép toán nhỏ như chuyển ảnh xám, làm mờ, giải hệ phương trình bằng đối chiếu với thư viện chuẩn của Python.
  > * Lớp thứ hai tự tạo 4 cặp ảnh giả lập đã biết sẵn đáp án phép biến đổi (gồm dịch chuyển, xoay, thu phóng và nghiêng phối cảnh) để chắc chắn cả CPU lẫn GPU đều giải ra đúng phép biến đổi ban đầu, đồng thời kiểm tra từng bước trung gian giữa GPU và CPU.
  > * Lớp thứ ba kiểm tra riêng hai phiên bản 5 và 6 — vốn chỉ tối ưu cách cấp phát bộ nhớ và cách chia luồng — bắt buộc ảnh đầu ra và mọi kết quả trung gian phải **giống hệt phiên bản trước từng byte một**.
  > * Cuối cùng là kiểm tra các tình huống lỗi như ảnh một màu trơn hoặc gõ sai tham số dòng lệnh, đảm bảo chương trình đều từ chối an toàn trước khi ghép ảnh.
  >
  > Như trên màn hình, toàn bộ kiểm tra đều báo **PASS**. Ngay sau đây, nhóm mời thầy cô và các bạn chuyển hẳn vào notebook để xem kết quả phân tích đầy đủ trên toàn bộ bộ dữ liệu.

---

# PHẦN 3: KẾT QUẢ HIỆU NĂNG & PHÂN TÍCH (`12:15–19:30`)

### Cảnh 13 — Kết quả kiểm tra tính đúng đắn (`12:15–13:15` | 1 phút)
* **Thao tác màn hình:** Trong **`Group09_Final.ipynb`**, kéo tới **Mục 3 (`Phương pháp và tham số`)** → dừng ở bảng kết quả kiểm tra ngay bên dưới phần **Kiểm tra hình học và CPU–GPU**, sau đó lướt nhanh xuống phần kiểm tra trên ảnh thật ở **Mục 6.4 (V5), 6.5 (V6) và 6.6 (V7)**.
* **Lời thoại:**
  > Bắt đầu từ bảng kiểm tra trong **Mục 3**, trên 4 cặp ảnh giả lập chạy qua cả 7 phiên bản GPU, toàn bộ **28 trên 28 phép thử đều đạt chuẩn**. Sai số vị trí lớn nhất ở trường hợp xoay chỉ khoảng **2,23 pixel**, thấp hơn nhiều so với ngưỡng cho phép 6 pixel. Ở một trường hợp tịnh tiến thuần túy, bảng có ghi chú CPU và GPU chọn hai lần thử ngẫu nhiên khác nhau nhưng đạt cùng điểm số, nên kết quả chiếu thực tế vẫn khớp nhau tới mức gần như tuyệt đối.
  >
  > Khi kiểm tra sang **9 cấu hình ảnh thật ghép thành công nhân với 7 bản GPU** (tổng cộng **63 phép thử**, riêng cặp ban đêm cả CPU lẫn GPU đều từ chối an toàn nên xét ở phần sau), toàn bộ **63 trên 63 dòng đều đạt**. Mức sai lệch màu trung bình lớn nhất so với CPU chỉ là **0,0033 mức xám** trên thang 255 — tức chưa tới 1 phần trăm ngưỡng cho phép — và phiên bản 5 với 4, phiên bản 6 với 5 đều khớp nhau từng byte.

---

### Cảnh 14 — Phương pháp & quy chuẩn đo hiệu năng (`13:15–14:15` | 1 phút)
* **Thao tác màn hình:** Cuộn nhẹ lên phần chữ **Cách đo** và bảng **Tham số chung** ngay phía trên trong **Mục 3**. Chỉ chuột qua các ý về lượt làm nóng, 10 lượt đo và phần được tính vào tổng thời gian.
* **Lời thoại:**
  > Ngay ở phần **Cách đo của Mục 3**, nhóm thống nhất một quy chuẩn đo minh bạch: cả 8 phiên bản từ V0 đến V7 đều chạy trên **cùng một GPU Tesla T4, cùng một phiên làm việc và cùng một file chạy**. Mỗi bài đo luôn chạy 1 lượt làm nóng rồi đo liên tiếp **10 lượt** để lấy trung bình.
  >
  > Một nguyên tắc rất quan trọng là nhóm **không bao giờ chỉ lấy thời gian chạy thuần túy trên nhân GPU để khoe tốc độ**, mà luôn đo **thời gian toàn trình (End-to-End)** từ phía CPU: bao gồm cả công đoạn xin cấp phát bộ nhớ, gửi ảnh từ CPU lên GPU, chạy đủ 6 bước xử lý, tải kết quả về lại bộ nhớ máy chủ và các chi phí đồng bộ. Chỉ riêng việc đọc ghi file ảnh ra ổ cứng mới nằm ngoài phần đo này.

---

### Cảnh 15 — So sánh tốc độ tổng thể V0 đến V7 (`14:15–15:30` | 1 phút 15 giây)
* **Thao tác màn hình:** Bấm mục lục bên trái nhảy thẳng xuống **Mục 7 (`So sánh cuối cùng`)** → dừng ở bảng đầu tiên và **cặp biểu đồ tổng hợp** (trái là thời gian chạy, phải là mức tăng tốc).
* **Lời thoại:**
  > Kéo xuống **Mục 7 – So sánh cuối cùng**, đây là bảng tổng hợp và hai biểu đồ chính thức trên tất cả các cặp ảnh chuẩn ở 3 độ phân giải: 720p, 1080p và 4K. Ở phiên bản tối ưu cuối cùng **V7**:
  > * Với ảnh **4K**, thời gian trung bình giảm từ **8.642 ms** (hơn 8,6 giây) trên CPU xuống còn **40,35 ms**, đạt mức tăng tốc **214 lần** (`214.2×`).
  > * Với ảnh **1080p**, thời gian giảm từ **2.247 ms** xuống còn **15,46 ms**, tức nhanh hơn **145 lần** (`145.4×`).
  > * Với ảnh **720p**, thời gian giảm từ **1.073 ms** xuống khoảng **15 đến 16 ms** — ở mức này **V6 đạt 15,1 ms (nhanh hơn 71 lần)** và **V7 đạt 16,2 ms (nhanh hơn 66 lần)** do chút dao động ở các bước trước không đổi giữa hai bản.
  >
  > Có hai điểm nhóm muốn làm rõ để con số được khách quan nhất: thứ nhất, mức tăng tốc này được tính từ **trung bình cộng cả 3 cặp ảnh chuẩn** chứ không chọn riêng một cặp cao nhất (ở 4K, cặp tòa nhà và giảng đường đạt khoảng 221 đến 224 lần). Thứ hai, việc 4K tăng tốc 214 lần không có nghĩa GPU xử lý 4K nhanh hơn 720p — thực tế GPU ở 4K mất hơn 40 ms, chậm gần gấp 3 lần so với 720p — chỉ là thời gian của CPU phình to nhanh hơn rất nhiều khi ảnh lớn lên.

---

### Cảnh 16 — Phân tích thời gian từng bước & truyền dữ liệu (`15:30–17:00` | 1 phút 30 giây)
* **Thao tác màn hình:** Cuộn nhẹ xuống **bảng thứ hai và biểu đồ cột chồng ở Mục 7** (có thể mở lướt lại bảng của **Mục 4 – V0** để so điểm xuất phát). Chỉ chuột vào cột màu xanh của CPU V0 rồi sang phần màu cam truyền dữ liệu của GPU V7 ở 4K.
* **Lời thoại:**
  > Nhìn vào biểu đồ phân tách từng công đoạn ở **Mục 7**, bức tranh thay đổi rất rõ từ bản CPU gốc sang bản GPU cuối cùng. Ở bản tuần tự **V0**, bước 2 — dò và chọn điểm góc — chiếm tỷ trọng áp đảo: từ **55,5%** ở 720p tăng lên **63,8%** ở 1080p và gần **70%** ở 4K (tốn tới **6 giây** trên 8,6 giây). Đứng thứ hai là bước 6 biến đổi và trộn ảnh chiếm khoảng **16%**.
  >
  > Khi chuyển sang **V7 trên GPU ở 4K**, toàn bộ 6 bước tính toán cộng lại chỉ còn **25,8 mili-giây**: bước 1 giảm hơn 246 lần, bước 6 giảm gần **850 lần** (xuống còn 1,64 ms), và bước 2 giảm gần 400 lần (còn 15,1 ms). Lúc này, điểm đáng chú ý trên biểu đồ 4K lại nằm ở phần màu cam: **chi phí truyền ảnh qua lại giữa CPU và GPU** (gần 11 ms gửi lên và 3,5 ms tải về) đã vọt lên chiếm tới **gần 36% tổng thời gian**, trở thành nút thắt lớn thứ hai chỉ sau bước tìm góc. Trong khi ở ảnh nhỏ 720p, phần truyền ảnh rất nhỏ nên tính toán trên nhân GPU vẫn chiếm tới gần **88%**.

---

### Cảnh 17 — Lần dấu điểm nghẽn qua từng phiên bản với Nsight Systems (`17:00–18:15` | 1 phút 15 giây)
* **Thao tác màn hình:** Dùng mục lục bên trái cuộn nhanh qua **bảng đo Nsight `(a) Bottleneck`** ở đầu các mục **6.1 → 6.2 → 6.3 → 6.4 → 6.5 → 6.6** và bảng đo cuối của **V7**. Dừng chuột 3 giây tại dòng đứng hạng 1 ở mỗi bảng.
* **Lời thoại:**
  > Chuỗi tối ưu từ V1 đến V7 của nhóm không làm theo cảm tính mà được dẫn đường bởi công cụ **Nsight Systems** sau mỗi phiên bản:
  > * Ở **V1 (4K)**, bước sắp xếp điểm ảnh đứng đầu với **35,1%** thời gian GPU — đây là lý do ra đời **V2**.
  > * Đến **V2 (4K)**, hàm tính điểm góc bằng số thực 64-bit trồi lên đầu với **45,5%** — thúc đẩy **V3**.
  > * Đến **V3 (4K)**, bước trộn ảnh cũng dùng số thực 64-bit chiếm tới gần một nửa (**48,5%**) — tạo ra **V4**.
  > * Sang **V4 (4K)**, khi tính toán đã thu gọn hết cỡ, toàn bộ khâu **cấp phát bộ nhớ và chuẩn bị ảnh trả về** trồi lên chiếm **44,3% tổng thời gian chạy** (với 116 lần cấp phát/giải phóng mỗi lượt) — mở đường cho **V5**.
  > * Giải quyết xong bộ nhớ ở V5, nhìn vào ảnh nhỏ **720p**, hai bước bị giới hạn số lượng luồng lần lượt chiếm hạng 1: đầu tiên là bước **tạo bộ mô tả điểm** (**31,0%** ở V5 → làm **V6**), rồi đến bước **chọn mô hình RANSAC đơn luồng** (**19,5%** ở V6 → làm **V7**).
  > * Cuối cùng ở **V7 (4K)**, các bước nhẹ như làm mờ (**20,7%**) và dò góc (**15,7%**) trở thành những thành phần lớn nhất còn lại.
  >
  > Nhóm cũng xin lưu ý: toàn bộ số liệu profiling này lấy từ **Nsight Systems** theo dõi thời gian hàm và gọi API; nhóm không đo các chỉ số phần cứng sâu hơn bằng Nsight Compute.

---

### Cảnh 18 — Quy luật mở rộng theo độ phân giải (`18:15–19:30` | 1 phút 15 giây)
* **Thao tác màn hình:** Quay lại cuối **Mục 7**, chỉ vào bảng **Các trường hợp bản sau chậm hơn** và đoạn **Nhận xét so sánh cuối** ngay bên dưới.
* **Lời thoại:**
  > Tổng hợp ở cuối **Mục 7**, khi nâng độ phân giải từ 720p lên 1080p rồi 4K (tức số điểm ảnh tăng gấp **9 lần**), hai kiến trúc CPU và GPU mở rộng theo hai quy luật trái ngược nhau. Trên **CPU V0**, thời gian chạy tăng gần tỉ lệ thuận với diện tích ảnh, vọt từ hơn 1 giây lên hơn 8,6 giây.
  >
  > Ngược lại trên **GPU V7**, 3 bước giữa (tạo mô tả, ghép cặp và RANSAC) chỉ xử lý trên một số lượng cố định tối đa **2.000 điểm góc** và **2.000 giả thuyết**, nên tạo ra một "nền chi phí" ổn định khoảng **5 đến 8 mili-giây** bất kể ảnh lớn hay nhỏ. Nhờ vậy từ 720p lên 1080p, phần xử lý thêm trên GPU rất nhỏ nên thời gian chạy gần như đi ngang (**16,2 ms so với 15,5 ms**), trong khi CPU chậm đi hơn gấp đôi — giúp mức tăng tốc nhảy vọt từ **66× lên 145×**. Chỉ khi lên đến 4K với 8,3 triệu điểm ảnh, chi phí dò góc và gửi ảnh qua lại mới kéo V7 lên 40,35 ms.
  >
  > Bảng nhỏ ở trên cũng ghi nhận trung thực 9 trường hợp bản sau có trung bình hơi cao hơn bản trước: ở những cặp như V6 hay V2, thời gian nhanh nhất thực tế vẫn giảm, còn trung bình bị nhích lên là do dao động ngẫu nhiên giữa các lượt đo ở những bước không chỉnh sửa.

---

# PHẦN 4: CÁC TỐI ƯU CỐT LÕI & BÀI HỌC RÚT RA (`19:30–24:30`)

### Cảnh 19 — V2 (Gom góc trước khi sắp xếp) & V3 (Tính Harris bằng số nguyên) (`19:30–20:30` | 1 phút)
* **Thao tác màn hình:** Cuộn lên **Mục 6.1 (V2)** chỉ nhanh phần **Ý tưởng**, **Mã chính** và bảng **Tác động**; rồi cuộn xuống **Mục 6.2 (V3)** chỉ tương tự.
* **Lời thoại:**
  > Bước sang Phần 4, chúng em xin đi nhanh qua ý tưởng cốt lõi của 6 phiên bản tối ưu từ V2 đến V7 ngay trong **Mục 6**.
  >
  > Đầu tiên ở **Mục 6.1 (V2)**: bản V1 đưa toàn bộ hàng triệu điểm ảnh của mỗi tầng tháp đi sắp xếp, dù đại đa số chỉ là nền không phải góc. V2 thêm một bước chạy song song để **nén riêng những điểm góc hợp lệ về đầu mảng** rồi mới sắp xếp. Để kết quả không bị xáo trộn khi nhiều luồng ghi song song vào cùng mảng, khi hai điểm có điểm số bằng nhau thì nhóm lấy chính vị trí ảnh gốc để phân thứ tự — nhờ vậy kết quả giữ nguyên hoàn toàn tất định, giúp bước 2 ở 4K **nhanh hơn 2,1 lần**.
  >
  > Xuống **Mục 6.2 (V3)**: để bỏ nút thắt tính toán số thực 64-bit vốn rất chậm trên Tesla T4, nhóm nhận ra giá trị điểm ảnh chỉ từ 0 đến 255 và trọng số làm mượt là số nguyên nhỏ. Toàn bộ phép cộng bình phương độ dốc 7×7 có giá trị tối đa chỉ khoảng 266 triệu — nằm lọt trong kiểu **số nguyên 32-bit** mà không thể tràn số — và chỉ chia một lần duy nhất ở cuối bước. Nhờ thay đổi gọn gàng này, bước dò góc ở 4K **giảm thêm 3,4 lần** (xuống còn gần 13 ms) mà điểm số đầu ra khớp CPU tuyệt đối không sai một con số.

---

### Cảnh 20 — V4 (Trộn ảnh 32-bit) & V5 (Tái sử dụng vùng nhớ bền) (`20:30–21:15` | 45 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 6.3 (V4)** chỉ bảng tác động bước 6; rồi cuộn xuống **Mục 6.4 (V5)** dừng lại ở **bảng tách phần tiết kiệm (Workspace bền, lượt đo và warm-up)**.
* **Lời thoại:**
  > Ở **Mục 6.3 (V4)**, nhóm chuyển toàn bộ phép chiếu ngược, nội suy màu và tính trọng số hòa trộn ở bước 6 từ số thực 64-bit sang **32-bit**. Vì sai số tọa độ 32-bit nhỏ hơn rất nhiều so với một bước nhảy màu của điểm ảnh, bước ghép trộn ở 4K tăng tốc vọt **15,5 lần** (từ 23,8 ms xuống còn 1,54 ms), trong khi độ lệch màu trung bình trên ảnh thật chỉ chưa tới **0,0033 mức xám**.
  >
  > Khi mọi nhân GPU đã chạy nhanh, khâu xin cấp phát bộ nhớ trồi lên chiếm gần nửa thời gian. Ở **Mục 6.4 (V5)**, nhóm tổ chức một **vùng nhớ dùng chung bền vững**: cấp phát trọn gói một lần duy nhất ở lượt chạy đầu tiên rồi giữ lại dùng lại cho các lượt sau, đồng thời dùng bộ nhớ ghim cố định phía CPU để nhận ảnh kết quả về nhanh hơn. Bảng thống kê tại đây cho thấy ở 4K: thời gian chuẩn bị đầu ra phía CPU rơi từ hơn 20 ms về gần bằng 0, tốc độ tải ảnh về tăng gần gấp 3, số lần xin cấp phát mới trong các lượt đo bằng **0**, và kết quả vẫn **giống hệt V4 từng byte một**.

---

### Cảnh 21 — V6 (Mỗi nhóm 32 luồng/điểm góc) & V7 (RANSAC hợp tác) (`21:15–22:15` | 1 phút)
* **Thao tác màn hình:** Cuộn xuống **Mục 6.5 (V6)** chỉ phần **Ý tưởng** và **Tác động**, rồi cuộn xuống **Mục 6.6 (V7)** chỉ sơ bộ **Mã chính** (nhấn mạnh bước giải hệ 9×9 nhỏ vẫn giữ trên 1 luồng) và bảng **Tác động**.
* **Lời thoại:**
  > Hai tối ưu cuối cùng giải quyết bài toán ảnh kích thước nhỏ. Ở **Mục 6.5 (V6)**, vì mỗi ảnh chỉ giữ tối đa 2.000 điểm góc, cách làm cũ giao mỗi điểm cho 1 luồng không đủ lấp đầy GPU. V6 đổi sang **giao hẳn một nhóm 32 luồng (1 warp) cùng xử lý một điểm góc**: chia nhau quét vùng ảnh 31×31, trao đổi tổng trực tiếp trong thanh ghi để tính hướng xoay, rồi cả 32 luồng cùng lúc kiểm tra và đóng gói 256 bit mô tả. Bước 3 ở 720p lập tức **nhanh hơn 3,8 lần** và vẫn giữ đầu ra khớp từng byte so với V5.
  >
  > Cuối cùng ở **Mục 6.6 (V7)**, thay vì để một luồng duy nhất chạy vòng lặp chọn mô hình tốt nhất qua 2.000 giả thuyết RANSAC và hàng trăm cặp khớp, nhóm cho **mỗi nhóm 32 luồng chấm điểm song song một giả thuyết**, rồi cho **cả một khối 256 luồng hợp tác trên bộ nhớ chia sẻ** để tìm mô hình thắng cuộc, gom các cặp điểm đúng và cộng dồn ma trận phương trình. Riêng bước giải ma trận đối xứng **9×9** vốn rất nhỏ thì giữ lại chạy trên 1 luồng để tránh tốn chi phí đồng bộ thừa. Nhờ vậy bước 5 ở 1080p và 4K nhanh hơn **1,4 lần**, và ở 720p giảm từ 5,0 ms xuống còn 4,34 ms.

---

### Cảnh 22 — Phân tích ca thất bại ban đêm & giới hạn hệ thống (`22:15–23:15` | 1 phút)
* **Thao tác màn hình:** Cuộn xuống **Mục 8 (`Ảnh trước và sau khi ghép`)**, lướt nhanh 3 cặp ảnh đẹp rồi dừng lại tại tiểu mục **`Failure case: night_challenging`** — chỉ vào bảng so sánh 4 cặp và **ảnh ban đêm đã được tăng sáng 4 lần** ngay bên dưới.
* **Lời thoại:**
  > Dù tăng tốc hơn hai trăm lần, GPU không thể ghép thành công mọi loại ảnh. Kéo xuống **Mục 8**, ba cặp ảnh chuẩn đều ghép đẹp, còn ảnh một màu bị dừng đúng luật. Nhưng với cặp ảnh **mặt đường ban đêm**, cả CPU lẫn 7 bản GPU đều dừng ở bước tìm phép biến đổi hình học vì đường chân trời chiếu bị cắt ngang ảnh.
  >
  > Bảng so sánh và bức ảnh tăng sáng giúp nhìn rõ 3 nguyên nhân thực tế: thứ nhất, ảnh quá tối (độ sáng trung bình chỉ khoảng 21 trên 255 và chưa tới 1% điểm ảnh có độ tương phản rõ) khiến thuật toán chỉ bắt được vài chục đến hơn hai trăm điểm góc, còn toàn bộ mặt đường tối đều trống trơn; thứ hai, ánh đèn xe và vạch kẻ đường lặp lại làm chỉ còn 5 đến 9 cặp khớp nhiều nhiễu; thứ ba, hai ảnh được chụp từ hai lần quét panorama chiếu cong khác hướng nên không tồn tại một phép biến đổi phẳng chung — 5 điểm khớp đúng bị dồn cục chỉ vào **3 đến 5% diện tích ảnh**, làm ma trận bị suy biến. Đây là minh chứng rõ nhất rằng **tăng tốc bằng GPU không thể sửa được dữ liệu thiếu đặc trưng hay mô hình hình học không phù hợp**.

---

### Cảnh 23 — Bài học thực chiến & hướng phát triển (`23:15–24:00` | 45 giây)
* **Thao tác màn hình:** Cuộn xuống **Mục 9 (`Kết luận`)** → dừng ở các gạch đầu dòng **Bài học**, **Hạn chế** và bảng **Số liệu cho hướng tiếp theo** ở ngay cuối mục 9.
* **Lời thoại:**
  > Kéo xuống **Mục 9**, nhóm rút ra 4 bài học lớn từ đồ án này: luôn đo đạc bằng profiler trước để đánh trúng điểm nghẽn thật; kiểm soát chặt độ chính xác khi hạ từ 64-bit xuống số nguyên hoặc 32-bit; biết cách chuyển từ chia việc theo điểm ảnh sang chia theo nhóm luồng và khối khi dữ liệu bị giới hạn; và coi trọng quản lý bộ nhớ bền vững ngang với tối ưu phép tính.
  >
  > Về mặt hạn chế, thuật toán hiện tại dùng chung phép chiếu phẳng nên dễ có bóng đôi khi cảnh gần có chênh lệch độ sâu hoặc quét panorama chiếu cong; khâu trộn ảnh chưa bù sáng hay lọc vật chuyển động; và bộ ảnh 4K chuẩn hiện đang dùng là ảnh phóng to từ độ phân giải thấp hơn. Từ chính số đo của V7 ở 4K, nhóm xác định 4 hướng cải tiến tiếp theo chưa triển khai: dùng **bộ nhớ ghim cố định cho chiều gửi ảnh lên** (đang tốn hơn 27% thời gian ở 4K), tối ưu **bộ nhớ chia sẻ cho bước làm mờ ảnh** (kernel đứng đầu bảng 4K), chạy **hai luồng CUDA song song** cho ảnh trái và ảnh phải ở 3 bước đầu (đang chạy nối tiếp mất gần nửa tổng thời gian), cũng như song song hóa khâu đếm điểm góc và nâng cấp mô hình thích nghi cho cảnh đêm.

---

### Cảnh 24 — Kết luận tổng kết (`24:00–24:30` | 30 giây)
* **Thao tác màn hình:** Chỉ nhanh vào dòng kiểm tra cuối cùng ở **Mục 10** (tài liệu tham khảo & khai báo AI minh bạch), hoặc kéo nhanh lên **Cell đầu tiên của Notebook** hiển thị tên đề tài và danh sách 3 thành viên; giữ ổn định vài giây cuối.
* **Lời thoại:**
  > Tổng kết lại, Nhóm 09 đã hoàn thiện, kiểm chứng chặt chẽ và đánh giá toàn diện hệ thống ghép ảnh Panorama song song qua 8 phiên bản **từ V0 đến V7**. Tất cả mã nguồn đạt **28/28 phép thử giả lập**, **63/63 phép thử ảnh thật chuẩn**, và mang lại mức tăng tốc toàn trình **71 lần ở 720p (V6), 145 lần ở 1080p và 214 lần ở 4K (V7)** trên GPU Tesla T4. Toàn bộ mã nguồn, notebook và bảng số liệu đối chứng đều đã công khai trên GitHub kèm tài liệu tham khảo và phần khai báo AI rõ ràng. Nhóm 09 xin chân thành cảm ơn thầy cô và các bạn đã lắng nghe!
