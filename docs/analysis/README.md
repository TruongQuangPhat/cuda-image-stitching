# Phân tích V6/V7 sau khi nộp

Ba thí nghiệm sau khi nộp, đều nhằm trả lời: ở mỗi mức độ phân giải, V6 hay V7 nhanh hơn, và vì sao bảng nộp ở 720p lại xếp V6 trước V7. Báo cáo đầy đủ, kèm nhãn [ĐO]/[SUY LUẬN] cho từng khẳng định, nằm ở [`p2_p4_offset.md`](p2_p4_offset.md): Mục 1–4 là offset, Mục 5 là step5, Mục 6 là interleaved. Số đã nộp trong `Group09_Final.ipynb` không đổi. Cell `interleaved` của notebook đó chỉ đọc bảng và hình trong `step5/` và `interleaved/`, không chạy GPU.

```text
docs/analysis/
├── README.md
├── p2_p4_offset.md          # báo cáo chung cho cả ba thí nghiệm
├── offset/                  # phân tích Nsight và CSV của bản nộp
│   ├── fig_*.png
│   ├── numbers.json         # SHA-256 của các file nguồn trong output/final/
│   └── tables/step*.csv     # "T:tên" trong báo cáo
├── step5/                   # xung nhịp SM ở 720p ("S:tên")
│   ├── colab_step5_experiment.md, step5_experiment.ipynb
│   ├── colab_*.csv/json     # bảng do offset_experiment.py in ra trên Colab, chép nguyên
│   ├── table_*.csv, fig_step5_*.png, gpu_samples_filtered.csv
│   └── validity.json
└── interleaved/             # đo xen kẽ V6/V7 ở ba mức ("I:tên")
    ├── colab_interleaved_experiment.md, interleaved_experiment.ipynb
    ├── reference_outputs.json   # output của bản nộp, dùng để kiểm output trên Colab
    ├── colab_*.csv/json, table_*.csv, fig_interleaved_*.png, gpu_samples_filtered.csv
    └── validity.json
```

Mọi lệnh tái tạo chạy từ gốc repo. Các script chỉ đọc bản sao: zip được giải nén vào thư mục tạm, và SHA-256 của zip hoặc của file gốc được kiểm trước và sau khi chạy. Zip kết quả không được commit; đặt zip ở gốc repo trước khi chạy. Hai notebook Colab clone tag `results-interim`.

## 1. offset: độ lệch P2–P4 trong bản nộp

- **Câu hỏi:** P2–P4 của V6 và V7 dùng chung code và cho cùng output, vì sao ở 720p lại lệch nhau trong bảng nộp?
- **Kết luận:**
  - Trong bản nộp, P2–P4 ở 720p lệch +1.694 ms (+22.0%), lớn hơn mức P5 của V7 giảm (0.67 ms).
  - Độ lệch nằm ở thời gian chạy kernel, không ở khoảng GPU rảnh. P4 tăng +23.9% (1.293 → 1.602 ms) trong khi GPU bận ≥98.3% cửa sổ đo, và cùng một kernel trong cùng một trace chênh tới 1.92× giữa các lượt đo.
  - Đây là độ lệch giữa hai block đo, không phải tác động của code V7.
- **Dữ liệu:** `output/final/` của bản nộp (không có zip). SHA-256 từng file nguồn ghi ở `offset/numbers.json`.
- **Tái tạo:** không cần GPU; nsys chỉ dùng để export `.nsys-rep` sang SQLite.

  ```bash
  curl -sSfL -o nsys.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2025.6.3_2025.6.3.541-1_amd64.deb
  dpkg-deb -x nsys.deb nsysx
  python3 src/analyze_offset.py --nsys nsysx/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/nsys
  ```
- **Notebook Colab:** không có, vì phân tích chỉ đọc dữ liệu đã có.

## 2. step5: xung nhịp SM ở 720p

- **Câu hỏi:** Xung SM có giải thích được việc kernel chậm không? Warm-up dài hơn có loại được pha xung thấp không?
- **Kết luận:**
  - P4 tỉ lệ nghịch với xung SM: lệch tối đa 1.51% ở 18 mức xung, P4 × xung ≈ 1 436 MHz·ms.
  - Số tiến trình đo ở xung thấp là 17/120 với 1 warm-up, 3/120 với 20 warm-up và 0/120 với 120 warm-up.
  - Sau 120 warm-up, P2–P4 của V6 và V7 bằng nhau, và V7 nhanh hơn V6 0.950 ms E2E [CI 95% −1.051, −0.897].
- **Zip:** `offset_results.zip` (2 072 350 byte), SHA-256 `5e3ed82b2423a9116a911f48688793bcb56f5ca9d7147ad6582bb8e41deff8e5`. Đo trên Tesla T4 ở commit `f096eeb`: 20 vòng × 3 cặp × warm-up {1, 20, 120} × {V6, V7} = 360 tiến trình.
- **Tái tạo:** `python3 src/analyze_step5.py`
- **Notebook Colab:** [`step5/step5_experiment.ipynb`](step5/step5_experiment.ipynb); hướng dẫn ở [`step5/colab_step5_experiment.md`](step5/colab_step5_experiment.md).

## 3. interleaved: đo xen kẽ V6/V7 ở 720p, 1080p và 4K

- **Câu hỏi:** Khi đo V6 và V7 xen kẽ trong cùng một phiên, bản nào nhanh hơn ở từng mức?
- **Kết luận:**
  - Với 120 warm-up, V7 nhanh hơn V6 ở cả ba mức. Hiệu E2E V7 − V6 là −0.952 [−1.201, −0.919] ms ở 720p, −0.901 [−1.064, −0.816] ms ở 1080p và −0.973 [−1.283, −0.774] ms ở 4K.
  - P2–P4 của hai bản bằng nhau; phần chênh đến từ P5.
  - Ở 4K, phiên đo bị power cap như nhau cho hai bản: 120/120 tiến trình có lượt bị power cap, hiệu xung theo cặp có median 0 MHz.
- **Zip:** `results_interleaved.zip` (6 008 862 byte), SHA-256 `275276dc9eabb170788a9a6f9f7b8fddd6854fe0f5e2e60d7911cb68e133ca84`. Đo trên Tesla T4 ở commit `200071a`: 20 vòng × 3 mức × 3 cặp × {V6, V7} × warm-up {1, 120} = 720 tiến trình, trong 59.3 phút.
- **Tái tạo:** `python3 src/analyze_interleaved.py`
- **Notebook Colab:** [`interleaved/interleaved_experiment.ipynb`](interleaved/interleaved_experiment.ipynb); hướng dẫn ở [`interleaved/colab_interleaved_experiment.md`](interleaved/colab_interleaved_experiment.md).

## 4. Áp dụng vào bản đo lại V0–V7

- Giao thức 120 warm-up cho V1–V7 (V0 giữ 1 warm-up), trace Nsight chỉ gồm các lượt đo, đã được áp dụng cho lần đo lại V0–V7 ở commit `48ff73f`; kết quả nằm trong `Group09_Final.ipynb`. Hướng dẫn chạy: [`remeasure_colab.md`](remeasure_colab.md).
- `src/analyze_offset.py` và `analyze_interleaved.py --write-reference` đọc dữ liệu của bản nộp; sau lần đo lại, dữ liệu đó không còn ở `output/final/`.

## Script

| Script | Vai trò |
|---|---|
| `src/offset_experiment.py` | Đo trên Colab cho step5 và interleaved. Chạy tiếp được nếu bị ngắt. `--dry-run` tự kiểm trên dữ liệu giả, kể cả trường hợp ngắt giữa chừng rồi chạy tiếp. |
| `src/analyze_offset.py` | Ghi `offset/` từ `output/final/` |
| `src/analyze_step5.py` | Ghi `step5/` từ `offset_results.zip` |
| `src/analyze_interleaved.py` | Ghi `interleaved/` từ `results_interleaved.zip`. `--write-reference` ghi lại `interleaved/reference_outputs.json` từ `output/final/`. |
