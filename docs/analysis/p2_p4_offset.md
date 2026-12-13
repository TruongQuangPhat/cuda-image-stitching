# Độ lệch P2–P4 giữa V6 và V7 ở 720p: nằm ở đâu, do cơ chế gì

Nhánh `analysis/p2-p4-offset`. Báo cáo này chưa sửa notebook hay slide. Mỗi khẳng định đều có nhãn:
**[ĐO]** là có số, có file nguồn và lệnh tái tạo; **[SUY LUẬN]** thì ghi rõ dựa trên số nào.

**Tái tạo mọi số [ĐO] trong báo cáo** (đọc bản sao trong thư mục tạm; SHA-256 của file gốc được kiểm trước và sau, ghi ở `offset/numbers.json`):

```bash
# nsys chỉ dùng để export .nsys-rep sang SQLite; không cần GPU
curl -sSfL -o nsys.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2025.6.3_2025.6.3.541-1_amd64.deb
dpkg-deb -x nsys.deb nsysx
python3 src/analyze_offset.py --nsys nsysx/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/nsys
```

Bảng nằm ở `docs/analysis/offset/tables/`, hình ở `docs/analysis/offset/fig_*.png`. Trong báo cáo, "T:tên" là `docs/analysis/offset/tables/tên.csv`.

**Warm-up:** CSV không chứa lượt warm-up (CLI chỉ ghi 10 lượt đo). Trace Nsight gồm warm-up (lượt 0) và 10 lượt đo. **Mọi số Nsight trong báo cáo đã bỏ lượt 0**, trừ chỗ ghi rõ "kể cả warm-up".

**Quy chuẩn theo P4:** Một số con số được tính bằng cách quy về tốc độ GPU của từng lượt thông qua P4. Chúng dựa trên giả định rằng P2, P3 và P5 co giãn theo P4 với cùng hệ số ở cả hai bản, nên đều mang nhãn **[SUY LUẬN]**. Các số đo thô vẫn là số chính.

---

## 1. Kết luận

1. **Độ lệch nằm ở thời gian chạy kernel, không nằm ở khoảng GPU rảnh.**
   - [ĐO] P4 là stage gần như thuần GPU: GPU bận ≥98.3% cửa sổ đo trong cả 4 trace (T:step3_nsys_summary). Theo số thô, P4 cũng tăng +23.9% (1.293 → 1.602 ms), ngang với mức +22.0% của P2–P4.
   - [ĐO] Trong Nsight, P3 và P4 rảnh ≤2.7%. Từ lượt này sang lượt khác, 96–98% dao động của P2 đến từ thời gian kernel (3/4 trace).
   - [SUY LUẬN] Nếu P2, P3 co giãn tuyến tính theo P4 với cùng hệ số ở hai bản, thì riêng mức tăng của P4 đã dự đoán được +1.755 ms, so với +1.694 ms đo được. Khi đó P2 của hai bản chỉ còn chênh ≤0.019 ms mỗi cặp (T:step2_prediction_by_resolution, T:step2_speed_normalized). Giả định này được ủng hộ bởi R² = 0.984–0.998 ở 720p và r ≥ 0.95 giữa các kernel, nhưng bản thân nó không phải số đo.
2. **H3 được ủng hộ ở dạng sửa đổi:** cùng một kernel với cùng input chạy ở các mức tốc độ rời rạc, và mức thay đổi theo thời điểm.
   - [ĐO] **Đã bỏ warm-up.** Trong một trace, tổng thời gian của cùng một kernel trong một lượt **đo** chênh tới 1.92× ở 720p và 2.14× ở 4K giữa các lượt (kể cả warm-up là 1.97× và 2.14×). Lượt chậm nhất của mọi kernel đều là một trong các lượt đo 1–7.
   - [ĐO] Warm-up không phải lượt chậm nhất. Ở v6_large, warm-up có P4 bận 1.412 ms, trong khi lượt đo 1–2 có 1.921–1.922 ms.
   - [ĐO] Trong CSV, giữa hai lượt đo liền kề của cùng tiến trình có 25 bước nhanh lên (P4 giảm >2%), 2 bước chậm đi và 135 bước gần như không đổi. 12/18 tiến trình kết thúc nhanh hơn lúc bắt đầu (T:step2_step_direction).
   - [SUY LUẬN] Tốc độ GPU tăng dần qua nhiều lượt đo đầu, không chỉ qua một lượt warm-up. Hiện tượng này hợp với việc GPU tăng xung dần sau khi nghỉ. Mọi kernel đổi cùng nhau (r ≥ 0.95 với thời gian bận của P4 ở 68/74 cặp trace–kernel, T:step3_kernel_by_run).
   - [ĐO] Khối V7 ở 720p nằm ở mức chậm hơn: median P4 tăng 1.346 → 1.722 ms.
   - [SUY LUẬN] Cơ chế xung nhịp là chưa đo được, vì trace không có GPU metrics.
   - **Cập nhật sau thí nghiệm bước 5 (Mục 5, phiên Colab riêng):** [ĐO] P4 tỉ lệ nghịch với xung SM (lệch tối đa 1.5% ở 18 mức xung). Với 1 warm-up, 17/120 tiến trình đo khi xung còn thấp; với 120 warm-up thì không còn tiến trình nào, và P2–P4 của V6 và V7 bằng nhau (|hiệu median| ≤ 0.003 ms). Không có lý do hạ xung do công suất hay nhiệt.
3. **H2 bị bác bỏ.**
   - [ĐO] Với P2–P4 ở 720p, số lượt nằm ngoài 1.5×IQR là 0 ở cả hai bản. Median tăng +1.504 ms, sát với mức tăng của mean (+1.694 ms).
   - [ĐO] Độ lệch đến từ mức tốc độ của cả khối đo theo từng cặp, chứ không đến từ vài lượt vọt lên (school: Δmedian +2.856, Δmin +1.598 ms).
4. **H1 bị bác bỏ, xét như lời giải thích cho độ lệch.**
   - [ĐO] P3 và P4 không bị host giới hạn: GPU rảnh chỉ 2.3–2.7% và 1.0–1.3% cửa sổ ở 720p.
   - [ĐO] P2 có ~1 ms GPU rảnh do host đồng bộ (15–18% ở 720p). Con số này gần như giống nhau ở 4K (1.02–1.14 ms).
   - [ĐO] Từ lượt này sang lượt khác, 96–98% dao động của P2 đến từ thời gian kernel (3/4 trace).
   - [ĐO] Phía host chỉ gây vài đột biến riêng lẻ: 2 lượt Nsight của V7 có thời gian rảnh tăng thêm 0.8–1.3 ms, và 2 lượt CSV của V7 (building 1080p) có P2 tăng ~1 ms.

---

## 2. Bảng số

### Bước 0 — Kiểm kê dữ liệu

| Dữ liệu | Có / không | Ghi chú |
|---|---|---|
| `output/final/timings_v6.csv`, `timings_v7.csv` | Có, mỗi file 90 dòng | Có cột `session` (một session `24760363-…`) và `run` (1–10). **Không có thời điểm chạy.** Có 3 cặp × 3 mức; night_challenging thất bại (`failures_v*.json`). [ĐO] Thứ tự chạy lấy từ `final_support.measure` (src/final_support.py:561): lần lượt theo dòng của `inputs.csv`, mỗi dòng là một tiến trình gồm warm-up và 10 lượt. Thứ tự này là cột `seq` trong T:step2_runs_flagged. |
| Nsight 720p (small) | `v6_small`, `v7_small` (.nsys-rep, _stats.txt, .ppm.json) | school_standard. **Không có .sqlite**, nên báo cáo tự export từ bản sao bằng nsys 2025.6.3. |
| Nsight 1080p (medium) | **Không có** | Bước 3 và 4 không có số Nsight cho 1080p. |
| Nsight 4K (large) | `v6_large`, `v7_large` | school_standard. |
| GPU metrics (xung nhịp) trong trace | **Không có** | Lệnh profile dùng `--trace=cuda,nvtx,osrt` (`profiling/commands.json`), không có bảng `GPU_METRICS` (`numbers.json → gpu_metrics_in_trace`). |
| `metrics.json` theo cấu hình | Có, `output/final/<pair>/<res>/v<k>/metrics.json` | Giá trị `timings` trùng với CSV. Ví dụ school/720p/V7 lượt 1 có P2 = 7.30586 ms ở cả hai nơi. |

### Bước 1 — Điểm đồng bộ và số lần launch trong một lượt [ĐO]

Bảng đếm từ code, sau đó so với số lời gọi API thực tế trong cửa sổ của từng stage trên trace (T:step3_nsys_summary, cột `*_n`). Bốn trace khớp nhau. P2–P4 của V6 và V7 cùng code.

| Mục (mỗi lượt, 2 ảnh) | P2 | P3 | P4 | Nguồn code |
|---|---|---|---|---|
| Kernel của nhóm (`cudaLaunchKernel`) | **93**: mỗi ảnh có tầng 0 gồm 4 kernel (fast, harrisNms, compactCorners, candidates) và tầng 1–7 mỗi tầng 6 kernel (thêm blur, resize), tức 46 × 2; cộng countFeatures | **32**: 2 ảnh × 8 tầng × (blur + describeWarp) | **3**: matchBasic, reverseNearest, gather | `detection` src/cuda_stitching.cu:666, `description` :693, pipeline :795–806; `kLevels = 8` (src/params.h:6) |
| Kernel Thrust (`cudaLaunchKernelExC`) | **50** ở 720p, **74** ở 4K; 1080p không có trace | 0 | 0 | trace |
| `cudaMemsetAsync` | 16 | 0 | 0 | :680 |
| `cudaMemcpyAsync` D2H `candidate_count` vào biến host pageable | **16** (mỗi tầng một lần, host bị chặn) | 0 | 0 | :682–683 |
| `cudaMemcpyAsync` D2D | 2 | 0 | 0 | :690 |
| `cudaEventSynchronize` | **17**: 16 Timer quanh copy cộng 1 Timer của P2 | 1 | 1 | Timer :65–71 |
| `cudaStreamSynchronize` (`thrust::sort` với `thrust::cuda::par`) | **20**: 2 ảnh × (8 sort chỉ số + 2 sort feature) | 0 | 0 | `sortRange` :230–234, :689, :691 |
| Lời gọi host phải chờ GPU | **53** (16 + 17 + 20) | 1 | 1 | |

- [ĐO] Lệnh copy về bộ nhớ pageable thực tế chặn host. 18 lời gọi `cudaMemcpyAsync` trong P2 tốn 1.81 ms mỗi lượt ở 720p (~100 µs/lời gọi) và 9.7–12.5 ms ở 4K. Trong khi đó mỗi bản copy D2H trên GPU chỉ có median 1.66 µs (`profiling/v7_small_stats.txt`, bảng cuda_gpu_mem_time_sum). Thời gian còn lại là host chờ các kernel đứng trước.
- [ĐO] Theo API, mỗi lượt có 20 `cudaStreamSynchronize`, tốn 2.35/2.41 ms ở 720p (V6/V7) và 3.13/2.39 ms ở 4K.

### Bước 2 — Phân bố từng lượt [ĐO, nguồn T:step2_distribution, T:step2_deltas; hình `offset/fig_strip.png`]

**720p, gộp 3 cặp (30 lượt mỗi bản)**, đơn vị ms:

| Stage | Bản | median | IQR | min | max | mean | ngoài 1.5×IQR |
|---|---|---|---|---|---|---|---|
| P2 | V6 | 4.922 | 0.857 | 3.714 | 5.564 | 4.834 | 0 |
| P2 | V7 | 5.627 | 2.121 | 3.570 | 7.306 | 5.824 | 0 |
| P3 | V6 | 1.658 | 0.331 | 1.091 | 1.803 | 1.564 | 0 |
| P3 | V7 | 2.028 | 0.504 | 1.160 | 2.405 | 1.959 | 0 |
| P4 | V6 | 1.346 | 0.194 | 0.892 | 1.497 | 1.293 | 1 |
| P4 | V7 | 1.722 | 0.443 | 0.959 | 1.849 | 1.602 | 0 |
| P5 | V6 | 5.081 | 0.342 | 3.199 | 6.466 | 5.002 | 9 |
| P5 | V7 | 4.712 | 1.336 | 2.524 | 5.078 | 4.336 | 0 |
| E2E | V6 | 15.153 | 2.323 | 11.340 | 17.307 | 15.111 | 0 |
| E2E | V7 | 16.518 | 4.927 | 10.317 | 19.633 | 16.189 | 0 |
| P2–P4 | V6 | 7.885 | 1.178 | 5.759 | 8.789 | 7.691 | 0 |
| P2–P4 | V7 | 9.389 | 3.149 | 5.715 | 11.478 | 9.385 | 0 |

**P2–P4 theo mức, gộp 3 cặp** (ms):

| Mức | V6 median / min / mean | V7 median / min / mean | Δmedian | Δmin | Δmean |
|---|---|---|---|---|---|
| 720p | 7.885 / 5.759 / 7.691 | 9.389 / 5.715 / 9.385 | +1.504 | −0.045 | +1.694 |
| 1080p | 7.574 / 7.070 / 7.782 | 7.815 / 7.050 / 8.036 | +0.241 | −0.020 | +0.254 |
| 4K | 17.854 / 15.784 / 20.176 | 19.758 / 15.413 / 19.985 | +1.903 | −0.371 | −0.191 |

**P2–P4 ở 720p theo cặp** (Δ = V7 − V6, ms): school Δmedian +2.856, Δmin +1.598, Δmean +3.056; building +0.311 / −0.663 / +0.042; river +1.849 / +2.794 / +1.984.

**Kết luận cho H2:**
- [ĐO] Không lượt P2–P4 nào nằm ngoài 1.5×IQR ở 720p. Median tăng gần bằng mean (+1.504 so với +1.694 ms), nên độ lệch không do vài lượt vọt lên.
- [ĐO] Với school và river, cả median lẫn min đều tăng. Nghĩa là cả tiến trình dịch lên.
- [ĐO] Min gộp ở 720p không đổi (−0.045 ms) vì building V7 có 2 lượt chạm mức nhanh nhất (P4 0.959–0.960 ms, gần mức P4 nhanh nhất của V6 là 0.892 ms).

**Các mức tốc độ rời rạc** (`offset/fig_timeline_p4.png`, T:step2_runs_flagged):
- [ĐO] Trong một tiến trình, P4 nằm trên vài mức gần như cố định rồi nhảy bậc. Ví dụ school/720p: V6 có P4 = 1.38 ms ở lượt 1–7 và 0.90–0.91 ms ở lượt 8–10; V7 có 1.849 ms ở lượt 1–9 và 0.977 ms ở lượt 10.
- [ĐO] Có lượt đổi mức ngay giữa chừng. School V6 lượt 8 có P1 0.154 và P2 5.563 vẫn ở mức chậm, nhưng P3 1.113 và P4 0.911 đã ở mức nhanh.
- [ĐO] Script gắn cờ 15/180 lượt là lượt đổi mức, tức P1/P4, P3/P4 hoặc P6/P4 lệch >10% so với median của cặp. Các lượt này bị loại khỏi phép hồi quy.

**Tương quan giữa các stage theo lượt** [ĐO, T:step2_correlation]. Hệ số Pearson r tính trên log(P_k / median của nhóm), gộp mọi (cặp, bản), n = 60 mỗi mức:

| Mức | P2–P3 | P2–P4 | P3–P4 | P1–P4 | P4–P6 | P5–P6 |
|---|---|---|---|---|---|---|
| 720p | 0.867 | 0.870 | 0.994 | 0.633 | 0.998 | 0.998 |
| 1080p | 0.808 | 0.765 | 0.921 | 0.654 | 0.997 | 0.994 |
| 4K | 0.983 | 0.969 | 0.990 | 0.952 | 0.999 | 0.999 |

- [ĐO] Trong cùng một lượt, P2, P3, P4 cùng nhanh hoặc cùng chậm. Điều này cũng đúng với P5 và P6: P6 (renderFp32) có r = 0.997–0.999 với P4, và P5 là code khác nhau giữa hai bản.
- [SUY LUẬN] Vì một yếu tố chung tác động lên mọi stage của cùng lượt, kể cả stage có code khác nhau, độ lệch là của máy chứ không phải của một stage.
- [SUY LUẬN] P1 và P2 tương quan thấp hơn ở 720p/1080p. Điều này khớp với việc hai stage này có phần host cố định chiếm tỷ trọng lớn hơn, và với các lượt đổi mức giữa P1 và P3.

**Quy về tốc độ GPU qua P4** [SUY LUẬN, tính từ số [ĐO] trong T:step2_speed_normalized, T:step2_prediction_*; hình `offset/fig_p2_vs_p4.png`]. Giả định là P2 và P3 phụ thuộc tuyến tính vào P4 với cùng hệ số ở V6 và V7. Hệ số R² và các tỷ số median dưới đây là số đo, còn dự đoán và phần dư theo bản là suy luận từ giả định đó. P4 cùng code, cùng input và cùng output ở hai bản, và GPU bận ≥98.3% cửa sổ (Bước 3), nên P4 được dùng làm thước đo tốc độ GPU của từng lượt. Hồi quy P2 = a·P4 + b được fit cho từng (cặp, mức), gộp lượt của cả hai bản, bỏ các lượt đổi mức:

| 720p | P4 median V6 → V7 | P2/P4 median V6 → V7 | P3/P4 median V6 → V7 | fit P2 (R²) | phần dư P2 V6 / V7 |
|---|---|---|---|---|---|
| school | 1.382 → 1.849 | 3.979 → 3.916 | 1.223 → 1.253 | 3.68·P4 + 0.42 (0.997) | −0.019 / +0.019 ms |
| building | 1.327 → 1.400 | 3.624 → 3.613 | 1.225 → 1.237 | 3.35·P4 + 0.38 (0.984) | +0.013 / −0.011 ms |
| river | 1.495 → 1.722 | 3.344 → 3.269 | 1.169 → 1.178 | 3.06·P4 + 0.37 (0.998) | +0.006 / −0.005 ms |

| Mức | ΔP4 (đo) | ΔP2 đo / dự đoán từ ΔP4 | ΔP3 đo / dự đoán | **ΔP2–P4 đo / dự đoán** |
|---|---|---|---|---|
| 720p | +0.309 | +0.990 / +1.055 | +0.395 / +0.391 | **+1.694 / +1.755** |
| 1080p | +0.022 | +0.209 / +0.239 | +0.024 / +0.034 | +0.254 / +0.294 |
| 4K | −0.023 | −0.124 / −0.342 | −0.044 / −0.071 | −0.191 / −0.436 |

- [SUY LUẬN] Ở 720p, nếu giả định trên đúng thì mức tăng của P4 giải thích 1.755 / 1.694 = 104% độ lệch P2–P4.
- [SUY LUẬN] Cũng theo giả định đó, khi so ở cùng tốc độ GPU thì V7 không chậm hơn V6 ở P2 hay P3 (phần dư ≤0.019 ms).
- [SUY LUẬN] Hệ số chặn b = 0.37–0.42 ms ở 720p (số đo của phép fit) là phần P2 không co giãn theo tốc độ GPU.
- [SUY LUẬN] Phần b nhỏ hơn thời gian rảnh ~1 ms đo được bằng Nsight. Lý do: bản thân thời gian rảnh cũng co giãn một phần theo tốc độ (V6 720p: rảnh 0.86–0.91 ms ở lượt nhanh, 0.97–1.05 ms ở lượt chậm; T:step3_nsys_runs).
- [SUY LUẬN] Ở 4K, dự đoán lệch nhiều hơn (river/4K: đo +2.756, dự đoán +2.258 ms). Các lượt đổi mức vẫn nằm trong mean của 4K (8/60 lượt bị gắn cờ), còn hệ số a ở 4K lớn (11–12.5), nên sai số của P4 bị khuếch đại.
- [ĐO] 1080p/building có R² 0.552. Lý do: mọi lượt V6 có P4 ≈ 0.94 ms và V7 ≈ 1.01 ms, nên hồi quy thiếu độ trải. Thêm vào đó, 2 lượt V7 (7 và 10) có P2 6.286 / 6.498 ms so với ~5.36 ms ở các lượt khác, trong khi P3, P4, P6 vẫn bình thường (P4 1.014 / 1.012 ms). Đây là đột biến riêng của P2.

### Bước 3 — Tách kernel và khoảng rảnh trong Nsight [ĐO, T:step3_nsys_runs, T:step3_nsys_summary; hình `offset/fig_nsys_busy_idle.png`]

**Cách tách cửa sổ.** Bảng `CUDA_EVENT` trong trace có timestamp toàn 0, nên cửa sổ của mỗi Timer được dựng từ chuỗi 50 lời gọi `cudaEventRecord` mỗi lượt. Con số 50 khớp với code: 9 Timer cấp ngoài và 16 Timer quanh copy. Event được coi là chạy trên GPU lúc host đẩy lệnh, hoặc lúc lệnh GPU đứng trước nó xong, tùy cái nào muộn hơn.

- **Bận** là hợp các khoảng kernel, memcpy và memset trong cửa sổ. **Rảnh** là cửa sổ trừ bận. **Khoảng trống** là mọi đoạn GPU không chạy gì giữa hai lệnh, kể cả đầu và cuối cửa sổ.
- Ước lượng được kiểm lại bằng event của chính lần chạy nsys (`profiling/*.ppm.json`). |ước lượng − event| lớn nhất là 0.051 ms (P2 720p), 0.088 ms (P2 4K), ≤0.022 ms (P3) và ≤0.012 ms (P4).

**Lưu ý:** lần chạy Nsight là một khối riêng, khác khối đo thời gian, và có overhead của nsys. Bảng dưới chỉ so V6 với V7 trong cùng điều kiện Nsight, không trộn với số event của CSV. Số liệu là trung bình 10 lượt đo, bỏ warm-up.

| Trace | Stage | Cửa sổ (ms) | Bận (ms) | Rảnh (ms) | Rảnh % | Rảnh min–max (ms) | Số kernel | Số khoảng trống | TB / p95 khoảng trống (µs) | Phần dao động do bận / rảnh |
|---|---|---|---|---|---|---|---|---|---|---|
| v6_small | P2 | 6.373 | 5.407 | 0.966 | 15.2% | 0.855–1.052 | 143 | 177 | 5.5 / 26.0 | 96% / 4% |
| v7_small | P2 | 6.891 | 5.651 | 1.240 | 18.0% | 0.978–2.284 | 143 | 177 | 7.0 / 28.5 | 133% / −33% |
| v6_small | P3 | 1.894 | 1.850 | 0.044 | 2.3% | 0.028–0.054 | 32 | 32 | 1.4 / 1.5 | 98% / 2% |
| v7_small | P3 | 1.989 | 1.936 | 0.053 | 2.7% | 0.048–0.069 | 32 | 32 | 1.7 / 1.6 | 101% / −1% |
| v6_small | P4 | 1.475 | 1.460 | 0.015 | 1.0% | 0.011–0.019 | 3 | 3 | 5.1 / 15.8 | 100% / 0% |
| v7_small | P4 | 1.558 | 1.538 | 0.020 | 1.3% | 0.012–0.031 | 3 | 3 | 6.7 / 27.3 | 102% / −2% |
| v6_large | P2 | 18.087 | 16.944 | 1.142 | 6.3% | 0.917–1.615 | 167 | 201 | 5.7 / 27.2 | 98% / 2% |
| v7_large | P2 | 14.299 | 13.283 | 1.016 | 7.1% | 0.945–1.114 | 167 | 201 | 5.1 / 25.3 | 97% / 3% |
| v6_large | P3 | 3.932 | 3.887 | 0.045 | 1.1% | 0.030–0.074 | 32 | 32 | 1.4 / 1.7 | 99% / 1% |
| v7_large | P3 | 3.121 | 3.081 | 0.040 | 1.3% | 0.029–0.057 | 32 | 32 | 1.2 / 1.2 | 99% / 1% |
| v6_large | P4 | 1.358 | 1.337 | 0.020 | 1.5% | 0.012–0.035 | 3 | 3 | 6.7 / 26.5 | 99% / 1% |
| v7_large | P4 | 1.101 | 1.083 | 0.018 | 1.7% | 0.011–0.029 | 3 | 3 | 6.1 / 21.1 | 99% / 1% |

"Phần dao động" là cov(x, cửa sổ) / var(cửa sổ), tính qua 10 lượt; phần bận và phần rảnh cộng lại bằng 100%. Ở v7_small, phần rảnh âm vì 2 lượt có thời gian rảnh tăng vọt (lượt 9: 2.284 ms, lượt 10: 1.769 ms) lại rơi vào lúc kernel đang nhanh.

**V7 − V6 trong khối Nsight ở 720p, P2+P3+P4:**
- [ĐO] Cửa sổ tăng 9.742 → 10.438 ms (+0.696 ms, +7.1%). Phần bận tăng 8.717 → 9.125 ms (+0.408 ms, +4.7%). Phần rảnh tăng 1.025 → 1.313 ms (+0.288 ms).
- [ĐO] Phần tăng của thời gian rảnh đến từ lượt 9–10 của V7: thời gian rảnh của P2 ở 8 lượt còn lại trung bình 1.043 ms, so với 0.966 ms của V6.
- [SUY LUẬN] Câu "Nsight lệch 4%, event lệch 22%" đặt cạnh nhau hai khối đo khác nhau. Trong cùng khối Nsight, event lệch +7.1% và kernel/bận lệch +4.7%. Các con số này chỉ cho biết khối Nsight ít chênh tốc độ hơn khối CSV.

**API phía host mỗi lượt, trong cửa sổ P2** (V6 / V7):

| | 720p | 4K |
|---|---|---|
| `cudaLaunchKernel` | 93 lời gọi, 0.423 / 0.542 ms | 93 lời gọi, 0.498 / 0.460 ms |
| `cudaLaunchKernelExC` (Thrust) | 50 lời gọi, 0.252 / 0.322 ms | 74 lời gọi, 0.434 / 0.393 ms |
| `cudaEventSynchronize` | 17 lời gọi, 1.118 / 1.162 ms | 17 lời gọi, 0.988 / 0.830 ms |
| `cudaStreamSynchronize` | 20 lời gọi, 2.345 / 2.410 ms | 20 lời gọi, 3.130 / 2.389 ms |
| `cudaMemcpyAsync` | 18 lời gọi, 1.809 / 1.811 ms | 18 lời gọi, 12.465 / 9.717 ms |

- [ĐO] Ở 720p, thời gian launch của V7 lớn hơn của V6 chủ yếu vì lượt 9–10 (P2 `cudaLaunchKernel` 0.934 / 0.818 ms so với 0.40–0.54 ms ở các lượt khác). Đây cũng là hai lượt có thời gian rảnh tăng vọt.
- [SUY LUẬN] Hai lượt này là đột biến phía host: launch chậm cộng với khoảng trống dài hơn. Chúng không lặp lại ở các lượt khác.

**Cùng kernel, cùng input, khác lượt** [ĐO, T:step3_kernel_by_run; các cột `max_over_min` bỏ warm-up, `max_over_min_incl_warmup` kể cả warm-up]:

| Trace | max/min, 10 lượt đo | max/min kể cả warm-up | P4 bận khi warm-up | P4 bận, lượt đo min–max | Lượt đo chậm nhất của các kernel |
|---|---|---|---|---|---|
| v6_small | 1.57–1.92× | 1.59–1.97× | 1.685 ms | 0.936–1.685 ms | đều thuộc lượt 1–7 |
| v7_small | 1.45–1.68× | 1.47–1.79× | 1.733 ms | 1.081–1.734 ms | đều thuộc lượt 1–7 |
| v6_large | 1.66–2.14× | 1.66–2.14× | 1.412 ms | 0.995–1.922 ms | đều thuộc lượt 1–2 |
| v7_large | 1.14–1.31× | 1.16–1.49× | 1.228 ms | 0.991–1.212 ms | đều thuộc lượt 1–4 |

- [ĐO] Ở 720p, warm-up chạy cùng mức chậm với lượt đo 1–7 (P4 bận 1.685 so với 1.685 ms). Ở v6_large, warm-up còn nhanh hơn lượt đo 1–2. Như vậy hệ số 1.9–2.1× không đến từ warm-up.

Chi tiết theo trace (10 lượt đo):
- v6_small: 1.57–1.92×. Kernel một luồng cũng đổi: countFeatures 0.698 → 1.157 ms (1.66×), gather 0.303 → 0.537 ms (1.77×).
- v6_large: 1.66–2.14×. v7_small: 1.45–1.68×. v7_large: 1.15–1.31×.
- r với thời gian bận của P4 ≥ 0.95 cho mọi kernel, trừ grayscale (0.76 ở v6_small, 0.91 ở v6_large) và các kernel P5/P6 của v7_small (0.80–0.82, do lượt 7 đổi mức giữa P4 và P5).

**H3:**
- [ĐO] Toàn bộ GPU chạy chậm hoặc nhanh cùng một hệ số cho mọi kernel, kể cả kernel `<<<1,1>>>`.
- [SUY LUẬN] Kernel một luồng như countFeatures hay gather bị giới hạn bởi độ trễ lệnh, nên nó co giãn đúng theo xung nhịp SM. Điều này hợp với giả thuyết xung SM thay đổi. Tuy vậy trace không có GPU metrics, nên H3 chưa được chứng minh trực tiếp (Mục 3).

### Bước 4 — Đối chiếu theo độ phân giải [ĐO + SUY LUẬN; T:step4_resolution]

| Mức | Rảnh trong P2–P4, Nsight V6 / V7 | Δ(P2–P4) CSV V7 − V6 | ΔP4 CSV (thước tốc độ) |
|---|---|---|---|
| 720p | 10.5% (1.025 ms) / 12.6% (1.313 ms) | +1.694 ms (**+22.0%**) | **+23.9%** |
| 1080p | không có trace | +0.254 ms (+3.3%) | +2.1% |
| 4K | 5.2% (1.208 ms) / 5.8% (1.074 ms) | −0.191 ms (−0.9%) | −1.8% |

- [ĐO] Đúng như H1, tỷ lệ rảnh cao nhất ở 720p. Nhưng lượng rảnh tuyệt đối gần như bằng nhau ở hai mức: 1.0–1.3 ms ở 720p, 1.1–1.2 ms ở 4K.
- [ĐO] Ở cả ba mức, độ lệch tương đối của P2–P4 đi theo độ lệch của P4: +22.0 / +23.9%, +3.3 / +2.1%, −0.9 / −1.8%.
- [SUY LUẬN] Độ lệch lớn nhất ở 720p không phải tính chất của độ phân giải. Hai khối V6 và V7 ở 720p chỉ tình cờ gặp những mức tốc độ GPU khác nhau nhất. Trong `offset/fig_timeline_p4.png`, các tiến trình 720p của V7 (school, river) nằm ở những mức P4 cao nhất của khối đó.
- [ĐO] Với 4K, mean P2–P4 lệch −0.9% nhưng median lệch +1.903 ms. Ở mức này cả hai khối có nhiều mức tốc độ xen nhau (IQR của P2–P4: 8.075 / 4.603 ms).

---

## 3. Những gì chưa chứng minh được (cần bước 5)

Đã có số cho ý 1 và một phần ý 2 ở Mục 5.6; phần dưới giữ nguyên như trước khi chạy.

1. **Nguyên nhân làm GPU đổi mức tốc độ** (xung SM, xung bộ nhớ, giới hạn công suất hay nhiệt) **chưa đo được**: trace không có GPU metrics, và session cũng không ghi nvidia-smi.
   - [SUY LUẬN] Xung SM là khả năng lớn nhất, vì kernel một luồng co giãn cùng hệ số với kernel nhiều luồng.
2. **Vì sao mỗi tiến trình thường giữ một mức suốt 10 lượt rồi đổi ở thời điểm bất kỳ** là chưa rõ. Không có thời điểm chạy trong CSV, nên không đối chiếu được với điều kiện máy.
3. **Nguồn gốc các đột biến phía host** chưa được tìm, dù phần trên đã cho thấy chúng không tạo ra độ lệch của cả khối. Các đột biến gồm: rảnh +0.8–1.3 ms ở 2 lượt Nsight V7 720p, và P2 +0.93 / +1.13 ms ở 2 lượt CSV V7 1080p/building. Bảng `SCHED_EVENTS` và `OSRT_API` trong trace chưa được xem.
4. **Hệ quả cho các so sánh khác của notebook** chưa được kiểm.
   - [ĐO] Số chính vẫn là số đo thô: ở 720p, mean P5 giảm 5.00 → 4.34 ms (−13.3%).
   - [SUY LUẬN] Nhận xét phụ: nếu quy về tốc độ qua P4 (giả định P5 co giãn theo P4), median P5/P4 giảm 3.674 → 2.735 (−25.6%). Nếu giả định đúng, số thô đang đánh giá thấp mức lợi của V7 ở P5 tại 720p. Con số −25.6% không nên thay số đo thô.

**Thí nghiệm bổ sung:** thiết kế và chỗ điền số ở Mục 5. Chạy trên Colab bằng notebook `docs/analysis/step5/step5_experiment.ipynb` (Run all); bản văn bản của các cell ở `docs/analysis/colab_offset_experiment.md`.

- **cudaDeviceScheduleBlockingSync:** mình không tìm thấy biến môi trường nào của CUDA runtime đặt được cờ này. Muốn có nó phải sửa code, gọi `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` trước lời gọi CUDA đầu tiên, ví dụ ở đầu `cudaEnvironment()` trong src/cuda_stitching.cu. Theo yêu cầu, mình **chưa sửa**.
  - [SUY LUẬN] Thí nghiệm này chỉ cần nếu muốn kiểm phần ~1 ms rảnh của P2; với độ lệch giữa hai khối thì không cần, vì phần rảnh đó không tạo ra độ lệch.

---

## 4. Đề xuất văn bản

Bản trước thí nghiệm bước 5. Bản dùng số của thí nghiệm ở Mục 5.7.

**Thay đoạn giải thích trong Nhận xét V7:**

> Ở 720p, P2–P4 của V7 tăng từ 7.691 lên 9.385 ms (+22.0%) dù V6 và V7 có cùng code và cho cùng output ở ba stage này. P4 là stage mà GPU bận ≥98% cửa sổ đo theo Nsight, và nó cũng tăng 23.9% (1.293 → 1.602 ms); trong khi đó P3 và P4 rảnh không quá 2.7% cửa sổ, nên phần tăng nằm ở thời gian chạy kernel chứ không ở khoảng GPU chờ host. Trong Nsight, sau khi bỏ lượt warm-up, cùng một kernel với cùng input vẫn chạy chậm hơn tới 1.9× (720p) và 2.1× (4K) ở các lượt đo đầu so với các lượt sau. Trong dữ liệu đo, giữa hai lượt liền kề có 25 bước nhanh lên và chỉ 2 bước chậm đi; khối đo V7 ở 720p nằm ở mức chậm hơn (median P4 1.346 → 1.722 ms), còn ở 4K hai khối gần nhau nên P2–P4 chỉ lệch −0.9%. Vì vậy chênh lệch P2–P4 giữa V6 và V7 ở 720p đến từ tốc độ GPU khác nhau giữa hai khối đo, không đến từ code.

**Một dòng cho slide 13:**

> P2–P4 của V7 tăng +22% ở 720p vì GPU chạy chậm hơn trong khối đo đó: P4, stage gần như thuần GPU và cùng code ở hai bản, cũng tăng +24%.

---

## 5. Thí nghiệm bước 5

Một phiên Colab mới, chạy riêng sau khi nộp. **Số ở mục này không thay bất kỳ số nào đã nộp trong notebook Final**; chúng chỉ dùng để kiểm cơ chế.

**Tái tạo mọi số [ĐO] ở mục này:**

```bash
# offset_results.zip (tải về từ Colab) đặt ở gốc repo; output/final/ của bản nộp dùng làm số tham chiếu (chỉ đọc)
sha256sum offset_results.zip   # 5e3ed82b2423a9116a911f48688793bcb56f5ca9d7147ad6582bb8e41deff8e5
python3 src/analyze_step5.py
```

Script giải nén zip vào thư mục tạm, kiểm SHA-256 của zip trước và sau (ghi ở `step5/validity.json`), rồi ghi bảng và hình vào `docs/analysis/step5/`. Trong mục này, "S:tên" là `docs/analysis/step5/tên.csv`. Các file `S:colab_*` là bảng do `offset_experiment.py` in ra trên Colab, chép nguyên. `S:gpu_samples_filtered` là log nvidia-smi, thêm cột thời gian tương đối và tiến trình đang chạy.

- SHA-256 của `offset_results.zip` (2 072 350 byte): `5e3ed82b2423a9116a911f48688793bcb56f5ca9d7147ad6582bb8e41deff8e5`, không đổi sau khi chạy phân tích.

### 5.1 Thay đổi code để chạy thí nghiệm

- CLI có thêm `--warmups N` (src/pipeline.cpp). Mặc định là 1, đúng như trước. Lượt warm-up đầu tiên vẫn được ghi là `cold_e2e_ms`. Các warm-up thêm không được đo, và metrics ghi `"warmups": N`.
- `final_support.Runner.pair(..., warmups=1)` chỉ truyền `--warmups` khi N ≠ 1. Vì vậy lệnh đã chạy cho số nộp giữ nguyên.
- [ĐO] Mặc định không đổi output. Mình build CPU (g++, cùng cờ với `Runner.build(gpu=False)`) cho cả `main` (worktree) và nhánh này, rồi chạy `--version 0 --runs 2 --threshold 3.6 --trace` trên một cặp ảnh cắt từ `output/final/school_standard/medium/v7/panorama.png` (960×540, lệch 400 px):
  - Với `main`, nhánh mặc định và nhánh `--warmups 1`: panorama (SHA-256 `5a9cd52d38689004…`) và `trace.json` (`d10e52a6feee45f9…`) trùng nhau. Mọi trường của metrics.json ngoài `timings`, `e2e_mean_ms`, `e2e_min_ms` và `cold_e2e_ms` cũng trùng, cùng thứ tự khóa.
  - Với `--warmups 3`, chỉ trường `warmups` khác.
- [ĐO] `python3 src/check_final.py --cpu-only` đạt, kể cả ca mới `--warmups 0`, ca này bị từ chối với "--warmups must be at least 1".
- [ĐO] `runner.pair(..., warmups=3)` trả về `warmups = 3` với 2 lượt đo, còn mặc định trả về `warmups = 1`.

### 5.2 Thiết kế (đặt trước khi chạy)

- **Phạm vi:** 20 vòng × 3 cặp 720p × warm-up {1, 20, 120} × {V6, V7} = **360 tiến trình**. Mỗi tiến trình gồm N warm-up và 10 lượt đo, như notebook.
- **Thứ tự:** trong mỗi vòng, ba mức warm-up chạy xen kẽ theo từng cặp, để cùng chịu điều kiện máy như nhau. Thứ tự V6/V7 đảo kiểu ABBA giữa các vòng.
- **Ghi log:** nvidia-smi ghi `clocks.sm, clocks.mem, temperature.gpu, power.draw, pstate, utilization.gpu` và lý do hạ xung (`clocks_event_reasons.active`, hoặc tên cũ `clocks_throttle_reasons.active`) mỗi 100 ms. Tải CPU lấy từ `/proc/stat` và `/proc/loadavg`, cũng mỗi 100 ms.
- **Ghép xung với từng lượt:** thời điểm của lượt k được ước lượng bằng mtime(metrics.json) trừ tổng E2E của các lượt sau nó. Mỗi lượt được ghép với mẫu nvidia-smi gần nhất trong phạm vi ±100 ms; cột `sample_gap_ms` ghi khoảng cách giữa hai mốc.
  - [SUY LUẬN] Ở 720p một lượt dài ~15–17 ms (median E2E ở Bước 2), nên một mẫu 100 ms phủ khoảng 5–6 lượt. Bảng (a) và (b) vì thế chỉ có độ phân giải cỡ vài lượt. Số đo thực tế ở 5.4 (a).
- **Độ dài warm-up:** [SUY LUẬN] Ở 720p, 20 warm-up mất khoảng 0.3–0.4 s và 120 warm-up khoảng 1.8–2.0 s (mỗi lần 15–17 ms). Trong Nsight, pha chậm kéo dài đến lượt đo 7, tức khoảng 8 lần chạy kể cả warm-up. Mức 120 dùng để kiểm trường hợp pha chậm phụ thuộc thời gian chứ không phụ thuộc số lần chạy.
- **Kết quả:** `output/offset_experiment/default_w1-20-120/` gồm `runs.csv`, `gpu_samples.csv`, `cpu_samples.csv`, `corr_clock_p4.csv`, `run_order.csv`, `paired_diff.csv` và `summary.json`.

### 5.3 Kiểm tra tính hợp lệ của dữ liệu [ĐO, `step5/validity.json`]

**Kết luận: dữ liệu hợp lệ, không có vấn đề nghiêm trọng.**

- **GPU:** Tesla T4, driver 580.82.07, CUDA 13.0 (theo `nvidia-smi -q`; metrics ghi runtime và driver API 13000). Commit chạy: `f096eeb`. Thời gian đo: 9.49 phút.
- **Số tiến trình:** đủ 360/360, mỗi tiến trình 10 lượt đo (3600 dòng trong runs.csv). Không thiếu, không lỗi: mọi metrics.json có `success = true`. Mọi tiến trình dùng cùng một binary (1 hash).
- **Mức warm-up và thứ tự:** trường `warmups` trong metrics.json khớp tên thư mục ở cả 360 tiến trình. Thứ tự bắt đầu của 360 tiến trình trùng đúng thiết kế: vòng 1..20, rồi cặp school → building → river, rồi warm-up 1 → 20 → 120, với V6/V7 ở vòng lẻ và V7/V6 ở vòng chẵn.
- **Output đúng:** cả 360 tiến trình có keypoint A/B, số match, inlier, số vòng RANSAC, ma trận H (so từng phần tử), kích thước canvas và SHA-256 của panorama trùng với `output/final/<cặp>/small/v6|v7` của bản nộp. V6 và V7 cho cùng keypoint và match ở cả ba cặp. Hash ảnh nguồn trong inputs.csv của phiên này trùng với bản nộp.
- **Log nvidia-smi:**
  - 4 501 mẫu trong 568.2 s, phủ toàn bộ phiên.
  - Chu kỳ thực tế: median 122 ms (đặt 100 ms), trung bình 126 ms, p95 145 ms, lớn nhất 215 ms. Có 1 khoảng > 200 ms và 0 khoảng > 250 ms.
  - Có trường lý do hạ xung: `clocks_event_reasons.active`.
  - Mọi lượt đo đều ghép được với một mẫu trong ±100 ms (0 lượt thiếu). Khoảng cách tới mẫu gần nhất: median 31.2 ms, lớn nhất 98.4 ms.

### 5.4 Kết quả

Điều kiện: pstate gặp trong log là P0 (4 495 mẫu) và P8 (6 mẫu). Lý do hạ xung: `0x0` (không có lý do nào) ở 4 492 mẫu và `0x1` ở 9 mẫu. Nhiệt độ 51–81 °C, công suất 10.2–67.4 W (giới hạn 70 W). Ngưỡng "xung thấp" dưới đây là dưới 1590 MHz, mức cao nhất gặp trong phiên.

#### (a) Tương quan xung SM với P4 theo từng lượt [ĐO, S:table_a_corr, S:colab_corr_clock_p4]

| warm-up | n lượt (tiến trình) | Spearman trong (cặp, bản) | Spearman gộp | Pearson gộp | Spearman(SM, P2) | Spearman(tải CPU, P2) | clocks.sm min–max (MHz) | lượt xung < 1590 (tiến trình) | lượt P4 cao: tổng / lúc xung < 1590 | sample_gap_ms median / max |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1200 (120) | −0.539 | −0.531 | −0.782 | −0.492 | +0.428 | 990–1590 | 153 (17) | 139 / 130 | 32.9 / 80.1 |
| 20 | 1200 (120) | −0.148 | −0.087 | −0.429 | −0.138 | +0.362 | 1290–1590 | 11 (3) | 8 / 5 | 30.0 / 83.7 |
| 120 | 1200 (120) | không xác định (xung không đổi) | không xác định (xung không đổi) | không xác định (xung không đổi) | không xác định (xung không đổi) | +0.375 | 1590–1590 | 0 (0) | 0 / 0 | 31.1 / 98.4 |

- "Spearman trong (cặp, bản)" là định nghĩa đặt trước ở 5.2 và trùng với `S:colab_corr_clock_p4`: hạng được tính trong từng (cặp, bản). "Gộp" tính trên cả 1 200 lượt của mức warm-up đó.
- "P4 cao" là P4 lớn hơn 1.05 × median P4 của cùng (cặp, bản) trong cả phiên. Ngưỡng này **mình đặt sau khi xem số**, chỉ để đếm.
- Ở warm-up 120 xung không đổi (1590 MHz ở mọi lượt), nên tương quan với xung không xác định.
- **Độ phân giải thời gian:** một lượt dài ~10.5–10.7 ms (median E2E theo mức warm-up: 10.736 / 10.576 / 10.533 ms). Một chu kỳ nvidia-smi 122 ms vì thế phủ khoảng 11 lượt, và median mỗi tiến trình chỉ được ghép với 2 mẫu khác nhau. Xung gán cho từng lượt thực chất là xung của cả đoạn ~120 ms quanh lượt đó. Vì vậy vài lượt nằm xa đường cong trong hình phân tán, ví dụ P4 0.89 ms ở 1110 MHz.

**P4 theo từng mức xung** [ĐO, S:table_a_clock_levels; mọi mức warm-up gộp]. "P4 tương đối" là P4 chia cho median P4 của cùng (cặp, bản) ở 1590 MHz. Hàng cuối là giá trị nếu P4 tỉ lệ nghịch đúng với xung.

| clocks.sm (MHz) | 990 | 1020 | 1110 | 1185 | 1200 | 1245 | 1260 | 1290 | 1305 | 1320 | 1335 | 1380 | 1395 | 1470 | 1485 | 1515 | 1545 | 1560 | 1590 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| số lượt | 4 | 10 | 10 | 10 | 5 | 14 | 6 | 12 | 14 | 20 | 7 | 5 | 9 | 6 | 10 | 2 | 7 | 13 | 3436 |
| P4 tương đối (đo) | 1.630 | 1.540 | 1.412 | 1.357 | 1.310 | 1.264 | 1.254 | 1.225 | 1.212 | 1.196 | 1.183 | 1.150 | 1.141 | 1.084 | 1.070 | 1.057 | 1.032 | 1.022 | 1.000 |
| 1590 / clocks.sm | 1.606 | 1.559 | 1.432 | 1.342 | 1.325 | 1.277 | 1.262 | 1.233 | 1.218 | 1.205 | 1.191 | 1.152 | 1.140 | 1.082 | 1.071 | 1.050 | 1.029 | 1.019 | 1.000 |

- [ĐO] Ở cả 18 mức xung dưới 1590 MHz, P4 tương đối lệch khỏi 1590 / clocks.sm tối đa 1.5% (1.51%, ở 990 MHz). 99.1% trong 3 600 lượt có P4 × clocks.sm nằm trong ±5% của median 1 436 MHz·ms (89.6% với 164 lượt xung thấp).

Hình: `step5/fig_step5_p4_vs_clock.png` (phân tán P4 theo xung, màu theo warm-up, kèm đường P4 = 1436 / clocks.sm).

#### (b) Theo thứ tự lượt trong tiến trình [ĐO, S:table_b_run_order, S:table_b_steps, S:colab_run_order]

Mỗi ô gộp V6 và V7 (120 tiến trình), trừ hai cột E2E (60 tiến trình mỗi cột). Cột "trung bình" được thêm vì median xung là 1590 ở mọi vị trí lượt.

**Warm-up 1**

| lượt | SM median (MHz) | SM trung bình | P4 median (ms) | P4 trung bình | E2E median V6 (ms) | E2E median V7 (ms) | số lượt xung < 1590 (/120) |
|---|---|---|---|---|---|---|---|
| 1 | 1590 | 1551.8 | 0.907 | 0.935 | 11.401 | 10.224 | 15 |
| 2 | 1590 | 1550.1 | 0.909 | 0.935 | 11.317 | 10.130 | 16 |
| 3 | 1590 | 1550.1 | 0.909 | 0.935 | 11.374 | 10.134 | 16 |
| 4 | 1590 | 1550.1 | 0.910 | 0.936 | 11.355 | 10.018 | 16 |
| 5 | 1590 | 1552.8 | 0.909 | 0.951 | 11.306 | 10.032 | 16 |
| 6 | 1590 | 1554.2 | 0.907 | 0.935 | 11.288 | 9.905 | 16 |
| 7 | 1590 | 1554.1 | 0.907 | 0.932 | 11.261 | 9.929 | 16 |
| 8 | 1590 | 1556.6 | 0.908 | 0.932 | 11.210 | 10.046 | 14 |
| 9 | 1590 | 1558.4 | 0.905 | 0.926 | 11.220 | 10.103 | 14 |
| 10 | 1590 | 1558.4 | 0.905 | 0.923 | 11.241 | 9.965 | 14 |

**Warm-up 20**

| lượt | SM median (MHz) | SM trung bình | P4 median (ms) | P4 trung bình | E2E median V6 (ms) | E2E median V7 (ms) | số lượt xung < 1590 (/120) |
|---|---|---|---|---|---|---|---|
| 1 | 1590 | 1586.2 | 0.905 | 0.907 | 11.181 | 9.924 | 3 |
| 2 | 1590 | 1587.2 | 0.904 | 0.906 | 11.186 | 9.816 | 2 |
| 3 | 1590 | 1587.2 | 0.904 | 0.906 | 11.179 | 9.866 | 2 |
| 4 | 1590 | 1587.5 | 0.903 | 0.905 | 11.208 | 9.899 | 1 |
| 5 | 1590 | 1587.5 | 0.904 | 0.904 | 11.267 | 9.927 | 1 |
| 6 | 1590 | 1587.5 | 0.903 | 0.905 | 11.217 | 9.936 | 1 |
| 7 | 1590 | 1587.5 | 0.903 | 0.904 | 11.216 | 10.031 | 1 |
| 8 | 1590 | 1590.0 | 0.903 | 0.904 | 11.256 | 10.006 | 0 |
| 9 | 1590 | 1590.0 | 0.903 | 0.903 | 11.185 | 9.866 | 0 |
| 10 | 1590 | 1590.0 | 0.903 | 0.904 | 11.168 | 9.841 | 0 |

**Warm-up 120**

| lượt | SM median (MHz) | SM trung bình | P4 median (ms) | P4 trung bình | E2E median V6 (ms) | E2E median V7 (ms) | số lượt xung < 1590 (/120) |
|---|---|---|---|---|---|---|---|
| 1 | 1590 | 1590.0 | 0.901 | 0.903 | 11.181 | 9.927 | 0 |
| 2 | 1590 | 1590.0 | 0.901 | 0.903 | 11.179 | 9.832 | 0 |
| 3 | 1590 | 1590.0 | 0.902 | 0.903 | 11.202 | 9.879 | 0 |
| 4 | 1590 | 1590.0 | 0.901 | 0.903 | 11.204 | 9.856 | 0 |
| 5 | 1590 | 1590.0 | 0.903 | 0.903 | 11.216 | 9.876 | 0 |
| 6 | 1590 | 1590.0 | 0.902 | 0.903 | 11.154 | 9.830 | 0 |
| 7 | 1590 | 1590.0 | 0.902 | 0.903 | 11.160 | 9.814 | 0 |
| 8 | 1590 | 1590.0 | 0.902 | 0.903 | 11.229 | 9.884 | 0 |
| 9 | 1590 | 1590.0 | 0.902 | 0.903 | 11.180 | 9.796 | 0 |
| 10 | 1590 | 1590.0 | 0.902 | 0.903 | 11.194 | 9.858 | 0 |

**Hướng thay đổi giữa hai lượt liền kề** (cùng ngưỡng ±2% với T:step2_step_direction; mỗi mức có 120 × 9 = 1 080 bước):

| warm-up | bản | bước nhanh lên | bước chậm đi | bước không đổi | tiến trình kết thúc nhanh hơn lúc bắt đầu: P4 lượt 10 < lượt 1 / nhanh hơn > 2% |
|---|---|---|---|---|---|
| 1 | 6 | 10 | 9 | 521 | 42/60 / 7/60 |
| 1 | 7 | 9 | 7 | 524 | 41/60 / 4/60 |
| 20 | 6 | 4 | 3 | 533 | 32/60 / 2/60 |
| 20 | 7 | 2 | 2 | 536 | 37/60 / 1/60 |
| 120 | 6 | 2 | 2 | 536 | 30/60 / 1/60 |
| 120 | 7 | 10 | 9 | 521 | 27/60 / 0/60 |
| 1 | ALL | 19 | 16 | 1045 | 83/120 / 11/120 |
| 20 | ALL | 6 | 5 | 1069 | 69/120 / 3/120 |
| 120 | ALL | 12 | 11 | 1057 | 57/120 / 1/120 |

- [ĐO] Ở warm-up 1, xung thấp thường kéo dài **cả tiến trình** thay vì chỉ vài lượt đầu. Trong 20 tiến trình (cả ba mức) có ít nhất một lượt xung thấp, 12 tiến trình thấp ở cả 10 lượt, và mỗi tiến trình trong số đó chỉ có 1–2 giá trị xung khác nhau.
- Hình: `step5/fig_step5_run_order.png` (P4 và xung SM theo thứ tự lượt; median và trung bình).

#### (c) Hiệu V7 − V6 theo cặp vòng [ĐO, S:table_c_paired_diff, S:table_c_rounds, S:colab_paired_diff]

Với mỗi (mức warm-up, cặp ảnh, vòng), V6 và V7 chạy liền nhau. Hiệu được tính trên median 10 lượt của mỗi tiến trình. CI 95% là bootstrap percentile của median, 10 000 mẫu, seed 20261213 (cố định cho từng ô). n = 60 mỗi hàng gộp, n = 20 mỗi hàng theo cặp.

**Gộp ba cặp:**

| warm-up | stage | median V7 − V6 (ms) | IQR (Q1…Q3) | CI 95% bootstrap của median | V6 / V7 median (ms) | V7 thấp hơn ở |
|---|---|---|---|---|---|---|
| 1 | P2 | −0.003 | 0.112 (−0.083 … +0.030) | [−0.023, +0.015] | 3.419 / 3.394 | 33/60 |
| 1 | P3 | −0.002 | 0.020 (−0.016 … +0.004) | [−0.006, +0.001] | 1.086 / 1.082 | 35/60 |
| 1 | P4 | −0.000 | 0.007 (−0.005 … +0.002) | [−0.002, +0.002] | 0.909 / 0.906 | 30/60 |
| 1 | P5 | −0.942 | 0.559 (−1.472 … −0.913) | [−1.459, −0.933] | 3.324 / 2.387 | 60/60 |
| 1 | E2E | −1.084 | 0.718 (−1.553 … −0.834) | [−1.425, −0.967] | 11.315 / 9.943 | 56/60 |
| 20 | P2 | −0.001 | 0.049 (−0.026 … +0.023) | [−0.007, +0.006] | 3.348 / 3.342 | 31/60 |
| 20 | P3 | −0.001 | 0.009 (−0.005 … +0.003) | [−0.002, +0.001] | 1.077 / 1.078 | 32/60 |
| 20 | P4 | −0.000 | 0.004 (−0.002 … +0.002) | [−0.001, +0.000] | 0.903 / 0.903 | 35/60 |
| 20 | P5 | −0.927 | 0.592 (−1.466 … −0.875) | [−0.940, −0.918] | 3.306 / 2.378 | 60/60 |
| 20 | E2E | −0.936 | 0.565 (−1.432 … −0.867) | [−1.138, −0.901] | 11.209 / 9.796 | 60/60 |
| 120 | P2 | +0.003 | 0.060 (−0.038 … +0.022) | [−0.017, +0.008] | 3.332 / 3.339 | 28/60 |
| 120 | P3 | −0.001 | 0.012 (−0.006 … +0.006) | [−0.003, +0.001] | 1.077 / 1.076 | 34/60 |
| 120 | P4 | −0.001 | 0.005 (−0.003 … +0.002) | [−0.001, +0.001] | 0.902 / 0.902 | 35/60 |
| 120 | P5 | −0.934 | 0.581 (−1.457 … −0.875) | [−0.944, −0.915] | 3.307 / 2.373 | 60/60 |
| 120 | E2E | −0.950 | 0.588 (−1.435 … −0.847) | [−1.051, −0.897] | 11.209 / 9.782 | 60/60 |

**Theo từng cặp ảnh:** median [CI 95%]; IQR, đơn vị ms.

| warm-up | cặp | P2 | P3 | P4 | P5 | E2E |
|---|---|---|---|---|---|---|
| 1 | building_standard | −0.022 [−0.225, +0.028]; IQR 0.411 | −0.002 [−0.023, +0.005]; IQR 0.065 | −0.002 [−0.015, +0.002]; IQR 0.053 | −0.882 [−0.915, −0.869]; IQR 0.174 | −0.890 [−1.585, −0.795]; IQR 1.354 |
| 1 | river_standard | +0.005 [−0.023, +0.023]; IQR 0.056 | +0.000 [−0.006, +0.005]; IQR 0.014 | +0.001 [−0.003, +0.003]; IQR 0.007 | −1.469 [−1.476, −1.461]; IQR 0.020 | −1.489 [−1.572, −1.418]; IQR 0.220 |
| 1 | school_standard | −0.003 [−0.037, +0.025]; IQR 0.091 | −0.005 [−0.010, +0.000]; IQR 0.016 | −0.000 [−0.003, +0.001]; IQR 0.005 | −0.933 [−0.938, −0.928]; IQR 0.013 | −0.955 [−1.020, −0.843]; IQR 0.211 |
| 20 | building_standard | −0.007 [−0.027, +0.014]; IQR 0.051 | +0.005 [+0.001, +0.010]; IQR 0.011 | +0.001 [−0.001, +0.004]; IQR 0.005 | −0.864 [−0.874, −0.859]; IQR 0.016 | −0.860 [−0.901, −0.832]; IQR 0.094 |
| 20 | river_standard | +0.002 [−0.005, +0.017]; IQR 0.032 | −0.002 [−0.005, −0.001]; IQR 0.005 | −0.001 [−0.001, −0.000]; IQR 0.001 | −1.472 [−1.479, −1.468]; IQR 0.012 | −1.493 [−1.519, −1.435]; IQR 0.097 |
| 20 | school_standard | +0.001 [−0.010, +0.016]; IQR 0.038 | −0.002 [−0.006, +0.001]; IQR 0.009 | +0.000 [−0.002, +0.002]; IQR 0.005 | −0.927 [−0.931, −0.924]; IQR 0.009 | −0.909 [−0.937, −0.884]; IQR 0.080 |
| 120 | building_standard | +0.005 [−0.021, +0.025]; IQR 0.054 | +0.004 [−0.006, +0.011]; IQR 0.018 | +0.001 [−0.002, +0.003]; IQR 0.006 | −0.864 [−0.872, −0.861]; IQR 0.015 | −0.850 [−0.896, −0.800]; IQR 0.111 |
| 120 | river_standard | −0.026 [−0.041, +0.004]; IQR 0.049 | −0.001 [−0.003, +0.004]; IQR 0.009 | −0.001 [−0.002, +0.001]; IQR 0.003 | −1.470 [−1.474, −1.462]; IQR 0.015 | −1.535 [−1.579, −1.469]; IQR 0.147 |
| 120 | school_standard | +0.011 [−0.013, +0.021]; IQR 0.045 | −0.003 [−0.005, −0.000]; IQR 0.007 | −0.001 [−0.002, +0.001]; IQR 0.004 | −0.934 [−0.938, −0.927]; IQR 0.016 | −0.916 [−0.959, −0.880]; IQR 0.108 |

Hình: `step5/fig_step5_diff_box.png` (box plot hiệu V7 − V6 cho từng stage ở ba mức warm-up). Chuỗi thời gian xung SM, pstate và nhiệt độ của toàn phiên: `step5/fig_step5_timeline.png`.

### 5.5 Đọc theo tiêu chí đã đặt trước

Tiêu chí được giữ nguyên văn như trong bản viết trước khi chạy (commit `f096eeb`).

1. **"H3 (xung SM) được xác nhận nếu (a) cho Spearman(clocks.sm, P4) âm rõ ở warm-up 1, và (b) cho thấy lượt có P4 cao trùng với lượt có xung SM thấp."**
   - Vế (a): **thỏa.** [ĐO] Ở warm-up 1, Spearman trong (cặp, bản) = −0.539 (n = 1 200).
   - Vế (b): **không áp dụng được ở dạng bảng (b) đã thiết kế.** [ĐO] Median xung là 1590 MHz ở cả 10 vị trí lượt, vì chỉ 17/120 tiến trình warm-up 1 có xung thấp, nên bảng median không thể cho thấy sự trùng khớp.
   - Cách đọc bổ sung, **đặt sau khi xem số:** [ĐO] đếm theo từng lượt, 130/139 lượt P4 cao ở warm-up 1 rơi vào lúc xung dưới 1590 MHz. Ở mọi mức xung, P4 bám theo 1590 / clocks.sm, lệch tối đa 1.5%.
   - Kết luận: vế (a) thỏa theo đúng tiêu chí. Vế (b) chỉ thỏa theo cách đọc bổ sung. [SUY LUẬN] H3 được ủng hộ, dựa trên −0.539, 130/139 và bảng mức xung: thời gian kernel tỉ lệ nghịch với xung SM.
2. **"Warm-up dài loại được pha chậm nếu ở warm-up 20 hoặc 120, P4 theo thứ tự lượt gần như phẳng và số bước nhanh lên gần 0."**
   - **Thỏa.** [ĐO] Median P4 theo lượt nằm trong 0.903–0.905 ms (warm-up 20) và 0.901–0.903 ms (warm-up 120). Số bước nhanh lên là 6/1 080 và 12/1 080, ngang với số bước chậm đi (5 và 11).
   - Lưu ý: ở phiên này tiêu chí **không phân biệt được** các mức warm-up. [ĐO] Warm-up 1 cũng gần như phẳng: median 0.905–0.910 ms, 19 bước nhanh lên / 16 bước chậm đi. Lý do là xung thấp kéo dài cả tiến trình (xem (b)). Chỉ số phân biệt được các mức là số lượt xung thấp: 153 → 11 → 0, tức 17 → 3 → 0 tiến trình.
3. **"Độ lệch V6/V7 ở Mục 2 là do khối đo, không do code, nếu hiệu P2, P3, P4 ở (c) có median gần 0 và IQR bao quanh 0 ở mọi mức warm-up, trong khi P5 vẫn khác."**
   - **Thỏa.** [ĐO] Ở cả ba mức, median hiệu P2 nằm trong −0.003…+0.003 ms, P3 trong −0.002…−0.001 ms, P4 trong −0.001…0.000 ms. IQR bao quanh 0 ở cả 9 ô, và CI 95% cũng bao 0. Hiệu P5 là −0.942 / −0.927 / −0.934 ms, với CI không chứa 0.
   - Theo từng cặp: vài CI của P3 và P4 không chứa 0 (building warm-up 20, P3 +0.005; river warm-up 20, P3 −0.002 và P4 −0.001; school warm-up 120, P3 −0.003 ms). Các hiệu này đều ≤ 0.005 ms và đổi dấu giữa các cặp. Tiêu chí đặt trên hàng gộp nên không bị ảnh hưởng.
4. "Nếu không tiêu chí nào thỏa": không áp dụng.

### 5.6 Trả lời bốn câu hỏi

1. **Xung SM có giải thích được việc kernel chậm ở các lượt đầu không?**
   - [ĐO] Có, nếu xét tốc độ kernel: P4 tỉ lệ nghịch với xung SM, lệch tối đa 1.5% ở 18 mức xung, và 130/139 lượt P4 cao ở warm-up 1 rơi vào lúc xung thấp (Spearman −0.539, Pearson −0.782, n = 1 200).
   - [ĐO] Nhưng ở phiên này, lượt chậm không dồn vào **các lượt đầu** của tiến trình như trong dữ liệu nộp: 12/20 tiến trình xung thấp chậm ở cả 10 lượt, và median P4 theo vị trí lượt phẳng.
2. **Warm-up dài hơn có loại được pha chậm không? Từ mức nào?**
   - [ĐO] Có. Số lượt đo ở xung thấp là 153 (17/120 tiến trình) với warm-up 1, 11 (3/120) với warm-up 20, và 0 (0/120) với warm-up 120. Lượt P4 cao: 139 → 8 → 0.
   - [ĐO] Ba tiến trình warm-up 20 còn xung thấp là tiến trình đầu phiên (vòng 1, school, V6) và hai tiến trình ở vòng 20. Ở phiên này, **mức 120** là mức đầu tiên loại hết pha chậm.
3. **Sau khi warm-up đủ, P2–P4 của V6 và V7 còn chênh không? V7 so với V6 ở E2E 720p thế nào?**
   - [ĐO] Không còn chênh. Ở warm-up 120, hiệu V7 − V6 là P2 +0.003 [−0.017, +0.008], P3 −0.001 [−0.003, +0.001], P4 −0.001 [−0.001, +0.001] ms.
   - [ĐO] Ở E2E, V7 nhanh hơn V6: hiệu −0.950 ms [−1.051, −0.897], V7 thấp hơn ở 60/60 cặp vòng; median 11.209 → 9.782 ms. Gần như toàn bộ phần chênh đến từ P5 (−0.934 ms).
   - [ĐO] Kết quả này ngược chiều với số đã nộp: trong `output/final`, mean E2E 720p qua 3 cặp × 10 lượt là V6 15.111 và V7 16.189 ms (`step5/validity.json`, khóa `submitted_e2e_720p_mean_ms`).
4. **Có lý do hạ xung nào xuất hiện không (power cap, nhiệt, idle)?**
   - [ĐO] Không có power cap hay nhiệt. Trường lý do hạ xung chỉ có `0x0` (4 492 mẫu) và `0x1` (9 mẫu; theo nvml.h là GPU idle), nhiệt độ tối đa 81 °C, công suất tối đa 67.4 W, dưới giới hạn 70 W.
   - [ĐO] 200 mẫu xung thấp rơi trong lúc tiến trình đang chạy: 193 mẫu có lý do `0x0`, GPU utilization median 0%, công suất median 36.7 W (so với 47.9 W ở các mẫu 1590 MHz). Đầu phiên GPU ở P8, 300 MHz; mẫu P0 đầu tiên ở 0.32 s và mẫu 1590 MHz đầu tiên ở 5.99 s.
   - [SUY LUẬN] Dựa trên utilization 0%, lý do `0x0` và thời gian lên xung ~6 s: xung thấp là do GPU chưa tăng xung xong sau khi nghỉ (ở đầu mỗi tiến trình, lúc đọc ảnh và khởi tạo chỉ dùng CPU), không phải do bị hạ xung.

[SUY LUẬN] Nối với dữ liệu nộp. Giả sử quan hệ P4 × clocks.sm ≈ 1 436 MHz·ms của phiên này cũng đúng cho máy T4 của phiên nộp. Khi đó median P4 720p đã nộp (V6 1.293, V7 1.602 ms) ứng với xung khoảng 1 110 và 900 MHz, tức cả hai khối đều đo dưới xung tối đa và khối V7 thấp hơn. Đây là ngoại suy sang một máy khác, không phải số đo.

### 5.7 Đề xuất cho notebook và slide (chưa sửa notebook và slide)

Các đề xuất này thay Mục 4. Chỉ dùng số [ĐO].

**Thay phần giải thích V6/V7 ở 720p trong Nhận xét V7:**

> Ở 720p, P2–P4 của V7 cao hơn V6 (7.691 → 9.385 ms) dù hai bản chạy cùng code và cho cùng output ở ba stage này; độ lệch nằm ở tốc độ kernel, vì P4, stage mà GPU bận ≥98% cửa sổ đo, cũng tăng 23.9% (1.293 → 1.602 ms). Một thí nghiệm bổ sung, chạy trong một phiên Colab riêng trên Tesla T4 (360 tiến trình, ghi nvidia-smi), xác nhận cơ chế là xung nhịp SM: P4 tỉ lệ nghịch với xung, từ 0.903 ms ở 1590 MHz lên 1.472 ms ở 990 MHz, và 130/139 lượt có P4 cao nằm ở lúc xung chưa đạt 1590 MHz. Một lượt warm-up là không đủ: với 1 warm-up, 17/120 tiến trình đo khi xung còn thấp; với 20 warm-up còn 3/120; với 120 warm-up không còn tiến trình nào. Sau 120 warm-up, P2, P3 và P4 của V6 và V7 bằng nhau (hiệu V7 − V6 lần lượt +0.003, −0.001 và −0.001 ms). Ở E2E 720p, V7 nhanh hơn V6 0.950 ms (11.209 → 9.782 ms, V7 nhanh hơn ở 60/60 cặp lượt chạy), gần như toàn bộ nhờ P5 (−0.934 ms). Các số của thí nghiệm bổ sung không thay số đã báo cáo trong bảng.

**Một dòng cho slide 13:**

> 720p: P2–P4 V6/V7 lệch do xung SM chưa lên đủ sau 1 warm-up; thí nghiệm bổ sung với 120 warm-up cho P2–P4 bằng nhau và V7 nhanh hơn V6 0.95 ms E2E.

**Thêm vào mục "Bài học" ở phần Kết luận:**

> Đo GPU cần ghi xung nhịp cùng thời gian và warm-up đủ lâu để xung lên hết: với 1 lượt warm-up, 17/120 tiến trình đo ở xung thấp và kernel chậm tới 1.6×; với 120 lượt thì không còn tiến trình nào.

### 5.8 Hạn chế

- Thời điểm từng lượt là ước lượng (xem 5.2), và mỗi mẫu nvidia-smi phủ ~11 lượt. Tương quan theo từng lượt vì thế có nhiễu do ghép lệch, ví dụ các điểm P4 ≈ 0.9 ms ở 1110–1390 MHz.
- Thí nghiệm chạy trên **một** phiên, **một** máy T4. Mức 20 warm-up đủ hay không phụ thuộc thời gian GPU nghỉ giữa các tiến trình. Kết luận "từ 120" chỉ đúng cho phiên này.
- Chưa kiểm được quan hệ nhân quả bằng cách khóa xung (`--lock-sm-clock`). Bằng chứng ở đây là tương quan và tỉ lệ nghịch giữa P4 và xung.
- Ngưỡng "P4 cao" (1.05×) và cách đếm lượt P4 cao theo xung là cách đọc thêm sau khi xem số (đã ghi ở 5.5).
- Vế (b) của tiêu chí 1 không áp dụng được ở dạng median đã thiết kế (xem 5.5).

## 6. Đo xen kẽ V6/V7 ở ba mức

Một phiên Colab mới, chạy riêng sau khi nộp. **Số ở mục này không thay bất kỳ số nào đã nộp trong notebook Final.** Bảng nộp đo theo block tuần tự với 1 warm-up. Mục này đo V6 và V7 xen kẽ trong cùng phiên, để trả lời bản nào nhanh hơn ở từng mức. Chỉ so hiệu V7 − V6 trong phiên này, không so số tuyệt đối với bản nộp hay với bước 5.

**Tái tạo mọi số [ĐO] ở mục này:**

```bash
# results_interleaved.zip (tải về từ Colab) đặt ở gốc repo; output/final/ của bản nộp chỉ đọc
sha256sum results_interleaved.zip   # 275276dc9eabb170788a9a6f9f7b8fddd6854fe0f5e2e60d7911cb68e133ca84
python3 src/analyze_interleaved.py
```

Script giải nén zip vào thư mục tạm, kiểm SHA-256 trước và sau (ghi ở `interleaved/validity.json`), rồi ghi bảng và hình vào `docs/analysis/interleaved/`. Trong mục này, "I:tên" là `docs/analysis/interleaved/tên.csv`. Các file `I:colab_*` là bảng do `offset_experiment.py` in ra trên Colab, chép nguyên. `I:gpu_samples_filtered` là log nvidia-smi kèm thời gian tương đối.

- SHA-256 của `results_interleaved.zip` (6 008 862 byte): `275276dc9eabb170788a9a6f9f7b8fddd6854fe0f5e2e60d7911cb68e133ca84`, không đổi sau khi chạy phân tích.

### 6.1 Thiết kế (đặt trước khi chạy, commit `12b002b` và `200071a`)

- **Phạm vi:** 20 vòng × 3 mức (720p, 1080p, 4K) × 3 cặp × {V6, V7} × warm-up {1, 120} = **720 tiến trình**. Mỗi tiến trình gồm N warm-up không đo và 10 lượt đo, cùng CLI và Timer của notebook Final.
- **Thứ tự:** mức độ phân giải xoay vòng theo vòng (720p → 1080p → 4K, rồi 1080p → 4K → 720p, …). Trong mỗi mức, với từng cặp, hai mức warm-up chạy xen kẽ. V6/V7 đổi thứ tự kiểu ABBA giữa các vòng.
- **Hiệu số:** với mỗi (mức, warm-up, cặp, vòng), lấy median 10 lượt của V6 và V7 rồi trừ. Bảng gộp ("ALL") lấy median của 60 hiệu (3 cặp × 20 vòng), CI 95% bootstrap 10 000 mẫu, seed 20261213.
- **Log:** nvidia-smi mỗi 100 ms (clocks.sm, công suất, nhiệt độ, pstate, utilization, `clocks_event_reasons.active`). Mỗi lượt được ghép với mẫu gần nhất.
- **Kiểm hợp lệ** (đặt trong yêu cầu bước 2): GPU T4; đủ tiến trình; output trùng bản nộp; tỷ lệ xung thấp ở 120 warm-up.
- **Cách đọc "bản nào nhanh hơn":** CI 95% của hiệu E2E nằm hẳn một phía của 0. Nếu CI bao 0, ghi là không phân biệt được.

### 6.2 Kiểm tra tính hợp lệ [ĐO, `interleaved/validity.json`]

- **GPU:** Tesla T4, driver 580.82.07, CUDA 13.0. Commit chạy `200071a`, binary SHA-256 `07589006…` cho mọi tiến trình.
- **Phiên:** 1 phiên, không chạy lại (`restarts = 0`), 03:53:26 → 04:52:42 UTC, 59.3 phút.
- **Tiến trình:** 720/720, mỗi tiến trình 10 lượt, thứ tự bắt đầu trùng thiết kế.
- **Output:** 720/720 tiến trình trùng bản nộp (keypoint, match, inlier, số vòng RANSAC, H, canvas, SHA-256 panorama). V6 và V7 cho cùng output ở cả 9 (mức, cặp), không tính các bit cuối của H.
- **Log nvidia-smi:** 27 841 mẫu, chu kỳ median 122 ms, p95 158 ms, lớn nhất 267 ms (1 khoảng > 250 ms). 0 lượt không ghép được xung. pstate P0 25 242 mẫu, P8 2 599 mẫu. Nhiệt độ 39–75 °C. Giới hạn công suất 70 W (`nvidia_smi_q.txt`); công suất tức thời lớn nhất 86.1 W.
- **Xung thấp ở 120 warm-up:** 0/120 tiến trình ở 720p và 1080p, **120/120 ở 4K**. Mục này bị cờ ở lần kiểm đầu, xem 6.3. Sau khi xem nguyên nhân, nhóm chọn giữ dữ liệu và tách hai loại xung thấp, thay vì đo lại 4K với xung khóa.

### 6.3 Hai loại xung thấp [ĐO, I:table_clock]

"Xung thấp" là xung SM dưới 1590 MHz, mức cao nhất của phiên. **Cách tách dưới đây được đặt sau khi xem số**, nhưng dựa trên cờ do NVML trả về trong `clocks_event_reasons.active` của mẫu nvidia-smi ghép với lượt đó (bit theo `nvml.h`):

- **(i) chưa tăng xung:** không có lý do hạ xung (`0x0`), hoặc chỉ có GPU idle (`0x1`). GPU chưa lên xung tối đa sau khi nghỉ, như ở bước 5.
- **(ii) power cap:** có bit `0x4` (SW power cap). Driver hạ xung để giữ công suất trong giới hạn 70 W.

Một tiến trình được đếm vào một loại nếu có ít nhất một lượt thuộc loại đó, nên một tiến trình có thể ở cả hai loại. Cột "lượt có cờ power cap" đếm mọi lượt có bit `0x4`, kể cả lượt vẫn ở 1590 MHz. Hiệu xung theo cặp lấy median xung của từng tiến trình, rồi V7 − V6 trong cùng (mức, warm-up, cặp, vòng).

| mức | warm-up | tiến trình (i) chưa tăng xung | tiến trình (ii) power cap | lượt (i) / (ii) / tổng | xung median / min (MHz) | xung median V6 / V7 | lượt có cờ power cap V6 / V7 | hiệu xung V7 − V6 theo cặp: median [Q1, Q3] (MHz) |
|---|---|---|---|---|---|---|---|---|
| 720p | 1 | 34/120 | 0/120 | 304 / 0 / 1200 | 1590 / 840 | 1590 / 1590 | 0.0% / 0.0% | 0 [0.0, 0.0] |
| 720p | 120 | 0/120 | 0/120 | 0 / 0 / 1200 | 1590 / 1590 | 1590 / 1590 | 0.0% / 0.0% | 0 [0.0, 0.0] |
| 1080p | 1 | 60/120 | 0/120 | 498 / 0 / 1200 | 1590 / 885 | 1590 / 1590 | 0.0% / 0.0% | 0 [-15.0, 165.0] |
| 1080p | 120 | 0/120 | 0/120 | 0 / 0 / 1200 | 1590 / 1590 | 1590 / 1590 | 0.0% / 0.0% | 0 [0.0, 0.0] |
| 4K | 1 | 101/120 | 85/120 | 617 / 534 / 1200 | 1500 / 915 | 1515 / 1470 | 49.8% / 39.2% | 0 [-135.0, 180.0] |
| 4K | 120 | 12/120 | 120/120 | 26 / 1054 / 1200 | 1560 / 1425 | 1560 / 1560 | 91.0% / 85.8% | 0 [-7.5, 15.0] |

- [ĐO] Ở 720p và 1080p không có lượt power cap nào. Xung thấp chỉ có ở warm-up 1 và đều thuộc loại (i): 34/120 và 60/120 tiến trình. Ở warm-up 120 không còn tiến trình nào ở xung thấp.
- [ĐO] Ở 4K với 120 warm-up, 1 054/1 080 lượt xung thấp có cờ power cap. 26 lượt còn lại thuộc loại (i), nằm ở 12 tiến trình, và đều ở ≥ 1 560 MHz. Xung median 1 560 MHz, thấp nhất 1 425 MHz. Ở warm-up 1, xung thấp nhất là 915 MHz (loại (i)).
- [ĐO] **V6 và V7 bị hạ xung như nhau ở 4K.** Với 120 warm-up: xung median 1 560 / 1 560 MHz, hiệu xung V7 − V6 theo cặp có median 0 MHz (Q1 −7.5, Q3 +15 MHz), tỷ lệ lượt có cờ power cap 91.0% / 85.8%.
- [SUY LUẬN] Power cap ở 4K là điều kiện hoạt động bình thường của T4 khi tải nặng: giới hạn 70 W là mặc định và cũng là mức tối đa cho phép (`Max Power Limit 70.00 W` trong `nvidia_smi_q.txt`). Công suất lượt đo 4K có p90 74.6 W, trong khi 720p chỉ 59.9 W và không chạm giới hạn. Vì hai bản chịu cùng mức xung, hiệu V7 − V6 ở 4K vẫn so sánh được. Số tuyệt đối 4K là số ở trạng thái bị power cap.

### 6.4 Hiệu V7 − V6 theo mức [ĐO, I:table_paired_diff, I:colab_paired_diff]

Median [CI 95%] của hiệu V7 − V6, đơn vị ms; âm nghĩa là V7 nhanh hơn. Cột cuối đếm số cặp vòng V7 có E2E thấp hơn, trên 60.

| mức | warm-up | P2 | P3 | P4 | P5 | E2E | V7 nhanh hơn (cặp vòng) |
|---|---|---|---|---|---|---|---|
| 720p | 120 | +0.006 [−0.004, +0.017] | +0.003 [0.000, +0.005] | 0.000 [−0.001, 0.000] | −0.926 [−0.932, −0.921] | −0.952 [−1.201, −0.919] | 58/60 |
| 1080p | 120 | 0.000 [−0.020, +0.011] | −0.003 [−0.005, +0.001] | 0.000 [0.000, +0.001] | −0.821 [−0.836, −0.810] | −0.901 [−1.064, −0.816] | 60/60 |
| 4K | 120 | +0.017 [−0.017, +0.035] | −0.001 [−0.006, +0.007] | +0.001 [−0.001, +0.003] | −0.731 [−0.746, −0.718] | −0.973 [−1.283, −0.774] | 52/60 |
| 720p | 1 | −0.008 [−0.020, +0.026] | −0.001 [−0.008, +0.003] | 0.000 [−0.003, +0.002] | −0.936 [−1.469, −0.872] | −1.103 [−1.394, −0.897] | 49/60 |
| 1080p | 1 | +0.005 [−0.149, +0.024] | −0.002 [−0.039, +0.006] | 0.000 [−0.022, +0.006] | −0.958 [−1.328, −0.733] | −1.080 [−1.503, −0.679] | 42/60 |
| 4K | 1 | +0.154 [−1.390, +1.113] | +0.045 [−0.273, +0.245] | +0.019 [−0.089, +0.085] | −1.179 [−1.371, −1.025] | −1.963 [−3.234, +0.942] | 33/60 |

Theo từng cặp, hiệu E2E (cặp vòng V7 nhanh hơn / 20) [ĐO, I:table_paired_diff]:

| mức | warm-up | building | river | school |
|---|---|---|---|---|
| 720p | 120 | −0.853 [−0.936, −0.766] (18/20) | −1.467 [−1.491, −1.431] (20/20) | −0.931 [−0.957, −0.858] (20/20) |
| 1080p | 120 | −0.824 [−0.889, −0.755] (20/20) | −1.323 [−1.387, −1.261] (20/20) | −0.761 [−0.879, −0.707] (20/20) |
| 4K | 120 | −0.863 [−1.070, −0.643] (19/20) | −1.436 [−1.666, −1.272] (18/20) | −0.733 [−1.047, −0.207] (15/20) |
| 720p | 1 | −0.880 [−0.920, −0.788] (18/20) | −1.459 [−1.630, −1.377] (20/20) | −0.868 [−3.779, +1.715] (11/20) |
| 1080p | 1 | −0.892 [−2.115, +0.983] (12/20) | −1.289 [−3.599, −1.138] (15/20) | −0.683 [−1.983, −0.628] (15/20) |
| 4K | 1 | +0.399 [−7.632, +3.059] (9/20) | −1.183 [−3.114, +1.391] (12/20) | −2.573 [−5.673, +1.912] (12/20) |

E2E median của từng bản **trong phiên bổ sung này** [ĐO, I:table_version_medians]. Không so với số nộp:

| mức | warm-up | E2E median V6 (ms) | E2E median V7 (ms) |
|---|---|---|---|
| 720p | 120 | 11.202 | 9.837 |
| 1080p | 120 | 15.101 | 13.974 |
| 4K | 120 | 36.453 | 35.177 |
| 720p | 1 | 11.413 | 10.003 |
| 1080p | 1 | 15.729 | 14.621 |
| 4K | 1 | 39.046 | 38.343 |

Hình: `interleaved/fig_interleaved_diff_box.png` (box plot hiệu V7 − V6 theo stage × mức, tô theo warm-up) và `interleaved/fig_interleaved_e2e.png` (E2E median V6/V7 theo mức).

- [ĐO] Với 120 warm-up, CI 95% của hiệu E2E nằm hẳn dưới 0 ở cả ba mức: 720p −0.952 [−1.201, −0.919], 1080p −0.901 [−1.064, −0.816], 4K −0.973 [−1.283, −0.774] ms. V7 nhanh hơn ở 58/60, 60/60 và 52/60 cặp vòng.
- [ĐO] Với 120 warm-up, hiệu P2, P3 và P4 nằm trong −0.003…+0.017 ms ở mọi mức. CI của P2 và P4 bao 0 ở cả ba mức. CI của P3 chạm 0 ở 720p ([0.000, +0.005]) và bao 0 ở 1080p và 4K. Hiệu P5 là −0.926, −0.821, −0.731 ms, với CI không chứa 0.
- [ĐO] Với 1 warm-up, CI của hiệu E2E nằm dưới 0 ở 720p và 1080p, nhưng **bao 0 ở 4K**: −1.963 [−3.234, +0.942] ms, V7 nhanh hơn ở 33/60 cặp vòng. Ở mức này IQR của hiệu E2E là 10.07 ms, so với 1.18 ms ở 120 warm-up.

### 6.5 Phân rã hiệu E2E [ĐO, I:table_e2e_parts]

Theo `cudaPipeline` (`src/cuda_stitching.cu`): E2E = cấp phát device + H2D + P1…P6 + D2H + cấp phát host cho panorama + phần dư. Phần dư là thời gian host giữa các mốc đo, tính bằng E2E trừ tổng các thành phần còn lại cho từng lượt. Thời gian chờ đồng bộ trong P2 đã được trừ khỏi P2 và cộng vào D2H. Median không cộng được, nên mình thêm một hàng "E2E − P5" tính trực tiếp cho từng lượt rồi mới lấy hiệu.

**Warm-up 120**, median [CI 95%] của hiệu V7 − V6 (ms):

| thành phần | 720p | 1080p | 4K |
|---|---|---|---|
| P1 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | +0.001 [−0.001, +0.002] |
| P2 | +0.006 [−0.004, +0.017] | 0.000 [−0.020, +0.011] | +0.017 [−0.017, +0.035] |
| P3 | +0.003 [0.000, +0.005] | −0.003 [−0.005, +0.001] | −0.001 [−0.006, +0.007] |
| P4 | 0.000 [−0.001, 0.000] | 0.000 [0.000, +0.001] | +0.001 [−0.001, +0.003] |
| P5 | −0.926 [−0.932, −0.921] | −0.821 [−0.836, −0.810] | −0.731 [−0.746, −0.718] |
| P6 | 0.000 [−0.001, 0.000] | 0.000 [−0.001, 0.000] | 0.000 [−0.001, +0.004] |
| H2D | +0.004 [−0.015, +0.012] | +0.003 [−0.026, +0.015] | +0.034 [−0.077, +0.081] |
| D2H (gồm chờ đồng bộ của P2) | +0.002 [−0.002, +0.006] | −0.003 [−0.008, +0.003] | −0.003 [−0.006, +0.004] |
| cấp phát device | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| cấp phát host cho panorama | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| phần dư (host giữa các mốc) | +0.001 [−0.002, +0.004] | −0.001 [−0.004, +0.002] | +0.002 [−0.002, +0.005] |
| **E2E − P5** (tính theo từng lượt) | −0.003 [−0.024, +0.036] | −0.024 [−0.068, +0.026] | −0.019 [−0.146, +0.168] |
| **E2E** | −0.952 [−1.201, −0.919] | −0.901 [−1.064, −0.816] | −0.973 [−1.283, −0.774] |

**Warm-up 1:**

| thành phần | 720p | 1080p | 4K |
|---|---|---|---|
| P1 | 0.000 [−0.001, +0.001] | 0.000 [−0.005, +0.001] | −0.002 [−0.064, +0.087] |
| P2 | −0.008 [−0.020, +0.026] | +0.005 [−0.149, +0.024] | +0.154 [−1.390, +1.113] |
| P3 | −0.001 [−0.008, +0.003] | −0.002 [−0.039, +0.006] | +0.045 [−0.273, +0.245] |
| P4 | 0.000 [−0.003, +0.002] | 0.000 [−0.022, +0.006] | +0.019 [−0.089, +0.085] |
| P5 | −0.936 [−1.469, −0.872] | −0.958 [−1.328, −0.733] | −1.179 [−1.371, −1.025] |
| P6 | −0.001 [−0.001, 0.000] | 0.000 [−0.010, +0.001] | +0.025 [−0.110, +0.098] |
| H2D | −0.003 [−0.021, +0.023] | +0.028 [−0.020, +0.063] | +0.009 [−0.159, +0.107] |
| D2H (gồm chờ đồng bộ của P2) | −0.002 [−0.008, +0.007] | +0.001 [−0.007, +0.006] | −0.002 [−0.017, +0.009] |
| cấp phát device | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| cấp phát host cho panorama | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| phần dư (host giữa các mốc) | 0.000 [−0.003, +0.004] | 0.000 [−0.002, +0.003] | −0.001 [−0.008, +0.003] |
| **E2E − P5** (tính theo từng lượt) | −0.008 [−0.049, +0.066] | +0.036 [−0.308, +0.095] | −0.370 [−1.408, +2.041] |
| **E2E** | −1.103 [−1.394, −0.897] | −1.080 [−1.503, −0.679] | −1.963 [−3.234, +0.942] |

- [ĐO] Ở 4K với 120 warm-up, hiệu E2E là −0.973 ms và hiệu P5 là −0.731 ms. Phần chênh 0.24 ms giữa hai số **không nằm ở thành phần nào khác**: hiệu E2E − P5 tính theo lượt là −0.019 [−0.146, +0.168] ms, CI bao 0. Từng thành phần P1–P4, P6, H2D, D2H, cấp phát và phần dư cũng có CI bao 0 (H2D +0.034 [−0.077, +0.081] ms). **Không phân biệt được phần dư với nhiễu, nên không gán nguyên nhân.**
- [ĐO] Khoảng 0.24 ms đó đến từ việc lấy median trên ba cặp có hiệu P5 khác nhau. Ở 4K với 120 warm-up, theo từng cặp: building P5 −0.731, E2E −0.863; river P5 −1.504, E2E −1.436; school P5 −0.677, E2E −0.733 ms. Trong từng cặp, hiệu E2E − P5 là −0.120, +0.079 và −0.029 ms. Median gộp của E2E và của P5 rơi vào hai cặp khác nhau.
- [ĐO] Ở 720p và 1080p, hiệu E2E − P5 với 120 warm-up là −0.003 [−0.024, +0.036] và −0.024 [−0.068, +0.026] ms, cũng bao 0.

### 6.6 Kết luận [ĐO, trừ khi ghi khác]

1. **Đo xen kẽ trong cùng phiên, với 120 warm-up, V7 nhanh hơn V6 ở cả 720p, 1080p và 4K.** Hiệu E2E V7 − V6 là −0.952 [−1.201, −0.919], −0.901 [−1.064, −0.816] và −0.973 [−1.283, −0.774] ms. V7 nhanh hơn ở 58/60, 60/60 và 52/60 cặp vòng.
2. **P2–P4 bằng nhau, phần chênh đến từ P5.** Hiệu P2–P4 nằm trong −0.003…+0.017 ms. Hiệu P5 là −0.926, −0.821, −0.731 ms. Hiệu E2E − P5 có CI bao 0 ở cả ba mức.
3. **Ở 4K, phép đo ở trạng thái bị power cap**, như nhau cho V6 và V7: 120/120 tiến trình có lượt bị power cap, hiệu xung theo cặp median 0 MHz.
4. Với 1 warm-up, kết luận 1 giữ ở 720p và 1080p, nhưng ở 4K CI bao 0.
5. [SUY LUẬN] Thứ tự trong bảng nộp (V6 nhanh hơn V7 ở 720p) là do đo theo block tuần tự với 1 warm-up, trong đó xung của hai khối khác nhau (Mục 5). Đây là suy luận dựa trên hai phiên khác nhau, không phải phép so trực tiếp.

### 6.7 Hạn chế

- Một phiên, một máy T4. Mức power cap ở 4K phụ thuộc nhiệt độ và máy, nên số tuyệt đối 4K không chuyển sang phiên khác được. Hiệu V7 − V6 thì đo khi hai bản chịu cùng xung.
- Cách tách hai loại xung thấp được đặt sau khi xem số (6.3). Mỗi mẫu nvidia-smi phủ nhiều lượt (~3 lượt ở 4K, ~10 lượt ở 720p), nên cờ của từng lượt là cờ của khoảng ~120 ms quanh lượt đó.
- Chưa đo với xung khóa (`--lock-sm-clock`); 4K chưa có số ở xung cố định.
- Kết luận chỉ cho V6 và V7. V0–V5 chưa đo lại theo cách xen kẽ.
