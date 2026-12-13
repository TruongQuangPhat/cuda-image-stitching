# Độ lệch P2–P4 giữa V6 và V7 ở 720p: nằm ở đâu, do cơ chế gì

Nhánh `analysis/p2-p4-offset`. Báo cáo này chưa sửa notebook hay slide. Mỗi khẳng định đều có nhãn:
**[ĐO]** là có số, có file nguồn và lệnh tái tạo; **[SUY LUẬN]** thì ghi rõ dựa trên số nào.

**Tái tạo mọi số [ĐO] trong báo cáo** (đọc bản sao trong thư mục tạm; SHA-256 của file gốc được kiểm trước và sau, ghi ở `numbers.json`):

```bash
# nsys chỉ dùng để export .nsys-rep sang SQLite; không cần GPU
curl -sSfL -o nsys.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2025.6.3_2025.6.3.541-1_amd64.deb
dpkg-deb -x nsys.deb nsysx
python3 src/analyze_offset.py --nsys nsysx/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/nsys
```

Bảng nằm ở `docs/analysis/tables/`, hình ở `docs/analysis/fig_*.png`. Trong báo cáo, "T:tên" là `docs/analysis/tables/tên.csv`.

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

### Bước 2 — Phân bố từng lượt [ĐO, nguồn T:step2_distribution, T:step2_deltas; hình `fig_strip.png`]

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

**Các mức tốc độ rời rạc** (`fig_timeline_p4.png`, T:step2_runs_flagged):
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

**Quy về tốc độ GPU qua P4** [SUY LUẬN, tính từ số [ĐO] trong T:step2_speed_normalized, T:step2_prediction_*; hình `fig_p2_vs_p4.png`]. Giả định là P2 và P3 phụ thuộc tuyến tính vào P4 với cùng hệ số ở V6 và V7. Hệ số R² và các tỷ số median dưới đây là số đo, còn dự đoán và phần dư theo bản là suy luận từ giả định đó. P4 cùng code, cùng input và cùng output ở hai bản, và GPU bận ≥98.3% cửa sổ (Bước 3), nên P4 được dùng làm thước đo tốc độ GPU của từng lượt. Hồi quy P2 = a·P4 + b được fit cho từng (cặp, mức), gộp lượt của cả hai bản, bỏ các lượt đổi mức:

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

### Bước 3 — Tách kernel và khoảng rảnh trong Nsight [ĐO, T:step3_nsys_runs, T:step3_nsys_summary; hình `fig_nsys_busy_idle.png`]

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
- [SUY LUẬN] Độ lệch lớn nhất ở 720p không phải tính chất của độ phân giải. Hai khối V6 và V7 ở 720p chỉ tình cờ gặp những mức tốc độ GPU khác nhau nhất. Trong `fig_timeline_p4.png`, các tiến trình 720p của V7 (school, river) nằm ở những mức P4 cao nhất của khối đó.
- [ĐO] Với 4K, mean P2–P4 lệch −0.9% nhưng median lệch +1.903 ms. Ở mức này cả hai khối có nhiều mức tốc độ xen nhau (IQR của P2–P4: 8.075 / 4.603 ms).

---

## 3. Những gì chưa chứng minh được (cần bước 5)

1. **Nguyên nhân làm GPU đổi mức tốc độ** (xung SM, xung bộ nhớ, giới hạn công suất hay nhiệt) **chưa đo được**: trace không có GPU metrics, và session cũng không ghi nvidia-smi.
   - [SUY LUẬN] Xung SM là khả năng lớn nhất, vì kernel một luồng co giãn cùng hệ số với kernel nhiều luồng.
2. **Vì sao mỗi tiến trình thường giữ một mức suốt 10 lượt rồi đổi ở thời điểm bất kỳ** là chưa rõ. Không có thời điểm chạy trong CSV, nên không đối chiếu được với điều kiện máy.
3. **Nguồn gốc các đột biến phía host** chưa được tìm, dù phần trên đã cho thấy chúng không tạo ra độ lệch của cả khối. Các đột biến gồm: rảnh +0.8–1.3 ms ở 2 lượt Nsight V7 720p, và P2 +0.93 / +1.13 ms ở 2 lượt CSV V7 1080p/building. Bảng `SCHED_EVENTS` và `OSRT_API` trong trace chưa được xem.
4. **Hệ quả cho các so sánh khác của notebook** chưa được kiểm.
   - [ĐO] Số chính vẫn là số đo thô: ở 720p, mean P5 giảm 5.00 → 4.34 ms (−13.3%).
   - [SUY LUẬN] Nhận xét phụ: nếu quy về tốc độ qua P4 (giả định P5 co giãn theo P4), median P5/P4 giảm 3.674 → 2.735 (−25.6%). Nếu giả định đúng, số thô đang đánh giá thấp mức lợi của V7 ở P5 tại 720p. Con số −25.6% không nên thay số đo thô.

**Thí nghiệm bổ sung:** thiết kế và chỗ điền số ở Mục 5. Chạy trên Colab bằng notebook `docs/analysis/offset_experiment.ipynb` (Run all); bản văn bản của các cell ở `docs/analysis/colab_offset_experiment.md`.

- **cudaDeviceScheduleBlockingSync:** mình không tìm thấy biến môi trường nào của CUDA runtime đặt được cờ này. Muốn có nó phải sửa code, gọi `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)` trước lời gọi CUDA đầu tiên, ví dụ ở đầu `cudaEnvironment()` trong src/cuda_stitching.cu. Theo yêu cầu, mình **chưa sửa**.
  - [SUY LUẬN] Thí nghiệm này chỉ cần nếu muốn kiểm phần ~1 ms rảnh của P2; với độ lệch giữa hai khối thì không cần, vì phần rảnh đó không tạo ra độ lệch.

---

## 4. Đề xuất văn bản

**Thay đoạn giải thích trong Nhận xét V7:**

> Ở 720p, P2–P4 của V7 tăng từ 7.691 lên 9.385 ms (+22.0%) dù V6 và V7 có cùng code và cho cùng output ở ba stage này. P4 là stage mà GPU bận ≥98% cửa sổ đo theo Nsight, và nó cũng tăng 23.9% (1.293 → 1.602 ms); trong khi đó P3 và P4 rảnh không quá 2.7% cửa sổ, nên phần tăng nằm ở thời gian chạy kernel chứ không ở khoảng GPU chờ host. Trong Nsight, sau khi bỏ lượt warm-up, cùng một kernel với cùng input vẫn chạy chậm hơn tới 1.9× (720p) và 2.1× (4K) ở các lượt đo đầu so với các lượt sau. Trong dữ liệu đo, giữa hai lượt liền kề có 25 bước nhanh lên và chỉ 2 bước chậm đi; khối đo V7 ở 720p nằm ở mức chậm hơn (median P4 1.346 → 1.722 ms), còn ở 4K hai khối gần nhau nên P2–P4 chỉ lệch −0.9%. Vì vậy chênh lệch P2–P4 giữa V6 và V7 ở 720p đến từ tốc độ GPU khác nhau giữa hai khối đo, không đến từ code.

**Một dòng cho slide 13:**

> P2–P4 của V7 tăng +22% ở 720p vì GPU chạy chậm hơn trong khối đo đó: P4, stage gần như thuần GPU và cùng code ở hai bản, cũng tăng +24%.

---

## 5. Thí nghiệm bước 5 (chưa chạy, số để trống)

Ô `⟨…⟩` là chỗ điền số sau khi chạy trên Colab. **Chưa có số nào ở mục này là số đo.**

### 5.1 Thay đổi code để chạy thí nghiệm

- CLI có thêm `--warmups N` (src/pipeline.cpp). Mặc định là 1, đúng như trước. Lượt warm-up đầu tiên vẫn được ghi là `cold_e2e_ms`. Các warm-up thêm không được đo, và metrics ghi `"warmups": N`.
- `final_support.Runner.pair(..., warmups=1)` chỉ truyền `--warmups` khi N ≠ 1. Vì vậy lệnh đã chạy cho số nộp giữ nguyên.
- [ĐO] Mặc định không đổi output. Mình build CPU (g++, cùng cờ với `Runner.build(gpu=False)`) cho cả `main` (worktree) và nhánh này, rồi chạy `--version 0 --runs 2 --threshold 3.6 --trace` trên một cặp ảnh cắt từ `output/final/school_standard/medium/v7/panorama.png` (960×540, lệch 400 px):
  - Với `main`, nhánh mặc định và nhánh `--warmups 1`: panorama (SHA-256 `5a9cd52d38689004…`) và `trace.json` (`d10e52a6feee45f9…`) trùng nhau. Mọi trường của metrics.json ngoài `timings`, `e2e_mean_ms`, `e2e_min_ms` và `cold_e2e_ms` cũng trùng, cùng thứ tự khóa.
  - Với `--warmups 3`, chỉ trường `warmups` khác.
- [ĐO] `python3 src/check_final.py --cpu-only` đạt, kể cả ca mới `--warmups 0`, ca này bị từ chối với "--warmups must be at least 1".
- [ĐO] `runner.pair(..., warmups=3)` trả về `warmups = 3` với 2 lượt đo, còn mặc định trả về `warmups = 1`.

### 5.2 Thiết kế

- **Phạm vi:** 20 vòng × 3 cặp 720p × warm-up {1, 20, 120} × {V6, V7} = **360 tiến trình**. Mỗi tiến trình gồm N warm-up và 10 lượt đo, như notebook.
- **Thứ tự:** trong mỗi vòng, ba mức warm-up chạy xen kẽ theo từng cặp, để cùng chịu điều kiện máy như nhau. Thứ tự V6/V7 đảo kiểu ABBA giữa các vòng.
- **Ghi log:** nvidia-smi ghi `clocks.sm, clocks.mem, temperature.gpu, power.draw, pstate, utilization.gpu` và lý do hạ xung (`clocks_event_reasons.active`, hoặc tên cũ `clocks_throttle_reasons.active`) mỗi 100 ms. Tải CPU lấy từ `/proc/stat` và `/proc/loadavg`, cũng mỗi 100 ms.
- **Ghép xung với từng lượt:** thời điểm của lượt k được ước lượng bằng mtime(metrics.json) trừ tổng E2E của các lượt sau nó. Mỗi lượt được ghép với mẫu nvidia-smi gần nhất trong phạm vi ±100 ms; cột `sample_gap_ms` ghi khoảng cách giữa hai mốc.
  - [SUY LUẬN] Ở 720p một lượt dài ~15–17 ms (median E2E ở Bước 2), nên một mẫu 100 ms phủ khoảng 5–6 lượt. Bảng (a) và (b) vì thế chỉ có độ phân giải cỡ vài lượt.
- **Độ dài warm-up:** [SUY LUẬN] Ở 720p, 20 warm-up mất khoảng 0.3–0.4 s và 120 warm-up khoảng 1.8–2.0 s (mỗi lần 15–17 ms). Trong Nsight, pha chậm kéo dài đến lượt đo 7, tức khoảng 8 lần chạy kể cả warm-up. Mức 120 dùng để kiểm trường hợp pha chậm phụ thuộc thời gian chứ không phụ thuộc số lần chạy.
- **Kết quả:** `output/offset_experiment/default_w1-20-120/` gồm `runs.csv`, `gpu_samples.csv`, `cpu_samples.csv`, `corr_clock_p4.csv`, `run_order.csv`, `paired_diff.csv` và `summary.json`.

### 5.3 Kết quả (chờ số)

Điều kiện chạy: GPU ⟨…⟩, driver ⟨…⟩, commit ⟨…⟩, thời gian đo ⟨…⟩ phút. Pstate gặp trong log: ⟨…⟩. Lý do hạ xung gặp trong log: ⟨…⟩.

**(a) Tương quan xung SM với P4 theo từng lượt** (`corr_clock_p4.csv`; Spearman tính trên hạng trong từng (cặp, bản)):

| warm-up | số lượt | Spearman(clocks.sm, P4) | Spearman(clocks.sm, P2) | Spearman(tải CPU, P2) | clocks.sm min–max (MHz) | median sample_gap_ms |
|---|---|---|---|---|---|---|
| 1 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| 20 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| 120 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

**(b) Theo thứ tự lượt trong tiến trình** (`run_order.csv`; median qua 60 tiến trình mỗi ô):

| warm-up | bản | lượt 1 | lượt 2 | lượt 3 | lượt 5 | lượt 7 | lượt 10 | bước nhanh lên / chậm đi |
|---|---|---|---|---|---|---|---|---|
| 1 | V6 | P4 ⟨…⟩ ms · SM ⟨…⟩ MHz | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ / ⟨…⟩ |
| 1 | V7 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | |
| 20 | V6 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ / ⟨…⟩ |
| 20 | V7 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | |
| 120 | V6 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ / ⟨…⟩ |
| 120 | V7 | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | |

**(c) Hiệu V7 − V6 theo cặp vòng** (`paired_diff.csv`, hàng ALL; median của từng tiến trình, ghép theo (warm-up, cặp, vòng); n = 60 mỗi ô):

| warm-up | P2 median (IQR) | P3 | P4 | P5 | E2E |
|---|---|---|---|---|---|
| 1 | ⟨…⟩ (⟨…⟩) | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| 20 | ⟨…⟩ (⟨…⟩) | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |
| 120 | ⟨…⟩ (⟨…⟩) | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ | ⟨…⟩ |

Theo từng cặp: xem các hàng `pair_id` trong `paired_diff.csv`.

### 5.4 Cách đọc (tiêu chí định trước, chưa áp dụng)

- **H3 (xung SM) được xác nhận** nếu (a) cho Spearman(clocks.sm, P4) âm rõ ở warm-up 1, và (b) cho thấy lượt có P4 cao trùng với lượt có xung SM thấp. Kết luận lúc đó: ⟨…⟩.
- **Warm-up dài loại được pha chậm** nếu ở warm-up 20 hoặc 120, P4 theo thứ tự lượt gần như phẳng và số bước nhanh lên gần 0. Kết luận: ⟨…⟩.
- **Độ lệch V6/V7 ở Mục 2 là do khối đo, không do code,** nếu hiệu P2, P3, P4 ở (c) có median gần 0 và IQR bao quanh 0 ở mọi mức warm-up, trong khi P5 vẫn khác. Kết luận: ⟨…⟩.
- Nếu không tiêu chí nào thỏa: ⟨…⟩.

### 5.5 Hạn chế đã biết

- Thời điểm từng lượt là ước lượng (xem 5.2). Phép ghép nvidia-smi với từng lượt không chính xác hơn khoảng một chu kỳ lấy mẫu.
- Colab chạy trên máy ảo, nên các điều kiện máy ngoài GPU (CPU dùng chung, nhiệt) không kiểm soát được. Chỉ biến thể `--lock-sm-clock` mới kiểm được quan hệ nhân quả, và VM có thể từ chối lệnh khóa xung.
