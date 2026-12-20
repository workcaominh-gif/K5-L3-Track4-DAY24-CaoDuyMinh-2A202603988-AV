# Báo cáo Day 24 · AV

- Họ tên: Cao Duy Minh. MSSV: 2A202603988. Level L3. Python 3.12.2, NumPy 2.5.5 (venv `src/av/.venv`, không commit).
- Commit chạy thí nghiệm (cột `commit` của `results/runs.csv` cho `predict A/B/C`, `A`, `B`, `C`, `all`, `diagnose`): `49d5a86`. Commit chẩn đoán trước reveal: `636875e` (`docs: record diagnosis before reveal`). Commit sau reveal: `docs: record reveal results`.
- Verifier: `python verify.py --mssv 2A202603988 --rerun` cho `60/60 mục PASS`, không có `WARN`. Số tổng hợp của verifier (trung vị 4 seed eval, mô phỏng 2D, cấu hình đã chốt): rmse_pos 0.53459 m, MOTA 0.87569, HOTA 0.72026, IDF1 0.88859, NIS/dof 1.03904, NIS trong dải 0.96416, NEES trong dải 0.74027, FDE@6 s 1.32746 m, độ đúng chẩn đoán 1.00000. Mọi chỉ số vượt ngưỡng của `src/av/RUBRIC.md`.
- Tệp kết quả: `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`. Số trong báo cáo làm tròn 3 chữ số từ các tệp này; "tuning" và "eval" là trung bình 4 seed của split đó, trừ khi ghi khác.
- Dùng AI: mã trong `solution.py` và báo cáo này do Claude (trợ lý AI) viết theo yêu cầu của học viên; học viên chưa rà soát lại khi nộp bài (đính chính: bản trước ghi nhầm là đã xem lại). Ba dự đoán A, B, C do trợ lý soạn trước khi chạy, học viên chưa duyệt; chúng được ghi nguyên văn bên dưới cùng hash trong `results.json`.
- Bonus (`ci_fuse`, `oosm_reprocess`, `cusum`): không làm. Runner chỉ gọi các hàm này qua `ReprocessTracker`, không nằm trong luồng chọn tham số của TN A–C nên không có cách chọn chúng trên tuning. Bốn test bonus ở trạng thái skipped. Không làm bonus Data-VF-lab24.

## A · Lag và độ tươi

- Dự đoán (ghi 2026-12-11T09:39:25+07:00, sha `739a2de95910`, trước lần chạy A đầu tiên 09:39:50): "sắp xếp theo time stamp với lag nhỏ hơn 0,10 s (độ trễ lớn nhất của LiDAR) sẽ bỏ nhiều số đo đến muộn nên RMSE vị trí tăng rõ, điểm gãy nằm quanh lag 0,10 đến 0,15 s; từ 0,15 s trở lên RMSE gần phẳng. Dùng giờ đến thay vì time stamp lệch vị trí khoảng v·Δt = 11 × 0,05 đến 0,10 ≈ 0,55 đến 1,1 m nên tệ hơn trên cùng lag 0,15 s."
- Bảng TN A, trung bình 4 seed, đơn vị: rmse_pos (m), NIS/dof, tỉ lệ trong dải, MOTA. Cột `n_late` là số đo bị bỏ vì đến muộn hơn tracker. Tiêu chí chọn trên tuning: rmse_pos nhỏ nhất. Cấu hình chọn: time stamp, lag 0.05 s.

| split | nguồn thời gian | lag (s) | rmse_pos | nis_mean | nis_in_band | nees_in_band | MOTA | HOTA | n_late |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tuning | stamp | 0.0 | 0.585 | 1.039 | 0.962 | 0.769 | 0.889 | 0.744 | 0 |
| tuning | stamp | **0.05** | **0.559** | 1.042 | 0.961 | 0.775 | 0.881 | 0.750 | 0 |
| tuning | stamp | 0.10 | 0.618 | 0.982 | 0.959 | 0.746 | 0.856 | 0.715 | 0 |
| tuning | stamp | 0.15 | 0.658 | 0.980 | 0.960 | 0.730 | 0.849 | 0.713 | 0 |
| tuning | stamp | 0.25 | 0.680 | 0.980 | 0.960 | 0.706 | 0.839 | 0.699 | 0 |
| tuning | stamp | 0.40 | 0.709 | 0.980 | 0.960 | 0.702 | 0.824 | 0.677 | 0 |
| tuning | arrival | 0.15 | 0.668 | 1.056 | 0.961 | 0.604 | 0.868 | 0.684 | 0 |
| eval | stamp | 0.05 | 0.593 | 1.096 | 0.963 | 0.618 | 0.805 | 0.701 | 0 |

- Phép tính v·Δt: ego chạy khoảng 11 m/s (median `ego` v = 11.001 m/s trên seed tuning đầu). Độ trễ đo trên dữ liệu (`t_arrive − t`) là LiDAR 0.10 s, radar 0.05 s, camera 0.08 s. Lùi một số đo theo độ trễ ấy tương ứng độ lệch vị trí 11 × 0.10 = 1.10 m (LiDAR), 11 × 0.05 = 0.55 m (radar), 11 × 0.08 = 0.88 m (camera). Với lag 0.40 s, 11 × 0.40 = 4.4 m.
- Đối chiếu dự đoán. Sai về điểm gãy: không có số đo nào bị bỏ ở mọi lag kể cả lag 0 (`n_late` = 0 ở mọi hàng), nên không có điểm gãy do bỏ số đo; RMSE tuning tăng gần đơn điệu theo lag từ 0.05 s (0.559 m) lên 0.40 s (0.709 m), và lag 0.0 (0.585 m) cũng kém hơn 0.05 s. Sai về độ lớn: dùng giờ đến thay vì time stamp ở lag 0.15 s chỉ làm rmse_pos tăng 0.668 − 0.658 = 0.010 m, không phải 0.55 đến 1.1 m như phép tính v·Δt gợi ý (chênh MOTA 0.868 so với 0.849 còn nghiêng về arrival). Đúng một nửa: lag lớn hơn 0.15 s làm RMSE tăng chứ không phẳng. Cơ chế chưa kiểm chứng: tôi chưa tách riêng nguyên nhân RMSE tăng theo lag (nghi do track giữ trạng thái cũ hơn lúc chấm), và cũng chưa giải thích được vì sao nguồn arrival gần như bằng stamp; hai điểm này là giả thuyết, không phải kết luận. Một quan sát có đo: cả ba độ trễ danh định (0.10, 0.05, 0.08 s) đều nhỏ hơn hoặc bằng 0.10 s, và với radar 20 Hz stamp t + 0.05 và LiDAR stamp t cùng đến lúc t + 0.10 s, nên (suy ra từ độ trễ, chưa in thứ tự xử lý) ở lag 0 hai cảm biến đến cùng một bước và được sắp theo time stamp trong bước đó.
- Eval chỉ chạy cấu hình đã chốt (stamp, 0.05 s): rmse_pos 0.593 m, MOTA 0.805, NIS/dof 1.096, NIS trong dải 0.963. Số này nằm trên tuning cùng cấu hình (rmse_pos 0.559 m) cộng 0.034 m.

## B · Quỹ đạo và quyết định

- Dự đoán ban đầu (ghi 09:40:14, sha `dd2611d80df9`, trước lần chạy B 09:40:21): ADE và FDE@6 s của mode xác suất cao nhất (đa mode) gần với CV, CTRV kém hơn; minFDE của đa mode thấp hơn FDE@6 nhưng brier-minFDE cao hơn minFDE vì phạt (1 − p)²; ngưỡng p* thấp (0.05 đến 0.1) cảnh báo sớm hơn nhưng thêm báo giả, nên chi phí cực tiểu ở p* thấp đến vừa, không phải 0.5.
- Lag dùng cho B: 0.05 s (đã chốt ở A). Bảng dự đoán, tuning (4 seed sạch), ADE tổng hợp qua 12 mốc 0.5 đến 6.0 s, FDE tại 1, 3, 6 s, miss = FDE@6 s > 2 m, đơn vị m. Mô hình chọn trên tuning theo FDE@6 nhỏ nhất: đa mode.

| mô hình | ADE | FDE@1 s | FDE@3 s | FDE@6 s | miss rate | minFDE@6 | brier-minFDE@6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CV | 1.294 | 0.582 | 1.189 | 2.220 | 0.331 | 2.220 | 2.220 |
| CTRV | 2.074 | 0.627 | 1.749 | 4.188 | 0.585 | 4.188 | 4.188 |
| đa mode (top-1 cho ADE/FDE) | 0.754 | 0.368 | 0.703 | 1.247 | 0.191 | 0.814 | 0.969 |

- Eval, đa mode (cấu hình chốt), trung bình 4 seed: ADE 0.754 (tuning) so với eval từng seed 0.904, 0.705, 0.818, 0.816; FDE@6 s 1.405, 1.168, 1.340, 1.315 m (trung vị 1.327 m); CV cùng seed có FDE@6 s 2.513, 1.981, 2.235, 2.042 m; CTRV 5.380, 3.782, 4.821, 4.903 m.
- Bảng chi phí cảnh báo của đa mode theo p* trên tuning (chi phí = 4 × bỏ sót + báo giả, trung bình 4 seed; lead tính trên các seed có cảnh báo đúng, giây):

| p* | chi phí | số seed cảnh báo đúng | báo giả mỗi seed | báo giả/phút | lead trung bình (s) |
|---:|---:|---:|---|---:|---:|
| 0.05 | 12.000 | 4/4 | 12, 6, 21, 9 | 20.000 | 2.263 |
| 0.1 | 2.250 | 4/4 | 2, 0, 7, 0 | 3.750 | 0.388 |
| 0.2 | 2.000 | 4/4 | 2, 0, 6, 0 | 3.333 | 0.263 |
| **0.3** | **1.500** | 4/4 | 2, 0, 4, 0 | 2.500 | 0.138 |
| 0.5 | 1.750 | 3/4 | 2, 0, 1, 0 | 1.250 | 0.100 |

- So p* chọn (0.3) với mốc 0.2 trên tuning: chi phí 1.500 so với 2.000 (khác 2 báo giả trên seed thứ ba, 4 so với 6, tức khác biệt nằm ở một seed). Trên eval, tại p* = 0.3, chi phí từng seed là 4.0, 8.0, 2.0, 0.0: hai seed không cảnh báo đúng trong cửa sổ 3.5 s trước lúc xâm nhập (một seed thêm 4 báo giả), hai seed cảnh báo đúng với lead 0.0 s, tức phát đúng lúc tâm xe cắt làn qua vạch. Chi phí eval trung bình 3.5 so với 1.5 trên tuning, nên chọn p* trên 4 seed không ổn định; tôi không có hàng eval ở p* = 0.2 để so (runner chỉ ghi eval tại ngưỡng đã chọn).
- Đối chiếu dự đoán. Sai về ADE/FDE: đa mode không "gần CV" mà tốt hơn rõ (FDE@6 s 1.247 so với 2.220 m, ADE 0.754 so với 1.294 m, miss 0.191 so với 0.331); CTRV kém hơn CV đúng như dự đoán (FDE@6 s 4.188 m). Đúng về minFDE và brier: minFDE 0.814 < FDE@6 s 1.247, và brier-minFDE 0.969 > minFDE 0.814; hiệu 0.155 là trung bình của (1 − p_best)², và nó chỉ đổi theo xác suất, không đổi minFDE (test `test_todo7_brier_changes...`). Đúng một phần về p*: p* = 0.05 cho chi phí lớn nhất (12.0, 20 báo giả/phút) chứ không phải lựa chọn tốt; p* = 0.3 tốt nhất, và p* = 0.5 bắt đầu bỏ sót (3/4 seed).
- Độ hiệu chỉnh xác suất: xác suất viết tay (prior 0.8/0.1/0.1 nhân hợp lý Gauss của vận tốc ngang) chưa được kiểm bằng biểu đồ độ tin cậy; tôi chỉ có bằng chứng gián tiếp. Chi phí nhảy từ 2.250 (p* = 0.1) lên 12.000 (p* = 0.05) khi p* xuống dưới prior 0.1 của các mode đổi làn, gợi ý mode đổi làn luôn có xác suất cỡ prior dù xe không đổi làn, nên ngưỡng quanh prior không phân biệt được (đây là diễn giải, chưa kiểm riêng). Brier − minFDE trung bình 0.155 cho thấy p_best trung bình không gần 1.
- ADE/FDE đo sai số của mode top-1, còn luật phanh phát khi bất kỳ mode nào có p ≥ p*, đưa tâm xe qua vạch làn ego trong 3 s và TTC < 3 s. Vì vậy FDE@6 s thấp nhất (đa mode) không suy ra được p* hay chi phí: chi phí nhạy với số báo giả (4 so với 12 ở các p* khác nhau) và với việc cảnh báo có rơi vào cửa sổ 3.5 s trước lúc xâm nhập hay không, những thứ ADE không đo. Cảnh báo đúng chỉ tính khi phát trong 3.5 s trước lúc xâm nhập (kể cả đúng lúc xâm nhập); xe đã ở làn ego bị loại.

## C · Chẩn đoán

- Dự đoán ban đầu (ghi 09:40:28, sha `f77009fa2e02`, trước lần chạy C 09:41:12): GLR bias vượt ngưỡng khi innovation chuẩn hoá lệch đều sau onset; GLR latency thắng khi innovation tỉ lệ với đạo hàm theo thời gian; dropout lộ ra bằng khoảng trống time stamp lớn hơn 1 s và không sửa được bằng bù; bias camera tỉ lệ theo tầm xa nên onset ước muộn hơn lỗi thật; bù lỗi hạ NIS và RMSE, còn `refine_tau` cải thiện thêm khi lỗi là latency.
- Commit chẩn đoán trước reveal: `636875e`. Thời điểm hai bước: `diagnose` ghi 2026-12-11T09:42:32.930394+07:00, `reveal` ghi 2026-12-11T09:42:51.283501+07:00. `runs.csv` có `diagnose` trước `reveal` và verifier báo PASS "Commit chẩn đoán trước reveal" và "Chạy lại diagnose không dùng ground truth".
- Cách chẩn đoán (`diagnose` trong `solution.py`): (1) dropout nếu có khoảng trống time stamp liên tiếp của một cảm biến lớn hơn 1 s, onset là time stamp cuối trước khoảng trống đầu tiên; (2) bias và latency bằng GLR trên tổng tích luỹ ngược của innovation bỏ-một-cảm-biến chuẩn hoá (`nu/sd`, `g/sd`), có thống kê `|Σnn|²/n` cho bias và `(Σgn·nn)²/Σ|gn|²` cho latency (chỉ nhận khi τ nằm trong (0.1, 1) s), điểm = thống kê / 150; (3) cảm biến lành bị "vạ lây" qua track hợp nhất nên có thể cũng có điểm cao, vì vậy trong các cảm biến có điểm ≥ 0.5 × điểm cao nhất chọn cảm biến có onset sớm nhất. Ngưỡng 150, tỉ lệ 0.5 và ngưỡng 1 s chọn bằng cách chạy trên 4 seed tuning với 36 tổ hợp cảm biến × loại lỗi (tự gắn lỗi onset 10 s vào dữ liệu tuning, cho 36/36 đúng loại lỗi và cảm biến) cộng 4 seed tuning sạch (không báo lỗi); không dùng nhãn eval.
- Bảng đối chiếu trên eval (`results/C.csv`, cấu hình chốt `refine_tau = False`):

| seed (3 số cuối) | chẩn đoán | thật (sau reveal) | correct | onset ước / thật (s) | onset_error | NIS trước → sau | MOTA trước → sau | rmse_pos trước → sau (m) |
|---|---|---|---|---|---:|---|---|---|
| ...055 | camera dropout | camera dropout | true | 8.55 / 8.62 | 0.070 | 1.069 → 1.069 | 0.886 → 0.886 | 0.676 → 0.676 |
| ...711 | lidar dropout | lidar dropout | true | 8.40 / 8.47 | 0.070 | 1.045 → 1.045 | 0.878 → 0.878 | 0.534 → 0.534 |
| ...876 | radar latency (τ̂ = 0.400 s) | radar latency, 0.4 s | true | 8.45 / 8.44 | 0.010 | 1.141 → 1.033 | 0.707 → 0.873 | 0.569 → 0.531 |
| ...639 | radar latency (τ̂ = 0.382 s) | radar latency, 0.4 s | true | 9.20 / 9.18 | 0.020 | 1.128 → 1.031 | 0.747 → 0.802 | 0.594 → 0.536 |

- Độ đúng chẩn đoán eval: 4/4 = 1.000, onset_error lớn nhất 0.070 s. Với dropout, `pre_*` bằng `*` vì `fix_from` không sửa được dropout (trả về `prev`), nên tracker chạy thường. Dropout cắt 2.2 đến 3.0 s, dài hơn `max_coast` = 1.5 s: track đã xác nhận bị bỏ trong lúc mất số đo và phải xác nhận lại sau 4 lần ghép; gating chỉ loại nhiễu, không tạo số đo cho khoảng trống, nên coast và gating không bù được.
- Tuning (có lỗi công bố; cùng cấu hình `refine_tau = False`): radar bias onset 10.0 (onset_error 0.0), MOTA 0.181 → 0.782, rmse_pos 1.326 → 0.568 m, NIS/dof 1.124 → 1.043 (cải thiện lớn nhất). Lidar dropout onset 9.9. Camera latency onset 10.15 (error 0.15), τ̂ trong chẩn đoán 0.396 s, nhưng sau bù rmse_pos tăng 0.534 → 0.793 m và MOTA giảm 0.899 → 0.798; với `refine_tau = True` (τ̂ = 0.534 s từ TODO 5) rmse_pos 0.811 m, MOTA 0.816. Camera bias onset ước 23.55 s trên lỗi thật 10.0 s (onset_error 13.55 s), rmse_pos 0.651 → 0.655 m, tức không lợi.
- `refine_tau`: trung bình rmse_pos tuning là 0.664 m với False và 0.668 m với True (lệch 0.004 m, chủ yếu từ seed camera latency), nên chọn False theo luật chọn trên tuning. Trên eval không có lỗi nào dùng `refine_tau` (hai lỗi latency là radar, nhưng `tau_hat` = None vì chọn False; τ̂ chẩn đoán đã gần 0.4 s).
- Dự đoán đúng/sai theo dữ liệu. Đúng: bias và latency tách được bằng hai thống kê GLR (36/36 trên lưới tuning, 4/4 trên eval); dropout lộ bằng khoảng trống time stamp; bias camera ước muộn (23.55 s so với 10.0 s). Sai: bù lỗi không luôn hạ RMSE (camera latency tuning tăng 0.534 → 0.793 m, camera bias gần như không đổi), và `refine_tau` không giúp trên tuning. Nguyên nhân camera latency xấu đi sau bù tôi chưa kiểm chứng.
- Vì sao camera bias onset ra muộn (chưa kiểm chứng): bias camera gồm bearing cộng 0.08 rad và range nhân 1.12 nên range lớn dần theo tầm xa, và camera chỉ thấy mục tiêu gần (tầm 60 m), nên thống kê GLR dễ chọn onset muộn. Onset này nhạy với lag: trong lúc khảo sát (không phải số nộp) cùng seed ra 12.95 s ở lag 0.15 s, còn bản nộp (lag 0.05 s) ra 23.55 s; tôi chưa tìm ra nguyên nhân chính xác, nên đây là giới hạn của bộ chẩn đoán chứ không phải kết luận về camera.

## Giới hạn và tái lập

- Ba giới hạn (kèm điều kiện):
  1. Nhiễu radar mô phỏng so với thực tế: radar trong mô phỏng là Gaussian với σ theo tầm (`NOISE_TUNED`, đã chỉnh cho cảnh mưa đêm của kịch bản, hệ số 1.1) và không có phản xạ đa đường, sai số heavy tail hay clutter chưa mô hình hoá ngoài vài điểm Poisson. Ngưỡng 150 của GLR và hệ số 0.5 chỉ chứng minh trên mô phỏng này (một lỗi mỗi seed, onset 8 đến 12 s); trên xe thật innovation không trắng và thống kê sẽ vượt ngưỡng sớm hơn, nên chưa suy ra được cho radar thật.
  2. Mẫu nhỏ và một kịch bản: 4 seed tuning, 4 seed eval, một đường cao tốc ba làn với một xe cắt làn. p* = 0.3 chọn trên tuning (chi phí 1.5) cho chi phí eval trung bình 3.5 (hai seed không báo kịp), nên khác biệt giữa p* = 0.2, 0.3, 0.5 ở mức một báo giả của một seed là không đáng tin. Seed eval không có lỗi bias nào (hai dropout, hai latency radar) nên độ chính xác 4/4 không nói gì về bias camera, lỗi mà tuning cho onset_error 13.55 s.
  3. Chẩn đoán dựa trên một lỗi một lúc và các trọng số quyết định chọn tay: quy tắc "onset sớm nhất trong các cảm biến đủ mạnh" giả định lỗi một cảm biến; lỗi đồng thời hoặc cảm biến khoẻ có onset sớm hơn do ngẫu nhiên sẽ làm sai. Thêm vào đó lag 0.05 s chọn ở A nhờ độ trễ cảm biến đã biết (0.10, 0.05, 0.08 s) và nguồn arrival gần bằng stamp, chưa chắc áp dụng khi độ trễ thay đổi theo tải thật.
- Lệnh chạy lại (từ `src/av/`, venv đã cài `requirements.txt`): `python -m pytest -q tests` (27 passed, 4 skipped), `python run_lab.py all --mssv 2A202603988` (đã chạy trước reveal), `python verify.py --mssv 2A202603988 --rerun`.
- Kết quả verifier: 60/60 mục PASS, không `WARN`. Chạy lại A, B, C và diagnose khớp tệp đã nộp trong dung sai 0.0001, không dùng ground truth cho diagnose. `runs.csv` còn giữ hàng `check` đầu tiên báo lỗi (khi các TODO chưa làm).
- Bonus: không làm (xem phần đầu báo cáo).
