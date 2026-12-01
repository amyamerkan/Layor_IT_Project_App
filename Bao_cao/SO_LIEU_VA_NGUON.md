# Số liệu và nguồn đối chiếu

Ngày rà soát source: 01/12/2026. Tên ứng dụng: Layor; package Android: `com.layor.app`. Mã model giữ tên kỹ thuật DemucsLite V2. Workspace hiện không chứa file checkpoint `.pth` hoặc bộ dữ liệu MUSDB18-HQ; vì vậy kiểm thử hiện tại không thể xác nhận chất lượng phân tách bằng model thật.

## Số liệu thực nghiệm được trích từ tài liệu tiến độ

| Nguồn | SDR* trung bình dB | SDR* trung vị dB | Phase MAE độ | Leakage dB |
| --- | ---: | ---: | ---: | ---: |
| Vocals | 1,854 | 2,329 | 31,393 | -11,089 |
| Drums | 1,945 | 1,740 | 42,673 | -20,083 |
| Bass | 0,765 | 1,828 | 38,165 | -8,554 |

Nguồn: PDF `TIẾN ĐỘ TUẦN (1).pdf`, trang 14; tài liệu ghi 50 bài test MUSDB18-HQ, Tesla T4, segment 6 giây, overlap 25%, RTF trung bình 0,005. Không có CSV từng track, hash checkpoint hoặc log timing gốc để tái kiểm chứng. “SDR*” giữ nhãn lịch sử trong PDF; công thức trang 11 là SNR waveform, chưa xác nhận là BSS Eval SDR. Không điền giá trị cho Other khi nguồn không báo.

Dữ liệu biểu đồ: `data/ket_qua_tuan4.csv`; hình: `figures/week4_sdr.png` và `.svg`. Bảng nghiên cứu Spleeter nằm tại `data/sdr_nghien_cuu.csv` và được vẽ riêng; đó là số liệu công bố, không phải kết quả chạy baseline trong dự án.

## Checkpoint V2 đã xác minh trong lần chạy trước

| Thuộc tính | Giá trị lịch sử |
| --- | --- |
| Tên file lúc xác minh | `best_model.pth` |
| Epoch | 100 |
| Trọng số chọn | EMA |
| Best validation SNR | 3,539064884 dB |
| Số phần tử tham số | 10.309.704 |
| Kích thước | 41.307.935 byte |
| SHA-256 | `c8afd78e8f49dfcde538f008345c9bdd64c305d88da9386b50138ebe3b36c5d3` |
| Có trong workspace hiện tại | Không |

Metadata/hash được lưu trong `data/checkpoint_verified.json`. Đây là bằng chứng lịch sử; không khẳng định backend hiện đang nạp checkpoint đó. Export không lưu toàn bộ `training_config`, `history` hoặc kết quả theo từng source. Vì vậy cấu hình trong tài liệu huấn luyện mô tả mặc định của code, không xác nhận toàn bộ cấu hình thực tế của run này. Trainer mới mặc định dùng channels=64, max_channels=768, dconv_depth=3 và bật LowFreqSpecialistCNN; checkpoint lịch sử dùng channels=32, max_channels=512, dconv_depth=2 và không có nhánh đó. Chưa có checkpoint hay benchmark cho cấu hình mới trong workspace.

## Hiện trạng source và kiểm chứng

| Hạng mục | Hiện trạng |
| --- | --- |
| Android | App label Layor, applicationId `com.layor.app`; URL mặc định Emulator `http://10.0.2.2:8000`, cấu hình lại bằng `LAYOR_API_BASE_URL` lúc build |
| Backend | API FastAPI; local storage mặc định, adapter Azure Blob tùy chọn; thiếu checkpoint thì `/health` báo chưa sẵn sàng |
| Trạng thái job | Bản ghi JSON đọc/ghi qua storage; inference đang chạy không tự resume sau khi tiến trình dừng |
| Backend tests | 8 pass, 0 fail; separator giả lập, WAV tổng hợp; không đo chất lượng nhạc |
| Training tests | 36 pass, 0 fail, 2 skip trong 38 test; hai ca cần gói Demucs đã skip |
| Android | `assembleDebug`, `testDebugUnitTest`, `lintDebug` hoàn tất thành công trong phiên kiểm chứng |
| Docker Compose | `docker compose config -q` hợp lệ; chưa xác nhận build image hoặc deployment |
| Model thật | Không có checkpoint trong workspace; chưa chạy real-model smoke hoặc benchmark chất lượng ở lượt kiểm chứng hiện tại |

Các unit test dùng dữ liệu tổng hợp và xác nhận hợp đồng API, cấu hình checkpoint, định dạng WAV, cùng các đường huấn luyện Lite có thể kiểm tra CPU. Chúng không thay thế đánh giá trên MUSDB18-HQ. Run huấn luyện epoch 100 và API smoke với checkpoint thật là hồ sơ trước đây, không phải lượt chạy hiện tại.

## Phép tính và giới hạn suy luận

- Trung bình ba giá trị SDR* trung bình tuần 4: `(1.854 + 1.945 + 0.765) / 3 = 1.521333333` dB; không phải trung bình bốn stem.
- Median trừ mean: Vocals `0.475`, Drums `-0.205`, Bass `1.063` dB.
- Chênh tham số giữa model gốc và export V2 lịch sử: `10.314.056 - 10.309.704 = 4.352`, khoảng `0,0422%`; không suy ra tốc độ hoặc VRAM.
- Dung lượng export lịch sử: `41.307.935 / 1.048.576 = 39,3943` MiB.
- Crop 6 giây ở 44.100 Hz: `264.600` mẫu mỗi kênh.

## Dữ liệu cần có để nâng cấp kết luận

1. Checkpoint tương thích cùng `history.csv`, `config.json`, manifest và audit dữ liệu.
2. JSON kết quả trên cùng 50 bài test cho mỗi checkpoint, với metric và cách tổng hợp giống nhau.
3. Kết quả `museval` nếu cần báo BSS Eval SDR.
4. Log timing, RAM/VRAM, thiết bị, warm-up và hash checkpoint.
5. Audio mẫu cùng biên bản nghe thử và phép đo độ lệch playback của bốn stem.

Không điền dữ liệu ước đoán vào các mục còn thiếu. Khi có benchmark mới, lưu mỗi giá trị cùng checkpoint, tập dữ liệu, cấu hình và nguồn.
