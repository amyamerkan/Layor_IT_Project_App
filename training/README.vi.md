# Huấn luyện và đánh giá model Layor

Thư mục này chứa mã nguồn PyTorch dùng để audit MUSDB18-HQ, huấn luyện DemucsLite V2, tùy chọn fine-tune HTDemucs, xuất checkpoint và đánh giá trên các bài hát hoàn chỉnh. Tên DemucsLite V2 chỉ kiến trúc model; Layor là tên ứng dụng.

## Dữ liệu

Tải MUSDB18-HQ từ nguồn có giấy phép phù hợp và giải nén riêng. Repo không chứa dataset. Mỗi bài cần có `mixture.wav`, `vocals.wav`, `drums.wav`, `bass.wav` và `other.wav`, cùng sample rate 44.1 kHz, stereo và số frame khớp nhau.

Trên Colab, mở `main_v2_training_colab.ipynb` để train Lite V2 hoặc `main_improved_colab.ipynb` để dùng thêm luồng so sánh HTDemucs. Chọn GPU trước khi chạy. Notebook tạo code từ các module trong cell và giữ dataset/checkpoint trên Drive; WAV được giải nén vào ổ runtime Colab.

## Chạy bằng Python

Dùng Python 3.10–3.12, PyTorch phù hợp với CUDA của máy, FFmpeg và các thư viện trong `requirements.txt`. Với luồng chỉ train Lite, có thể dùng `requirements-lite.txt`.

```bash
cd training
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Audit dataset trước khi train để tạo manifest:

```bash
python -m audio_sep.data /duong/dan/musdb18hq --output data/manifest.json
```

Manifest mặc định kiểm tra split chính thức, metadata, audio hữu hạn và sai số giữa mixture với tổng stem. Dataset phải có 100 bài train và 50 bài test; 14 bài train được dành riêng làm validation. Chỉ dùng validation để chọn checkpoint/hyperparameter; test để đánh giá cuối.

Ví dụ train Lite V2:

```bash
python -m audio_sep.train \
  --manifest data/manifest.json \
  --run-dir runs/layor_v2 \
  --kind lite \
  --epochs 100 \
  --device cuda
```

Trainer lưu `last.pth`, `best.pth`, `best_model.pth`, `history.csv` và `config.json`. Mặc định chọn checkpoint theo trung bình giữa SI-SDR toàn stem và SI-SDR vocals; có thể chọn `--selection-metric validation_snr` để tái lập tiêu chí của run cũ. Chỉ số chọn model là chỉ số trên validation, không phải kết quả test hay cam kết chất lượng.

Để resume một run, giữ cùng manifest, loss và thiết lập huấn luyện, tăng `--epochs` nếu cần rồi thêm `--resume`. Trainer tự đọc lại tiêu chí và augmentation cũ nếu các cờ đó không được truyền; muốn đổi cấu hình thì bắt đầu thư mục run mới. Có thể chuyển AMP sang FP32 khi resume bằng `--no-amp`.

Checkpoint export chỉ chứa trọng số model đã chọn và metadata cần cho inference. Kiểm tra checksum trước khi triển khai; không commit model weights hoặc audio vào Git.

## Đánh giá và suy luận

`audio_sep.evaluate` hỗ trợ checkpoint Lite, checkpoint fine-tune và model Demucs chính thức. Dùng một manifest cố định và cùng split khi so sánh; giữ kết quả trên toàn bộ tập, ghi rõ metric, sample rate, source order, overlap và phiên bản checkpoint.

Ví dụ suy luận một file:

```bash
python -m audio_sep.inference input.wav \
  --checkpoint runs/layor_v2/best_model.pth \
  --output output/
```

Các WAV xuất trực tiếp từ trainer giữ float để tránh clipping. API backend xuất PCM16 với cùng một hệ số peak cho cả bốn stem nhằm giữ cân bằng tương đối.

## Đồng bộ notebook từ mã nguồn

Sau khi sửa module hoặc test, dựng lại notebook Colab:

```bash
python build_notebook.py
```

Notebook được sinh từ các file Python và test hiện tại; không sửa notebook riêng rồi giả định mã nguồn đã được cập nhật theo.
