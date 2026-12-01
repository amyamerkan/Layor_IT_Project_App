# Layor

Layor là ứng dụng Android tách một bài nhạc thành bốn stem: vocals, drums, bass và other. Repo gồm app Android, API FastAPI, mã huấn luyện/đánh giá và tài liệu dự án.

## Cấu trúc

```text
Layor/
├── app/                 Ứng dụng Android, package com.layor.app
├── backend/             API, inference và model dùng khi triển khai
├── training/            Trainer, kiểm thử và notebook Colab
├── Bao_cao/             Báo cáo Word/Markdown, sơ đồ và số liệu
├── gradle/              Gradle wrapper
├── compose.yaml         Chạy backend bằng Docker
└── start-backend.command
```

## Bản bàn giao

- Báo cáo Word: [Bao_cao/Bao_cao_Layor.docx](Bao_cao/Bao_cao_Layor.docx)
- Nội dung báo cáo Markdown: [Bao_cao/BAO_CAO_DU_AN.md](Bao_cao/BAO_CAO_DU_AN.md)
- APK debug cài trên Android: [Layor-debug.apk](Layor-debug.apk)
- Gói source đã loại cache/build và model riêng: [Layor_source_bundle.zip](Layor_source_bundle.zip)

APK được giao riêng; gói source không nhúng checkpoint hoặc dữ liệu MUSDB18-HQ.

Model `.pth`, dữ liệu MUSDB18-HQ và thông tin đăng nhập không được nhúng trong repo. Đặt checkpoint tại `backend/checkpoints/best_model.pth` hoặc cấu hình tải model từ Hugging Face; xem [backend/checkpoints/README.md](backend/checkpoints/README.md).

## Chạy Android

Mở thư mục repo bằng Android Studio, dùng JDK 17 và Android SDK 37. Ứng dụng hỗ trợ Android 10 trở lên.

```bash
./gradlew :app:assembleDebug
```

APK debug được tạo tại `app/build/outputs/apk/debug/app-debug.apk`. Hướng dẫn giao diện và kết nối nằm trong [README-UI.vi.md](README-UI.vi.md).
URL backend mặc định cho Android Emulator là `http://10.0.2.2:8000`. Khi build cho điện thoại thật, truyền IP LAN của máy backend:

```bash
./gradlew :app:assembleDebug -PLAYOR_API_BASE_URL=http://192.168.1.20:8000
```

## Chạy backend trên Mac

Cần Python 3.12, FFmpeg và checkpoint model.

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Đặt model vào `backend/checkpoints/best_model.pth`, sau đó chạy `start-backend.command` ở thư mục repo. Android Emulator kết nối `http://10.0.2.2:8000`; điện thoại thật dùng IP LAN của máy chạy backend. API docs ở `http://localhost:8000/docs`.

Có thể dùng Hugging Face thay cho file cục bộ bằng cách đặt `HF_MODEL_REPO`, `HF_MODEL_FILE`, và nếu repo riêng tư thì `HF_TOKEN` trong môi trường shell trước khi chạy backend. Không đưa token vào Git.

## Chạy backend bằng Docker

Điền `.env` dựa trên `.env.example`, đặt checkpoint ở `backend/checkpoints/best_model.pth`, rồi chạy từ thư mục repo:

```bash
docker compose up --build
```

Storage cục bộ lưu trong Docker volume. Backend mặc định dùng một worker để trạng thái tác vụ nhất quán.

## Huấn luyện và đánh giá

Notebook Colab nằm trong `training/`. Dữ liệu MUSDB18-HQ phải được cung cấp riêng; repo không chứa audio. Hướng dẫn tạo manifest, huấn luyện, resume, xuất checkpoint và đánh giá ở [training/README.vi.md](training/README.vi.md). So sánh chất lượng cần chạy các mô hình trên cùng tập dữ liệu và cùng quy trình metric.

## Kiểm tra mã nguồn

```bash
cd backend && python -m unittest discover -s tests -v
cd ../training && python -m unittest discover -s tests -v
```

Các kiểm thử dùng audio tổng hợp để xác minh API, định dạng file, checkpoint và pipeline. Chúng không thay thế benchmark chất lượng trên MUSDB18-HQ.
