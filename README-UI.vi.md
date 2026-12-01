# Layor — ứng dụng Android

Layor được viết bằng Java/XML, dùng màu tím lavender, mint và nền tối. Mở thư mục repo hiện tại trong Android Studio, chờ Gradle Sync rồi chạy cấu hình `app`. Android package là `com.layor.app`.

## Kết nối backend

Backend FastAPI phải chạy và tải được model trước khi gửi bài nhạc. Ở thư mục repo, chạy:

```bash
./start-backend.command
```

Android Emulator dùng `http://10.0.2.2:8000` theo mặc định. Điện thoại thật cần được build với địa chỉ IP LAN của máy chạy backend; hai thiết bị cần cùng mạng. Ví dụ: `./gradlew :app:assembleDebug -PLAYOR_API_BASE_URL=http://192.168.1.20:8000`.

Kiểm tra backend tại `http://localhost:8000/health`; phản hồi cần có `"ready": true`. Nếu model chưa được đặt trong `backend/checkpoints` hoặc Hugging Face chưa được cấu hình, backend sẽ báo chưa sẵn sàng.

## Dùng app

1. Chọn tệp WAV, MP3, FLAC hoặc M4A.
2. Gửi bài lên backend và theo dõi tiến độ.
3. Nghe riêng vocals, drums, bass hoặc other, hoặc chỉnh âm lượng từng stem.
4. Lưu một track hoặc cả bốn track WAV.

File được lưu vào `Downloads/Layor`. Slider và solo/mute chỉ tác động tới âm thanh phát trong app; file WAV tải về giữ nguyên output từ backend.
