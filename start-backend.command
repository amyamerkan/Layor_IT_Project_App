#!/bin/zsh
# Start the Layor API for the Android emulator or a phone on the LAN.
set -eu
PROJECT_ROOT="${0:A:h}"
cd -- "$PROJECT_ROOT/backend"
export STORAGE_BACKEND="${STORAGE_BACKEND:-local}"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-$PROJECT_ROOT/backend/checkpoints/best_model.pth}"
if curl --silent --fail --max-time 2 http://127.0.0.1:8000/health > /dev/null; then
  printf 'Server đang chạy. Trong app dùng: http://10.0.2.2:8000\n'
  exit 0
fi
if [[ ! -x .venv/bin/python ]]; then
  printf 'Chưa có môi trường Python. Xem README.md để cài backend Layor.\n'
  exit 1
fi
if [[ ! -f "$CHECKPOINT_PATH" && -z "${HF_MODEL_REPO:-}" ]]; then
  printf 'Chưa có model. Đặt best_model.pth tại backend/checkpoints hoặc cấu hình HF_MODEL_REPO.\n'
  exit 1
fi
printf 'Đang bật model. Giữ cửa sổ này mở khi dùng app.\n'
printf 'Địa chỉ trong Android Emulator: http://10.0.2.2:8000\n'
printf 'Trên điện thoại thật, dùng IP LAN của máy chạy backend.\n'
exec .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
