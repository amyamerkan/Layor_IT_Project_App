# Layor inference checkpoint

Place the exported `best_model.pth` in this folder for local runs and Docker Compose. The file is intentionally excluded from Git because it is a generated binary model. Alternatively, set `HF_MODEL_REPO` and `HF_MODEL_FILE`; use `HF_TOKEN` only for a private repository.

The backend checks checkpoint architecture, stem order, sample rate and optional SHA256 before accepting jobs. The API reports `ready: false` until a valid checkpoint loads.
