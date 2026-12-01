"""Deploy the Layor API to Modal with Azure-backed job and output storage."""
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        "demucs==4.0.1",
        "fastapi>=0.115,<1",
        "uvicorn",
        "python-multipart",
        "soundfile",
        "librosa",
        "numpy<2.3",
        "scipy",
        "huggingface_hub",
        "azure-storage-blob",
    )
    .add_local_dir("app", remote_path="/root/app")
    .add_local_dir("audio_sep", remote_path="/root/audio_sep")
)

app = modal.App("layor-separation-backend")
model_volume = modal.Volume.from_name("layor-model-cache", create_if_missing=True)


@app.function(
    gpu="T4",
    volumes={"/cache/models": model_volume},
    # Keep the existing Modal secret: it contains the repository's current cloud credentials.
    secrets=[modal.Secret.from_name("demucs-env-secrets")],
    scaledown_window=60,
    timeout=600,
)
@modal.asgi_app()
def fastapi_app():
    import os
    import sys

    os.environ["STORAGE_BACKEND"] = "azure"
    os.environ.setdefault("MODEL_CACHE_DIR", "/cache/models")
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from app.main import app as web_app

    return web_app
