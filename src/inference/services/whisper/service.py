import logging
import re
import tempfile
from pathlib import Path
from typing import Any, Optional

import modal
import whisper
from pydantic import BaseModel

logger = logging.getLogger(__name__)

MODEL = {
    "name": "turbo",
    "device": "cuda",
    "transcribe_params": {
        "word_timestamps": True,
        "language": "en",
    },
}

CONTAINER = {
    "gpu": "A10G",
    "memory": 32768,
    "timeout": 7200,
    "scaledown_window": 120,
    "min_containers": 0,
    "max_containers": 5,
}

APP_NAME = f"whisper-{MODEL['name']}"


class InferenceInputs(BaseModel):
    google_drive_url: Optional[str] = None
    local_path: Optional[str] = None


def extract_gdrive_file_id(url: str) -> str:
    if not url:
        raise ValueError("URL cannot be empty")

    match = re.search(r'/file/d/([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)

    match = re.search(r'[?&]id=([a-zA-Z0-9_-]+)', url)
    if match:
        return match.group(1)

    if re.match(r'^[a-zA-Z0-9_-]+$', url):
        return url

    raise ValueError(f"Could not extract file ID from URL: {url}")


def download_from_gdrive(url: str, output_dir: str | None = None) -> str:
    import gdown

    file_id = extract_gdrive_file_id(url)
    download_url = f"https://drive.google.com/uc?id={file_id}"

    if output_dir is None:
        output_dir = tempfile.mkdtemp()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = str(output_path / "downloaded_file")

    logger.info(f"Downloading from Google Drive: {file_id}")
    downloaded_path = gdown.download(download_url, output_file, quiet=False, fuzzy=True)

    if downloaded_path is None:
        raise RuntimeError(f"Failed to download file: {url}")

    logger.info(f"Downloaded to: {downloaded_path}")
    return downloaded_path


app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install(
        "openai-whisper",
        "ffmpeg-python",
        "torch==2.1.0",
        "torchvision==0.16.0",
        "requests",
        "numpy==1.24.3",
        "fastapi",
        "uvicorn",
        "gdown",
        "pydantic",
    )
)


@app.cls(image=image, **CONTAINER)
class WhisperService:
    model: Any = None

    @modal.enter()
    def load_model(self) -> None:
        logger.info(f"Loading Whisper {MODEL['name']} model...")
        self.model = whisper.load_model(name=MODEL["name"], device=MODEL["device"])
        logger.info("Model loaded")

    def transcribe(self, file_path: str) -> dict[str, Any]:
        try:
            return self.model.transcribe(audio=file_path, **MODEL["transcribe_params"])
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {"error": str(e)}

    @modal.method()
    def transcribe_remote(self, file_path: str) -> dict[str, Any]:
        return self.transcribe(file_path)

    @modal.fastapi_endpoint(method="POST")
    def inference(self, item: InferenceInputs) -> dict[str, Any]:
        if item.google_drive_url:
            local_path = download_from_gdrive(item.google_drive_url)
            return self.transcribe(local_path)

        if item.local_path:
            return self.transcribe(item.local_path)

        return {"error": "Provide 'google_drive_url' or 'local_path'"}