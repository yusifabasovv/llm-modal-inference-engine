# LLM Modal Inference Engine

A modular framework for deploying ML models on [Modal](https://modal.com) with a unified CLI interface.

## Project Structure

```
├── .env                     # Endpoint URLs (gitignored)
├── .env.example             # Template
└── src/inference/
    ├── cli/
    │   ├── config.py        # Loads endpoints from .env
    │   └── main.py          # CLI commands
    ├── client/
    │   ├── base.py          # Base HTTP client
    │   ├── whisper.py       # Whisper client + SRT
    │   └── dinov2.py        # DINOv2 client
    ├── core/
    │   ├── schemas.py       # Pydantic models
    │   └── utils.py         # Utilities
    └── services/
        ├── whisper/
        │   └── service.py   # Self-contained Modal app
        └── dinov2/
            └── service.py
```

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- [Modal](https://modal.com) account

### Installation

```bash
git clone <repo-url>
cd llm-modal-inference-engine

uv sync

uv run modal token new

cp .env.example .env
```

## CLI Usage

```bash
uv run inference list

uv run inference deploy whisper
uv run inference deploy dinov2

uv run inference serve whisper

uv run inference test whisper --input "https://drive.google.com/file/d/xxx/view"
uv run inference test dinov2 --input "https://example.com/image.jpg"

uv run inference convert --input-dir data/videos --output-dir data/audios --format mp3
```

## Configuration

### Endpoints

Update `.env` after deployment:

```bash
WHISPER_ENDPOINT=https://your-username--whisper-turbo-whisperservice-inference.modal.run
DINOV2_ENDPOINT=https://your-username--dinov2-small-dinov2service-inference.modal.run
```

### Service Configuration

Each service is self-contained in `services/<name>/service.py`:

```python
MODEL = {
    "name": "turbo",
    "device": "cuda",
    "transcribe_params": {...},
}

CONTAINER = {
    "gpu": "A10G",
    "memory": 32768,
    "timeout": 7200,
}
```

## Adding a New Service

1. Create service file:
```bash
mkdir -p src/inference/services/mymodel
touch src/inference/services/mymodel/{__init__,service}.py
```

2. `services/mymodel/service.py`:
```python
import modal
from pydantic import BaseModel

MODEL = {"name": "my-model", "pretrained": "org/model-name"}
CONTAINER = {"gpu": "A10G", "memory": 16384, "timeout": 600}
APP_NAME = MODEL["name"]

class MyInputs(BaseModel):
    data: str

app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "transformers", "fastapi", "pydantic")
)

@app.cls(image=image, **CONTAINER)
class MyModelService:
    @modal.enter()
    def load_model(self):
        ...

    @modal.fastapi_endpoint(method="POST")
    def inference(self, item: MyInputs):
        ...
```

3. Add endpoint to `.env`:
```bash
MYMODEL_ENDPOINT=
```

4. Update `cli/config.py`:
```python
ENDPOINTS = {
    ...
    "mymodel": os.getenv("MYMODEL_ENDPOINT", ""),
}
```

## Video Conversion

Convert videos to audio files using ffmpeg:

```bash
uv run inference convert -i data/videos -o data/audios -f mp3

uv run inference convert --format wav --force
```

Options:
- `--input-dir, -i`: Source directory (default: `data/videos`)
- `--output-dir, -o`: Destination directory (default: `data/audios`)
- `--format, -f`: Output format `mp3` or `wav` (default: `mp3`)
- `--force`: Overwrite existing files

Supported formats: `.mp4`, `.mkv`, `.avi`, `.mov`, `.webm`, `.flv`, `.wmv`

## Output

Outputs saved to `data/out/<model-name>/`:

```
data/out/
├── whisper-turbo/
│   ├── 20231212_143022.json
│   └── 20231212_143022.srt
└── dinov2-small/
    └── 20231212_143055.json
```

## API Reference

### Whisper

```
POST /inference
{"google_drive_url": "https://drive.google.com/..."}
```

### DINOv2

```
POST /inference
{"image_url": "https://..."}
```