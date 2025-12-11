import os
from dotenv import load_dotenv

load_dotenv()

SERVICES = {
    "whisper": {
        "model_name": "turbo",
    },
    "dinov2": {
        "model_name": "dinov2-small",
    },
}

ENDPOINTS = {
    "whisper": os.getenv("WHISPER_ENDPOINT", ""),
    "dinov2": os.getenv("DINOV2_ENDPOINT", ""),
}