from typing import Optional
from pydantic import BaseModel


class InferenceInputs(BaseModel):
    google_drive_url: Optional[str] = None
    local_path: Optional[str] = None


class ImageInferenceInputs(BaseModel):
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


class TranscriptionResult(BaseModel):
    text: str
    segments: list = []
    language: str = ""