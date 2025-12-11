import base64
import logging
from io import BytesIO
from typing import Any, Optional

import modal
import requests
import torch
from PIL import Image
from pydantic import BaseModel
from transformers import AutoImageProcessor, AutoModel

logger = logging.getLogger(__name__)

MODEL = {
    "name": "dinov2-small",
    "pretrained": "facebook/dinov2-small",
    "device": "cpu",
}

CONTAINER = {
    "cpu": 2.0,
    "memory": 4096,
    "timeout": 300,
    "scaledown_window": 120,
    "min_containers": 0,
    "max_containers": 5,
}

APP_NAME = MODEL["name"]


class ImageInferenceInputs(BaseModel):
    image_url: Optional[str] = None
    image_base64: Optional[str] = None


def download_models():
    AutoImageProcessor.from_pretrained(MODEL["pretrained"])
    AutoModel.from_pretrained(MODEL["pretrained"])


app = modal.App(APP_NAME)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0",
        "transformers==4.36.0",
        "pillow==10.1.0",
        "numpy==1.24.3",
        "requests",
        "fastapi",
        "uvicorn",
        "pydantic",
    )
    .run_function(download_models)
)


@app.cls(image=image, **CONTAINER)
class DINOv2Service:
    processor: Any = None
    model: Any = None

    @modal.enter()
    def load_model(self) -> None:
        logger.info(f"Loading {MODEL['name']} model...")
        self.processor = AutoImageProcessor.from_pretrained(MODEL["pretrained"])
        self.model = AutoModel.from_pretrained(MODEL["pretrained"])
        self.model.eval()
        logger.info("Model loaded")

    def _load_image(self, item: ImageInferenceInputs) -> Image.Image:
        if item.image_url:
            response = requests.get(item.image_url)
            return Image.open(BytesIO(response.content))

        if item.image_base64:
            img_bytes = base64.b64decode(item.image_base64)
            return Image.open(BytesIO(img_bytes))

        raise ValueError("Provide 'image_url' or 'image_base64'")

    def generate_embedding(self, item: ImageInferenceInputs) -> dict[str, Any]:
        img = self._load_image(item)
        inputs = self.processor(images=img, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model(**inputs)

        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().tolist()

        return {
            "embeddings": embeddings,
            "embedding_dim": len(embeddings),
            "shape": list(outputs.last_hidden_state.shape),
        }

    @modal.method()
    def generate_embedding_remote(self, item: dict) -> dict[str, Any]:
        return self.generate_embedding(ImageInferenceInputs(**item))

    @modal.fastapi_endpoint(method="POST")
    def inference(self, item: ImageInferenceInputs) -> dict[str, Any]:
        return self.generate_embedding(item)