import base64
import logging
from pathlib import Path
from typing import Any

from .base import BaseClient

logger = logging.getLogger(__name__)


class DINOv2Client(BaseClient):
    def __init__(
        self,
        endpoint_url: str,
        output_dir: str = "data/out",
        model_name: str = "dinov2-small",
    ):
        super().__init__(endpoint_url, output_dir)
        self.model_name = model_name

    @property
    def service_name(self) -> str:
        return self.model_name

    def run(
        self,
        image_url: str | None = None,
        image_path: str | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        payload = {}

        if image_url:
            payload["image_url"] = image_url
        elif image_path:
            with open(image_path, "rb") as f:
                payload["image_base64"] = base64.b64encode(f.read()).decode()

        result = self.call(payload)

        if save and "error" not in result:
            self.save_outputs(result)

        return result

    def save_outputs(self, result: dict, **kwargs) -> dict[str, Path]:
        base_filename = self._generate_filename()
        return {"json": self._save_json(result, f"{base_filename}.json")}