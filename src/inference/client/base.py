import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)


class BaseClient(ABC):
    def __init__(self, endpoint_url: str, output_dir: str = "data/out"):
        self.endpoint_url = endpoint_url
        self._base_output_dir = Path(output_dir)

    @property
    @abstractmethod
    def service_name(self) -> str:
        pass

    @property
    def output_dir(self) -> Path:
        path = self._base_output_dir / self.service_name
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _generate_filename(self, suffix: str = "") -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{timestamp}{suffix}"

    def _save_json(self, data: dict, filename: str | None = None) -> Path:
        if filename is None:
            filename = self._generate_filename(".json")

        filepath = self.output_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved: {filepath}")
        return filepath

    def call(self, payload: dict, timeout: int = 600) -> dict[str, Any]:
        logger.info(f"Calling {self.service_name}...")

        response = requests.post(
            self.endpoint_url,
            json=payload,
            timeout=timeout,
        )
        response.raise_for_status()

        return response.json()

    @abstractmethod
    def run(self, **kwargs) -> dict[str, Any]:
        pass

    @abstractmethod
    def save_outputs(self, result: dict, **kwargs) -> dict[str, Path]:
        pass
