import logging
from pathlib import Path
from typing import Any

from .base import BaseClient

logger = logging.getLogger(__name__)


class WhisperClient(BaseClient):
    def __init__(
        self,
        endpoint_url: str,
        output_dir: str = "data/out",
        model_name: str = "turbo",
    ):
        super().__init__(endpoint_url, output_dir)
        self.model_name = model_name

    @property
    def service_name(self) -> str:
        return f"whisper-{self.model_name}"

    def run(
        self,
        google_drive_url: str | None = None,
        local_path: str | None = None,
        save: bool = True,
    ) -> dict[str, Any]:
        payload = {}
        if google_drive_url:
            payload["google_drive_url"] = google_drive_url
        if local_path:
            payload["local_path"] = local_path

        result = self.call(payload)

        if save and "error" not in result:
            self.save_outputs(result)

        return result

    def save_outputs(self, result: dict, **kwargs) -> dict[str, Path]:
        base_filename = self._generate_filename()
        outputs = {}

        outputs["json"] = self._save_json(result, f"{base_filename}.json")
        outputs["srt"] = self._save_srt(result, f"{base_filename}.srt")

        return outputs

    def _save_srt(self, result: dict, filename: str) -> Path:
        filepath = self.output_dir / filename

        segments = result.get("segments", [])
        srt_content = self._generate_srt(segments)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(srt_content)

        logger.info(f"Saved: {filepath}")
        return filepath

    def _generate_srt(self, segments: list[dict]) -> str:
        lines = []
        for i, segment in enumerate(segments, start=1):
            start = self._format_timestamp(segment.get("start", 0))
            end = self._format_timestamp(segment.get("end", 0))
            text = segment.get("text", "").strip()

            lines.append(str(i))
            lines.append(f"{start} --> {end}")
            lines.append(text)
            lines.append("")

        return "\n".join(lines)

    def _format_timestamp(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millis = int((seconds % 1) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"