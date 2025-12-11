import logging
import re
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

GDRIVE_FILE_PATTERN = re.compile(r'/file/d/([a-zA-Z0-9_-]+)')
GDRIVE_ID_PATTERN = re.compile(r'[?&]id=([a-zA-Z0-9_-]+)')
FILE_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')


def extract_gdrive_file_id(url: str) -> str:
    if not url:
        raise ValueError("URL cannot be empty")

    match = GDRIVE_FILE_PATTERN.search(url)
    if match:
        return match.group(1)

    match = GDRIVE_ID_PATTERN.search(url)
    if match:
        return match.group(1)

    if FILE_ID_PATTERN.match(url):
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
        raise RuntimeError(f"Failed to download file from Google Drive: {url}")

    logger.info(f"Downloaded to: {downloaded_path}")
    return downloaded_path