import argparse
import logging
import subprocess
import sys
from pathlib import Path

from .config import SERVICES, ENDPOINTS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv"}


def get_service_path(service_name: str) -> Path:
    base_path = Path(__file__).parent.parent / "services"
    service_path = base_path / service_name / "service.py"

    if not service_path.exists():
        available = [s.name for s in base_path.iterdir() if s.is_dir() and not s.name.startswith("_")]
        logger.error(f"Service '{service_name}' not found. Available: {available}")
        sys.exit(1)

    return service_path


def cmd_deploy(args: argparse.Namespace) -> None:
    service_path = get_service_path(args.service)
    logger.info(f"Deploying {args.service}...")

    cmd = ["modal", "deploy", str(service_path)]
    subprocess.run(cmd, check=True)


def cmd_serve(args: argparse.Namespace) -> None:
    service_path = get_service_path(args.service)
    logger.info(f"Serving {args.service} locally...")

    cmd = ["modal", "serve", str(service_path)]
    subprocess.run(cmd, check=True)


def cmd_test(args: argparse.Namespace) -> None:
    service = args.service

    if service not in ENDPOINTS or not ENDPOINTS[service]:
        logger.error(f"No endpoint configured for '{service}'. Update .env")
        sys.exit(1)

    if service == "whisper":
        _test_whisper(args)
    elif service == "dinov2":
        _test_dinov2(args)
    else:
        logger.error(f"No test handler for '{service}'")
        sys.exit(1)


def _test_whisper(args: argparse.Namespace) -> None:
    from inference.client import WhisperClient

    client = WhisperClient(
        endpoint_url=ENDPOINTS["whisper"],
        output_dir=args.output_dir,
        model_name=SERVICES["whisper"].get("model_name", "turbo"),
    )

    if not args.input:
        logger.error("Provide --input with Google Drive URL")
        sys.exit(1)

    logger.info(f"Testing whisper with: {args.input}")
    result = client.run(google_drive_url=args.input)

    if "error" in result:
        logger.error(f"Error: {result['error']}")
        sys.exit(1)

    logger.info(f"Transcription: {result.get('text', '')[:200]}...")
    logger.info(f"Segments: {len(result.get('segments', []))}")


def _test_dinov2(args: argparse.Namespace) -> None:
    from inference.client import DINOv2Client

    client = DINOv2Client(
        endpoint_url=ENDPOINTS["dinov2"],
        output_dir=args.output_dir,
    )

    if not args.input:
        logger.error("Provide --input with image URL or path")
        sys.exit(1)

    logger.info(f"Testing dinov2 with: {args.input}")

    if args.input.startswith("http"):
        result = client.run(image_url=args.input)
    else:
        result = client.run(image_path=args.input)

    if "error" in result:
        logger.error(f"Error: {result['error']}")
        sys.exit(1)

    logger.info(f"Embedding dim: {result.get('embedding_dim')}")


def cmd_list(args: argparse.Namespace) -> None:
    subprocess.run(["modal", "app", "list"], check=True)


def cmd_convert(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    videos = [f for f in input_dir.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS]

    if not videos:
        logger.info(f"No video files found in {input_dir}")
        return

    logger.info(f"Found {len(videos)} video(s)")

    for video in videos:
        output_file = output_dir / f"{video.stem}.{args.format}"

        if output_file.exists() and not args.force:
            logger.info(f"Skipping {video.name} (already exists)")
            continue

        logger.info(f"Converting {video.name}...")

        cmd = [
            "ffmpeg",
            "-i", str(video),
            "-vn",
            "-acodec", "libmp3lame" if args.format == "mp3" else "pcm_s16le",
            "-y" if args.force else "-n",
            str(output_file),
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)
            logger.info(f"Saved: {output_file}")
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to convert {video.name}: {e.stderr.decode()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="inference",
        description="CLI for Modal inference services",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    deploy_parser = subparsers.add_parser("deploy", help="Deploy a service to Modal")
    deploy_parser.add_argument("service", help="Service name (whisper, dinov2, etc.)")
    deploy_parser.set_defaults(func=cmd_deploy)

    serve_parser = subparsers.add_parser("serve", help="Run service locally with hot reload")
    serve_parser.add_argument("service", help="Service name")
    serve_parser.set_defaults(func=cmd_serve)

    test_parser = subparsers.add_parser("test", help="Test a deployed service")
    test_parser.add_argument("service", help="Service name")
    test_parser.add_argument("--input", "-i", help="Input (URL or file path)")
    test_parser.add_argument("--output-dir", "-o", default="data/out", help="Output directory")
    test_parser.set_defaults(func=cmd_test)

    list_parser = subparsers.add_parser("list", help="List deployed Modal apps")
    list_parser.set_defaults(func=cmd_list)

    convert_parser = subparsers.add_parser("convert", help="Convert videos to audio")
    convert_parser.add_argument("--input-dir", "-i", default="data/videos", help="Input video directory")
    convert_parser.add_argument("--output-dir", "-o", default="data/audios", help="Output audio directory")
    convert_parser.add_argument("--format", "-f", default="mp3", choices=["mp3", "wav"], help="Output format")
    convert_parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    convert_parser.set_defaults(func=cmd_convert)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()