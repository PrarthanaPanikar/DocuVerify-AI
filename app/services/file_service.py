"""Temporary file storage and guaranteed cleanup service."""

from contextlib import contextmanager
import logging
from pathlib import Path
import time
from typing import Iterator
import uuid


logger = logging.getLogger(__name__)


@contextmanager
def temporary_upload_file(upload_dir: Path, extension: str, content: bytes) -> Iterator[Path]:
    """Write uploaded bytes to a UUID-named temporary file and delete it on exit."""
    tmp_dir = upload_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = tmp_dir / f"{uuid.uuid4().hex}{extension}"
    try:
        temp_path.write_bytes(content)
        yield temp_path
    finally:
        for attempt in range(3):
            try:
                if temp_path.exists():
                    temp_path.unlink()
                break
            except PermissionError:
                if attempt < 2:
                    time.sleep(0.05)
                else:
                    logger.warning("Failed to remove temporary upload file %s due to file lock.", temp_path.name)
            except OSError as exc:
                logger.warning("Failed to remove temporary upload file %s: %s", temp_path.name, exc)
                break
