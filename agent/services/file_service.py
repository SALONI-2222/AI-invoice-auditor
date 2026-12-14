"""Content checksum. Vendors rename files freely, so identity is the content, not the name."""
import hashlib
from pathlib import Path

_CHUNK = 1024 * 1024


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


# extension -> extraction route
FILE_TYPES = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".tif": "image",
    ".tiff": "image",
}


def detect_file_type(path: str | Path) -> str:
    return FILE_TYPES.get(Path(path).suffix.lower(), "unsupported")
