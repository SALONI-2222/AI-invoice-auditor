"""Tesseract OCR for scanned images and image-only PDFs.

Needs OS packages (installed in the Dockerfile): tesseract-ocr, one
tesseract-ocr-<lang> pack per language in OCR_LANGUAGES, and poppler-utils
(pdf2image uses pdftoppm to render PDF pages).
"""
from __future__ import annotations

import pytesseract
from pdf2image import convert_from_path
from PIL import Image, ImageOps

from config.settings import get_settings


def _prepare(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image)  # phone photos are often rotated
    return ImageOps.grayscale(image)


def ocr_image(path: str) -> str:
    settings = get_settings()
    with Image.open(path) as img:
        return pytesseract.image_to_string(_prepare(img), lang=settings.ocr_languages).strip()


def ocr_pdf(path: str) -> str:
    settings = get_settings()
    pages = convert_from_path(path, dpi=settings.ocr_dpi)
    texts = [pytesseract.image_to_string(_prepare(p), lang=settings.ocr_languages).strip() for p in pages]
    return "\n\n".join(texts).strip()
