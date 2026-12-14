"""Manual check: run ONLY the extract_image node on one image.

No PostgreSQL, Redis, Qdrant, mock-erp or AWS needed. The database write is
replaced by a print, so you just see what OCR read from the image.

Usage (from the agent/ folder, inside your venv):
    python tests/check_extract_image.py path/to/invoice.png
    python tests/check_extract_image.py            # no path: makes and reads a sample invoice image

Needs: pip install -r requirements.txt   and the Tesseract program
       (Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-spa tesseract-ocr-deu)
"""
import os
import sys
import tempfile
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

# Settings require these; dummy values are fine because nothing connects to a database here.
os.environ.setdefault("POSTGRES_USER", "check")
os.environ.setdefault("POSTGRES_PASSWORD", "check")


def make_sample_image() -> str:
    from PIL import Image, ImageDraw, ImageFont

    lines = ["ACME LOGISTICS LTD - INVOICE", "Invoice Number: INV-9001", "Invoice Date: 2026-10-01",
             "Vendor ID: VEND-001", "PO Number: PO-1001", "Currency: USD",
             "SKU-001 Pallet Wrap Roll 50 12.00 600.00", "Total Amount: 600.00"]
    img = Image.new("RGB", (1400, 80 + 60 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=32)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    for i, line in enumerate(lines):
        draw.text((40, 40 + 60 * i), line, fill="black", font=font)
    path = os.path.join(tempfile.gettempdir(), "sample_invoice_check.png")
    img.save(path)
    return path


def main() -> int:
    import pytesseract

    try:
        installed = set(pytesseract.get_languages(config=""))
        print(f"Tesseract {pytesseract.get_tesseract_version()} found, language packs: {sorted(installed)}")
    except pytesseract.TesseractNotFoundError:
        print("FAIL: the Tesseract program is not installed.\n"
              "      Ubuntu: sudo apt install tesseract-ocr tesseract-ocr-spa tesseract-ocr-deu")
        return 1

    # Use only the configured languages that are actually installed, so a missing pack doesn't crash the check.
    wanted = os.environ.get("OCR_LANGUAGES", "eng+spa+deu").split("+")
    usable = [lang for lang in wanted if lang in installed]
    missing = [lang for lang in wanted if lang not in installed]
    if not usable:
        print(f"FAIL: none of the OCR languages {wanted} are installed")
        return 1
    if missing:
        print(f"Note: language packs {missing} are missing; checking with {usable} only "
              f"(install tesseract-ocr-<lang> for the real stack)")
    os.environ["OCR_LANGUAGES"] = "+".join(usable)

    image_path = sys.argv[1] if len(sys.argv) > 1 else make_sample_image()
    if not os.path.isfile(image_path):
        print(f"FAIL: file not found: {image_path}")
        return 1
    print(f"Reading: {image_path}\n")
    # The Data Harvester Tool only reads files inside the incoming folder: treat the image's folder as it.
    os.environ["INCOMING_DIR"] = str(Path(image_path).resolve().parent)
    os.environ.setdefault("VISION_FALLBACK_ENABLED", "false")  # OCR only: no model call in this check

    # Switch off the database write: print instead of saving to PostgreSQL.
    from database import audit_repo

    def fake_save_extraction(invoice_id, method, raw_text):
        print(f"[would save to audit.invoice_audit] method={method}, {len(raw_text)} characters")

    audit_repo.save_extraction = fake_save_extraction

    from nodes.extract_image import extract_image_node

    result = extract_image_node({"file_path": image_path, "file_name": Path(image_path).name,
                                 "invoice_id": "manual-check"})
    if result.get("error"):
        print(f"\nFAIL at {result.get('failed_step')}: {result['error']}")
        return 1

    print(f"\nPASS: extraction_method = {result['extraction_method']}")
    print("-" * 60)
    print(result["raw_text"])
    print("-" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
