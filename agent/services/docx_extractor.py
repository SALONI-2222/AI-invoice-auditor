"""DOCX extraction. Paragraphs and tables are read in document order; table rows
become 'cell | cell | cell' lines so line items stay on one line."""
from __future__ import annotations

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


def _table_lines(table: Table) -> list[str]:
    lines = []
    for row in table.rows:
        cells, previous = [], None
        for cell in row.cells:
            text = cell.text.strip()
            if cell._tc is previous:  # merged cells repeat; skip the duplicates
                continue
            previous = cell._tc
            cells.append(text)
        if any(cells):
            lines.append(" | ".join(cells))
    return lines


def extract_docx(path: str) -> tuple[str, str]:
    document = Document(path)
    lines: list[str] = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            if block.text.strip():
                lines.append(block.text.strip())
        elif isinstance(block, Table):
            lines.extend(_table_lines(block))
    # page headers often hold the vendor name and address
    header_lines: list[str] = []
    for section in document.sections:
        for paragraph in section.header.paragraphs:
            text = paragraph.text.strip()
            if text and text not in header_lines:
                header_lines.append(text)
    return "\n".join(header_lines + lines).strip(), "docx"
