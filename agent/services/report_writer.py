"""Writes the report files: JSON (machines), HTML (humans) and CSV (the discrepancies, for a spreadsheet).

Files are a convenience copy on the reports volume; PostgreSQL is the system of
record (validation_runs.report_json holds the same JSON).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from config.settings import get_settings

_env = Environment(
    loader=FileSystemLoader(Path(__file__).resolve().parent.parent / "templates"),
    autoescape=select_autoescape(["html", "j2"]),
)


CSV_COLUMNS = ["invoice_no", "run_id", "recommendation", "category", "code", "field_name", "line_number",
               "invoice_value", "erp_value", "deviation_pct", "severity", "message"]


def write_csv(report: dict[str, Any], path: Path) -> None:
    """One row per discrepancy; an invoice without discrepancies gets one row saying so."""
    invoice_no = (report.get("invoice") or {}).get("invoice_no")
    base = {"invoice_no": invoice_no, "run_id": report["run_id"], "recommendation": report.get("recommendation")}
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for issue in report.get("discrepancies") or []:
            writer.writerow({**base, **issue})
        if not report.get("discrepancies"):
            writer.writerow({**base, "message": "No discrepancies were found."})


def write_reports(report: dict[str, Any]) -> dict[str, str]:
    folder = Path(get_settings().reports_dir) / report["invoice_id"]
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"run-{report['run_id']}"
    json_path = folder / f"{stem}.json"
    html_path = folder / f"{stem}.html"
    csv_path = folder / f"{stem}.csv"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    html_path.write_text(_env.get_template("report.html.j2").render(r=report), encoding="utf-8")
    write_csv(report, csv_path)
    return {"json": str(json_path), "html": str(html_path), "csv": str(csv_path)}
