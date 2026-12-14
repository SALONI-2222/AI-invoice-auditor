"""A stand-in for the mock-erp service, used only for testing the agent.

Serves the same three endpoints as mock-erp, from the same JSON files the team
uses (vendors.json, sku_master.json, PO Records.json).

By default it reads tests/erp_data/ (copied from the team's screenshots; vendor
names and PO descriptions were cut off there, so they were completed by hand).
Point it at your real data instead with:
    ERP_DATA_DIR=/path/to/ERP_mockdata

Run standalone (from the agent/ folder):
    uvicorn tests.fake_erp:app --port 8001
    curl http://localhost:8001/po/PO-1001

PO shape: {po_number, vendor_id, currency, line_items:[...]} ("PO header and
line items"). Set FAKE_ERP_PO_SHAPE=rows to return the raw list of PO rows
instead; the agent's erp_client accepts both.
"""
import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

DATA_DIR = Path(os.environ.get("ERP_DATA_DIR", Path(__file__).resolve().parent / "erp_data"))


def _load(*names: str) -> list[dict]:
    for name in names:
        path = DATA_DIR / name
        if path.is_file():
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, list) else data.get("records", [])
    raise FileNotFoundError(f"none of {names} found in {DATA_DIR}")


VENDORS = {v["vendor_id"]: v for v in _load("vendors.json")}
SKUS = {s["item_code"]: s for s in _load("sku_master.json")}
PO_ROWS = _load("PO Records.json", "po_records.json", "PO_Records.json")

app = FastAPI(title="fake mock-erp")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/po/{po_number}")
def po(po_number: str):
    rows = [r for r in PO_ROWS if r["po_number"] == po_number]
    if not rows:
        raise HTTPException(404, "PO not found")
    if os.environ.get("FAKE_ERP_PO_SHAPE") == "rows":
        return rows
    return {
        "po_number": po_number,
        "vendor_id": rows[0]["vendor_id"],
        "currency": rows[0]["currency"],
        "line_items": [{k: r[k] for k in ("item_code", "description", "qty", "unit_price", "currency")} for r in rows],
    }


@app.get("/vendor/{vendor_id}")
def vendor(vendor_id: str):
    if vendor_id not in VENDORS:
        raise HTTPException(404, "vendor not found")
    return VENDORS[vendor_id]


@app.get("/sku/{sku_code}")
def sku(sku_code: str):
    if sku_code not in SKUS:
        raise HTTPException(404, "SKU not found")
    return SKUS[sku_code]
