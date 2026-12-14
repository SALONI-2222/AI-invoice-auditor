"""mock-erp: FastAPI service serving vendor, purchase order and SKU lookups from the erp schema.

Container port 8000 (published on host port 8001). It is the ONLY route to ERP
data: the agent calls it over HTTP at http://mock-erp:8000.

    GET /health               200 when the erp schema is readable, 503 otherwise
    GET /po/{po_number}       PO header and line items
    GET /vendor/{vendor_id}   vendor master record
    GET /sku/{sku_code}       SKU master record (category, uom, gst_rate)
    GET /po                   list of purchase orders (handy for demos)
404 means "not found"; the agent treats 5xx / no answer as "ERP unavailable".
"""
from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app import db, repository
from app.config import get_settings

log = logging.getLogger("mock-erp")


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    logging.basicConfig(stream=sys.stdout, level=settings.log_level.upper(),
                        format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    try:
        db.wait_for_database(settings.startup_dependency_timeout)
        db.open_pool()
    except Exception:
        log.exception("startup failed, exiting")
        sys.exit(1)  # fail clearly; compose shows the reason in `docker compose logs mock-erp`
    log.info("mock-erp ready")
    yield
    db.close_pool()


app = FastAPI(title="mock-erp", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    try:
        db.fetch_one("SELECT 1 AS ok FROM erp.vendors LIMIT 1")
        return JSONResponse({"status": "ok"})
    except Exception as exc:  # noqa: BLE001 - report, never raise
        return JSONResponse({"status": "down", "error": str(exc)[:200]}, status_code=503)


@app.get("/po")
def list_pos() -> list[dict]:
    return repository.list_purchase_orders()


@app.get("/po/{po_number}")
def purchase_order(po_number: str) -> dict:
    po = repository.get_purchase_order(po_number)
    if po is None:
        raise HTTPException(404, f"PO {po_number} not found")
    return po


@app.get("/vendor/{vendor_id}")
def vendor(vendor_id: str) -> dict:
    found = repository.get_vendor(vendor_id)
    if found is None:
        raise HTTPException(404, f"vendor {vendor_id} not found")
    return found


@app.get("/sku/{sku_code}")
def sku(sku_code: str) -> dict:
    found = repository.get_sku(sku_code)
    if found is None:
        raise HTTPException(404, f"SKU {sku_code} not found")
    return found
