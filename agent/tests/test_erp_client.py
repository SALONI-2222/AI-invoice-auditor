"""The ERP client must cope with however mock-erp shapes its JSON."""
from services.erp_client import id_candidates, normalize_po, normalize_sku, normalize_vendor

ROWS = [
    {"po_number": "PO-1003", "vendor_id": "VEND-003", "item_code": "SKU-201", "description": "Cajas de cartón",
     "qty": 100, "unit_price": 2.5, "currency": "EUR"},
    {"po_number": "PO-1003", "vendor_id": "VEND-003", "item_code": "SKU-202", "description": "Etiquetas",
     "qty": 300, "unit_price": 0.3, "currency": "EUR"},
]


def test_po_as_flat_rows():
    po = normalize_po(ROWS)
    assert (po["po_number"], po["vendor_id"], po["currency"]) == ("PO-1003", "VEND-003", "EUR")
    assert [(l["line_number"], l["item_code"], l["qty"], l["unit_price"]) for l in po["lines"]] == \
        [(1, "SKU-201", 100, 2.5), (2, "SKU-202", 300, 0.3)]


def test_po_as_header_and_line_items():
    po = normalize_po({"po_number": "PO-1003", "vendor_id": "VEND-003", "line_items": ROWS})
    assert po["currency"] == "EUR" and len(po["lines"]) == 2


def test_po_with_nested_header():
    po = normalize_po({"header": {"po_number": "PO-1003", "vendor_id": "VEND-003", "currency": "EUR"},
                       "lines": [{"sku_code": "SKU-201", "quantity": "100", "price": "2.50"}]})
    assert po["lines"][0]["item_code"] == "SKU-201" and po["lines"][0]["qty"] == "100"


def test_vendor_and_sku_records():
    v = normalize_vendor({"vendor_id": "VEND-006", "vendor_name": "OceanFreight", "country": "India",
                          "currency": "inr"})
    assert v["currency"] == "INR" and v["country"] == "India"
    s = normalize_sku([{"item_code": "SKU-501", "category": "Transport", "uom": "service", "gst_rate": 10}])
    assert s["gst_rate"] == 10 and s["uom"] == "service"


def test_id_candidates():
    assert id_candidates("po 1001", 4)[-1] == "PO-1001"
    assert id_candidates("SKU001")[-1] == "SKU-001"
    assert id_candidates("vend_1")[-1] == "VEND-001"
    assert id_candidates("VEND-001") == ["VEND-001"]
