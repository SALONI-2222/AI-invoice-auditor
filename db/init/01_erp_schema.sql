-- =============================================================================
-- ERP schema + data, loaded straight from the ERP_mockdata JSON files.
--
-- Runs once, automatically, when the postgres container starts with an EMPTY
-- data volume (files in /docker-entrypoint-initdb.d run in name order).
-- compose.yaml mounts ./data/ERP_mockdata at /erp_data inside the container:
--     vendors.json       -> erp.vendors
--     sku_master.json    -> erp.sku_master
--     PO Records.json    -> erp.purchase_orders (one row per PO) + erp.po_line_items (one row per line)
--
-- Changed the JSON files? Reload with:  docker compose down -v && docker compose up -d
-- (down -v deletes the database volume, so this script runs again on the next start).
--
-- Accepted JSON shapes: a list of records  [ {...}, {...} ]
--                       or an object holding one list  {"records": [ {...} ]}
-- PO records may be flat (one per PO line) or nested (one per PO with "line_items": [...]).
-- Safe to run again on a loaded database (existing rows are kept):
--   docker compose exec -T postgres sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' < db/init/01_erp_schema.sql
-- Numbers may be JSON numbers or strings ("12.50", "1,200", "18%").
-- mock-erp only READS this schema; nothing else touches it.
-- =============================================================================

-- Folder with the JSON files, as seen by the database server. Inside Docker it is /erp_data.
-- For a local Postgres:  psql -v erp_dir=/path/to/ERP_mockdata -f db/init/01_erp_schema.sql
\if :{?erp_dir}
\else
  \set erp_dir /erp_data
\endif
SELECT set_config('erp.data_dir', :'erp_dir', false);

CREATE SCHEMA IF NOT EXISTS erp;

CREATE TABLE IF NOT EXISTS erp.vendors (
    vendor_id    VARCHAR(32)  PRIMARY KEY,
    vendor_name  VARCHAR(255) NOT NULL,
    country      VARCHAR(64),
    currency     CHAR(3)      NOT NULL
);

CREATE TABLE IF NOT EXISTS erp.sku_master (
    item_code  VARCHAR(64) PRIMARY KEY,
    category   VARCHAR(64),
    uom        VARCHAR(32),
    gst_rate   NUMERIC(5,2) NOT NULL DEFAULT 0      -- percent, e.g. 10.00
);

CREATE TABLE IF NOT EXISTS erp.purchase_orders (
    po_number   VARCHAR(64) PRIMARY KEY,
    vendor_id   VARCHAR(32) NOT NULL REFERENCES erp.vendors(vendor_id),
    currency    CHAR(3)     NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS erp.po_line_items (
    id           BIGSERIAL PRIMARY KEY,
    po_number    VARCHAR(64)   NOT NULL REFERENCES erp.purchase_orders(po_number),
    line_number  INTEGER       NOT NULL,
    item_code    VARCHAR(64)   NOT NULL REFERENCES erp.sku_master(item_code),
    description  TEXT,
    qty          NUMERIC(12,3) NOT NULL,
    unit_price   NUMERIC(14,4) NOT NULL,
    currency     CHAR(3)       NOT NULL,
    UNIQUE (po_number, line_number)
);
CREATE INDEX IF NOT EXISTS ix_po_lines_po ON erp.po_line_items (po_number);

-- -----------------------------------------------------------------------------
-- Helpers for this load only (pg_temp: they disappear when the script ends)
-- -----------------------------------------------------------------------------

-- Read the first of the given file names that exists in the data folder and return its records in file order.
CREATE FUNCTION pg_temp.erp_records(VARIADIC names text[])
RETURNS TABLE (ord bigint, rec jsonb) LANGUAGE plpgsql AS $$
DECLARE
    dir  text := rtrim(current_setting('erp.data_dir'), '/');
    path text;
    doc  jsonb;
    arr  jsonb;
BEGIN
    FOREACH path IN ARRAY names LOOP
        path := dir || '/' || path;
        EXIT WHEN (pg_stat_file(path, true)).size IS NOT NULL;   -- NULL when the file does not exist
        path := NULL;
    END LOOP;
    IF path IS NULL THEN
        RAISE EXCEPTION 'ERP data file not found: none of % in %', names, dir
            USING HINT = 'Copy vendors.json, sku_master.json and "PO Records.json" into data/ERP_mockdata, '
                         'then run: docker compose down -v && docker compose up -d';
    END IF;

    BEGIN
        doc := ltrim(pg_read_file(path), chr(65279))::jsonb;   -- chr(65279): byte-order mark some editors add
    EXCEPTION WHEN invalid_text_representation THEN
        RAISE EXCEPTION 'ERP data file % is not valid JSON: %', path, SQLERRM;
    END;

    IF jsonb_typeof(doc) = 'array' THEN
        arr := doc;
    ELSE   -- {"records": [...]} / {"vendors": [...]}: use the first list inside the object
        SELECT e.value INTO arr FROM jsonb_each(doc) AS e WHERE jsonb_typeof(e.value) = 'array' LIMIT 1;
    END IF;
    IF arr IS NULL OR jsonb_array_length(arr) = 0 THEN
        RAISE EXCEPTION 'ERP data file % contains no records', path;
    END IF;

    RAISE NOTICE 'ERP: reading % records from %', jsonb_array_length(arr), path;
    RETURN QUERY SELECT t.ord, t.rec FROM jsonb_array_elements(arr) WITH ORDINALITY AS t(rec, ord);
END $$;

-- Text from the first key that has a value, trimmed (so "vendor_id" or "VendorID" style variants both work).
CREATE FUNCTION pg_temp.txt(r jsonb, VARIADIC keys text[]) RETURNS text LANGUAGE sql IMMUTABLE AS $$
    SELECT NULLIF(btrim(r ->> k), '') FROM unnest(keys) AS k WHERE NULLIF(btrim(r ->> k), '') IS NOT NULL LIMIT 1
$$;

-- Number from a JSON number or a string such as "1,200.50", "18%" or "USD 12".
CREATE FUNCTION pg_temp.num(r jsonb, VARIADIC keys text[]) RETURNS numeric LANGUAGE sql IMMUTABLE AS $$
    SELECT NULLIF(regexp_replace(pg_temp.txt(r, VARIADIC keys), '[^0-9.\-]', '', 'g'), '')::numeric
$$;

-- -----------------------------------------------------------------------------
-- Load
-- -----------------------------------------------------------------------------
INSERT INTO erp.vendors (vendor_id, vendor_name, country, currency)
SELECT upper(pg_temp.txt(rec, 'vendor_id', 'VendorID', 'vendorId', 'id')),
       pg_temp.txt(rec, 'vendor_name', 'VendorName', 'vendorName', 'name'),
       pg_temp.txt(rec, 'country', 'Country'),
       upper(pg_temp.txt(rec, 'currency', 'Currency'))
FROM pg_temp.erp_records('vendors.json', 'Vendors.json', 'vendor_master.json')
ORDER BY ord
ON CONFLICT (vendor_id) DO NOTHING;

INSERT INTO erp.sku_master (item_code, category, uom, gst_rate)
SELECT upper(pg_temp.txt(rec, 'item_code', 'sku', 'sku_code', 'ItemCode', 'itemCode')),
       pg_temp.txt(rec, 'category', 'Category'),
       pg_temp.txt(rec, 'uom', 'UOM', 'unit'),
       COALESCE(pg_temp.num(rec, 'gst_rate', 'gst', 'GST', 'tax_rate', 'gst_rate_percent'), 0)
FROM pg_temp.erp_records('sku_master.json', 'SKU_master.json', 'skus.json')
ORDER BY ord
ON CONFLICT (item_code) DO NOTHING;

-- "PO Records.json" comes in two shapes, both accepted:
--   flat:   one record per PO LINE, the header fields repeat on every line
--           {"po_number": "PO-1001", "vendor_id": "VEND-001", "item_code": "SKU-001", "qty": 50, ...}
--   nested: one record per PO with its lines inside
--           {"po_number": "PO-1001", "vendor_id": "VEND-001", "line_items": [{"item_code": "SKU-001", ...}]}
-- A nested record is expanded into flat rows (header fields + each line; a field on the line wins).
CREATE TEMP TABLE po_src AS   -- dropped automatically when this script's session ends
SELECT r.ord * 10000 + COALESCE(l.idx, 0) AS ord,
       (r.rec - 'line_items' - 'lines' - 'items' - 'LineItems') || COALESCE(l.line, '{}'::jsonb) AS rec
FROM pg_temp.erp_records('PO Records.json', 'po_records.json', 'PO_Records.json', 'purchase_orders.json') AS r
LEFT JOIN LATERAL jsonb_array_elements(
          COALESCE(r.rec -> 'line_items', r.rec -> 'lines', r.rec -> 'items', r.rec -> 'LineItems')
     ) WITH ORDINALITY AS l(line, idx) ON true;

CREATE TEMP TABLE po_rows AS
SELECT ord,
       upper(pg_temp.txt(rec, 'po_number', 'PO Number', 'po', 'PONumber', 'poNumber')) AS po_number,
       upper(pg_temp.txt(rec, 'vendor_id', 'VendorID', 'vendorId'))                  AS vendor_id,
       upper(pg_temp.txt(rec, 'item_code', 'sku', 'sku_code', 'ItemCode', 'itemCode')) AS item_code,
       pg_temp.txt(rec, 'description', 'item_description', 'Description')            AS description,
       pg_temp.num(rec, 'qty', 'quantity', 'Qty', 'Quantity')                        AS qty,
       pg_temp.num(rec, 'unit_price', 'price', 'UnitPrice', 'unitPrice')             AS unit_price,
       upper(pg_temp.txt(rec, 'currency', 'Currency'))                               AS currency,
       (pg_temp.num(rec, 'line_number', 'line', 'line_no'))::int                    AS line_number
FROM po_src;

-- A PO without its own currency uses its vendor's currency (vendors.json).
UPDATE po_rows SET currency = v.currency
FROM erp.vendors v
WHERE po_rows.currency IS NULL AND v.vendor_id = po_rows.vendor_id;

INSERT INTO erp.purchase_orders (po_number, vendor_id, currency)
SELECT DISTINCT ON (po_number) po_number, vendor_id, currency
FROM po_rows
ORDER BY po_number, ord
ON CONFLICT (po_number) DO NOTHING;

INSERT INTO erp.po_line_items (po_number, line_number, item_code, description, qty, unit_price, currency)
SELECT po_number,
       COALESCE(line_number, row_number() OVER (PARTITION BY po_number ORDER BY ord)),
       item_code, description, qty, unit_price, currency
FROM po_rows
ORDER BY po_number, ord
ON CONFLICT (po_number, line_number) DO NOTHING;   -- safe to run again on a loaded database

-- Fail the first start loudly (instead of an empty ERP) if something did not load, and log what did.
DO $$
DECLARE v int; s int; p int; l int;
BEGIN
    SELECT count(*) INTO v FROM erp.vendors;
    SELECT count(*) INTO s FROM erp.sku_master;
    SELECT count(*) INTO p FROM erp.purchase_orders;
    SELECT count(*) INTO l FROM erp.po_line_items;
    IF v = 0 OR s = 0 OR p = 0 OR l = 0 THEN
        RAISE EXCEPTION 'ERP load incomplete: % vendors, % SKUs, % POs, % PO lines', v, s, p, l;
    END IF;
    RAISE NOTICE 'ERP data loaded from %: % vendors, % SKUs, % purchase orders, % PO lines',
                 current_setting('erp.data_dir'), v, s, p, l;
END $$;
