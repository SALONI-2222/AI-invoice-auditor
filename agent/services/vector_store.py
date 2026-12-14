"""Qdrant access. Qdrant is a DERIVED index: everything in it can be rebuilt from PostgreSQL.

The collection is named after the embedding model (settings.collection_name, e.g.
invoice_chunks__bge-m3), because vectors from different models cannot be compared.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from config.settings import get_settings

log = logging.getLogger(__name__)
_client: QdrantClient | None = None
_POINT_NAMESPACE = uuid.UUID("6f1c9a52-6b7e-4d8e-9a43-2f6f0a1b9c11")
PAYLOAD_INDEXES = ("invoice_id", "source_type", "vendor", "language")


def client() -> QdrantClient:
    global _client
    if _client is None:
        url = get_settings().qdrant_url
        _client = QdrantClient(location=":memory:") if url == ":memory:" else QdrantClient(url=url, timeout=10)
    return _client


def ensure_collection() -> bool:
    """Create the collection for the current embedding model if missing. Returns True when it was created."""
    settings = get_settings()
    name = settings.collection_name
    if client().collection_exists(name):
        size = client().get_collection(name).config.params.vectors.size
        if size != settings.embedding_dim:
            raise RuntimeError(f"Qdrant collection {name} holds {size}-number vectors but EMBEDDING_DIM is "
                               f"{settings.embedding_dim}; fix EMBEDDING_DIM or delete the collection")
        return False
    client().create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=settings.embedding_dim, distance=qm.Distance.COSINE),
    )
    for field in PAYLOAD_INDEXES:
        client().create_payload_index(name, field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
    log.info("Created Qdrant collection %s (%s, %d dimensions)", name, settings.embedding_model,
             settings.embedding_dim)
    return True


def point_id(invoice_id: str, source_type: str, index: int) -> str:
    """Deterministic ids make re-indexing idempotent (same chunk -> same point, overwritten)."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{invoice_id}:{source_type}:{index}"))


def _filter(invoice_id: str | None = None, source_type: str | None = None, vendor: str | None = None):
    must = []
    if invoice_id:
        must.append(qm.FieldCondition(key="invoice_id", match=qm.MatchValue(value=invoice_id)))
    if source_type:
        must.append(qm.FieldCondition(key="source_type", match=qm.MatchValue(value=source_type)))
    if vendor:
        must.append(qm.FieldCondition(key="vendor", match=qm.MatchValue(value=vendor)))
    return qm.Filter(must=must) if must else None


def delete_points(invoice_id: str, source_type: str | None = None) -> None:
    client().delete(
        collection_name=get_settings().collection_name,
        points_selector=qm.FilterSelector(filter=_filter(invoice_id, source_type)),
        wait=True,
    )


def upsert(points: list[tuple[str, list[float], dict[str, Any]]]) -> None:
    if not points:
        return
    client().upsert(
        collection_name=get_settings().collection_name,
        points=[qm.PointStruct(id=pid, vector=vec, payload=payload) for pid, vec, payload in points],
        wait=True,
    )


def search(
    vector: list[float],
    limit: int,
    invoice_id: str | None = None,
    source_type: str | None = None,
    vendor: str | None = None,
) -> list[dict[str, Any]]:
    result = client().query_points(
        collection_name=get_settings().collection_name,
        query=vector,
        limit=limit,
        query_filter=_filter(invoice_id, source_type, vendor),
        with_payload=True,
    )
    return [{"score": float(p.score), **(p.payload or {})} for p in result.points]


def count() -> int:
    return client().count(get_settings().collection_name, exact=True).count


def ping() -> bool:
    try:
        client().get_collections()
        return True
    except Exception:  # noqa: BLE001
        return False
