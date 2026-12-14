"""Request bodies for the agent's HTTP API (validated by FastAPI/Pydantic)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class ProcessRequest(BaseModel):
    file_name: str = Field(description="name of a file inside the incoming folder")


class Correction(BaseModel):
    field_name: str = Field(description="header field (e.g. total_amount) or line field (e.g. unit_price)")
    corrected_value: str | None
    line_number: int | None = Field(default=None, description="required for line fields, empty for header fields")
    comment: str | None = None


class CorrectionsRequest(BaseModel):
    corrected_by: str = Field(min_length=1, max_length=128)
    corrections: list[Correction] = Field(min_length=1)
    revalidate: bool = True


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    invoice_id: str | None = Field(default=None, description="optional: answer only from this invoice (audit id)")
    invoice_no: str | None = Field(default=None, description="optional: answer only from this invoice number")


class AssistantRequest(BaseModel):
    """A question for the Google ADK Invoice Assistant about one invoice (POST /invoices/{id}/assistant)."""
    question: str = Field(min_length=3, max_length=1000)
