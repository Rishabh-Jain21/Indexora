from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.db.models import DocumentStatus


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_extension: str
    content_type: str
    file_size: int
    status: DocumentStatus
    page_count: int | None
    chunk_count: int | None
    metadata: dict[str, str] = Field(
        validation_alias="metadata_",
    )
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class DocumentSearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    n_results: int = Field(default=5, ge=1, le=20)


class RetrievedChunk(BaseModel):
    text: str
    metadata: dict
    distance: float


class DocumentSearchResponse(BaseModel):
    results: list[RetrievedChunk]


class AnswerSource(BaseModel):
    source_id: int
    filename: str
    page_number: int
    chunk_index: int
    distance: float


class DocumentAnswerResponse(BaseModel):
    answer: str
    sources: list[AnswerSource]
