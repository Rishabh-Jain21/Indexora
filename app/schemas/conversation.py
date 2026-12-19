from datetime import UTC, datetime
from uuid import UUID

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: str
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sources: list[dict] = Field(default_factory=list)


class Conversation(BaseModel):
    id: UUID
    title: str
    messages: list[Message] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ConversationCreateRequest(BaseModel):
    first_message: str = Field(min_length=1, max_length=10000)


class ConversationMessageRequest(BaseModel):
    question: str = Field(min_length=1, max_length=10000)
