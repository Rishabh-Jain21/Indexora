from collections.abc import AsyncIterator
from typing import Protocol

from app.schemas.conversation import Message


class LLMProvider(Protocol):
    async def generate_answer(
        self,
        question: str,
        context: str,
    ) -> str: ...

    async def rewrite_question(
        self,
        question: str,
        conversation_history: list[Message],
    ) -> str: ...

    def stream_answer(
        self,
        question: str,
        context: str,
        conversation_history: list[Message],
    ) -> AsyncIterator[str]: ...
