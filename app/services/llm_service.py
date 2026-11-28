from typing import Protocol


class LLMProvider(Protocol):
    async def generate_answer(
        self,
        question: str,
        context: str,
    ) -> str: ...
