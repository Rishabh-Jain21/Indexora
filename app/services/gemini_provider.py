from collections.abc import AsyncIterator

from google import genai
from google.genai import types

from app.schemas.conversation import Message


class GeminiProvider:
    def __init__(self, api_key: str, model_name: str):
        self.model_name = model_name

        self._client = genai.Client(api_key=api_key)
        self.client = self._client.aio

    async def generate_answer(
        self,
        question: str,
        context: str,
    ) -> str:
        response = await self.client.models.generate_content(
            model=self.model_name,
            contents=f"Context:\n{context}\n\nQuestion:\n{question}",
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a document question-answering assistant. "
                    "Answer using only the provided context. "
                    "If the context does not contain the answer, "
                    "clearly say that the information is not available "
                    "in the uploaded documents. Do not invent facts."
                )
            ),
        )

        if not response.text:
            raise ValueError("Gemini returned an empty response.")

        return response.text

    async def rewrite_question(
        self,
        question: str,
        conversation_history: list[Message],
    ) -> str:
        history = "\n".join(
            f"{message.role}: {message.content}" for message in conversation_history
        )

        response = await self.client.models.generate_content(
            model=self.model_name,
            contents=(
                f"Conversation history:\n{history}\n\nFollow-up question:\n{question}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You rewrite follow-up questions into standalone "
                    "questions suitable for semantic document retrieval. "
                    "Use the conversation history to resolve references "
                    "such as 'it', 'they', or 'that'. "
                    "Preserve the original intent. "
                    "Return only the rewritten question, without explanations. "
                    "If the question is already standalone, return it unchanged."
                )
            ),
        )

        if not response.text:
            raise ValueError("Gemini returned an empty rewritten question.")

        return response.text.strip()

    async def stream_answer(
        self,
        question: str,
        context: str,
        conversation_history: list[Message],
    ) -> AsyncIterator[str]:
        history = "\n".join(
            f"{message.role}: {message.content}" for message in conversation_history
        )

        response = await self.client.models.generate_content_stream(
            model=self.model_name,
            contents=(
                f"Conversation history:\n{history}\n\n"
                f"Document context:\n{context}\n\n"
                f"Question:\n{question}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a document question-answering assistant. "
                    "Answer using only the provided document context. "
                    "Use conversation history to understand follow-up questions, "
                    "but do not treat previous assistant responses as factual "
                    "evidence when the document context does not support them. "
                    "If the answer is not available in the documents, "
                    "clearly say so. Do not invent facts."
                )
            ),
        )

        async for chunk in response:
            if chunk.text:
                yield chunk.text

    async def close(self) -> None:
        await self.client.aclose()
        self._client.close()
