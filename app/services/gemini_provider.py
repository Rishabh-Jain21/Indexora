from google import genai
from google.genai import types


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
            contents=(f"Context:\n{context}\n\nQuestion:\n{question}"),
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

    async def close(self) -> None:
        await self.client.aclose()
        self._client.close()
