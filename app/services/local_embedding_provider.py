import asyncio

from sentence_transformers import SentenceTransformer

from app.core.config import settings


class LocalEmbeddingProvider:
    def __init__(
        self,
        model_name: str = settings.embedding_model,
    ):
        self.model = SentenceTransformer(model_name)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = await asyncio.to_thread(
            self.model.encode,
            texts,
            convert_to_numpy=True,
        )

        return embeddings.tolist()

    def check_health(self) -> bool:
        return self.model is not None
