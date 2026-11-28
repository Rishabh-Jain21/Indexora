from typing import TypedDict

import numpy as np
from chromadb.api.types import Metadata

from app.db.vector_database import VectorDatabase


class ChunkMetadata(TypedDict):
    document_id: str
    filename: str
    page_number: int
    chunk_index: int


class VectorRepository:
    def __init__(self, vector_database: VectorDatabase):
        self.collection = vector_database.collection

    def add_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[dict],
        embeddings: list[list[float]],
    ) -> None:

        ids = [f"{document_id}_{chunk['chunk_index']}" for chunk in chunks]

        documents = [chunk["text"] for chunk in chunks]

        metadatas: list[Metadata] = [
            {
                "document_id": document_id,
                "filename": filename,
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
            }
            for chunk in chunks
        ]
        embedding_array = np.asarray(embeddings, dtype=np.float32)
        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embedding_array,
            metadatas=metadatas,
        )

    def search_chunks(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []

        for i in range(len(results["ids"][0])):
            chunks.append(
                {
                    "text": results["documents"][0][i],  # type: ignore
                    "metadata": results["metadatas"][0][i],  # type: ignore
                    "distance": results["distances"][0][i],  # type: ignore
                }
            )

        return chunks

    def delete_document_chunks(self, document_id: str) -> None:
        self.collection.delete(where={"document_id": document_id})
