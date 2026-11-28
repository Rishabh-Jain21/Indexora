import chromadb
from chromadb.errors import ChromaError


class VectorDatabase:
    def __init__(self, persist_directory: str = "./data/chroma"):
        self.client = chromadb.PersistentClient(path=persist_directory)

        self.collection = self.client.get_or_create_collection(
            name="document_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def check_health(self) -> bool:
        try:
            self.collection.count()
            return True
        except ChromaError:
            return False
