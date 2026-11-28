from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.db.vector_database import VectorDatabase
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_repository import VectorRepository
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingProvider
from app.services.file_storage import FileStorage
from app.services.llm_service import LLMProvider


def get_document_repository(
    session: Annotated[AsyncSession, Depends(get_db)],
) -> DocumentRepository:
    return DocumentRepository(session)


def get_file_storage() -> FileStorage:
    return FileStorage()


def get_embedding_provider(request: Request) -> EmbeddingProvider:
    return request.app.state.embedding_provider


def get_llm_provider(request: Request) -> LLMProvider | None:
    return request.app.state.llm_provider


def get_vector_database(request: Request) -> VectorDatabase:
    return request.app.state.vector_database


def get_vector_repository(
    vector_database: Annotated[
        VectorDatabase,
        Depends(get_vector_database),
    ],
) -> VectorRepository:
    return VectorRepository(vector_database)


def get_document_service(
    repository: Annotated[
        DocumentRepository,
        Depends(get_document_repository),
    ],
    file_storage: Annotated[
        FileStorage,
        Depends(get_file_storage),
    ],
    embedding_provider: Annotated[
        EmbeddingProvider,
        Depends(get_embedding_provider),
    ],
    vector_repository: Annotated[
        VectorRepository,
        Depends(get_vector_repository),
    ],
    llm_provider: Annotated[
        LLMProvider | None,
        Depends(get_llm_provider),
    ],
) -> DocumentService:
    return DocumentService(
        repository,
        file_storage,
        embedding_provider,
        vector_repository,
        llm_provider,
    )
