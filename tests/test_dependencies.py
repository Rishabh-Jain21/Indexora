from types import SimpleNamespace
from unittest.mock import Mock

from app import dependencies
from app.db.vector_database import VectorDatabase
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_repository import VectorRepository
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingProvider
from app.services.file_storage import FileStorage


def test_get_document_repository():
    session = Mock()

    result = dependencies.get_document_repository(session)

    assert isinstance(result, DocumentRepository)
    assert result.session is session


def test_get_file_storage(monkeypatch):
    storage = Mock(spec=FileStorage)
    monkeypatch.setattr(dependencies, "FileStorage", Mock(return_value=storage))

    result = dependencies.get_file_storage()

    assert result is storage


def test_get_embedding_provider():
    provider = Mock(spec=EmbeddingProvider)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(embedding_provider=provider))
    )

    assert dependencies.get_embedding_provider(request) is provider


def test_get_llm_provider():
    provider = Mock()
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(llm_provider=provider))
    )

    assert dependencies.get_llm_provider(request) is provider


def test_get_llm_provider_when_not_configured():
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(llm_provider=None))
    )

    assert dependencies.get_llm_provider(request) is None


def test_get_vector_database():
    database = Mock(spec=VectorDatabase)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(vector_database=database))
    )

    assert dependencies.get_vector_database(request) is database


def test_get_vector_repository():
    database = Mock()
    database.collection = Mock()

    result = dependencies.get_vector_repository(database)

    assert isinstance(result, VectorRepository)


def test_get_document_service():
    repository = Mock(spec=DocumentRepository)
    file_storage = Mock(spec=FileStorage)
    embedding_provider = Mock(spec=EmbeddingProvider)
    vector_repository = Mock(spec=VectorRepository)
    llm_provider = Mock()

    result = dependencies.get_document_service(
        repository,
        file_storage,
        embedding_provider,
        vector_repository,
        llm_provider,
    )

    assert isinstance(result, DocumentService)
    assert result.repository is repository
    assert result.file_storage is file_storage
    assert result.embedding_provider is embedding_provider
    assert result.vector_repository is vector_repository
    assert result.llm_provider is llm_provider
