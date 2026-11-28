from unittest.mock import AsyncMock, MagicMock

import pytest

from app.services.document_service import DocumentService


@pytest.fixture
def mock_repository():
    repository = MagicMock()
    repository.session = AsyncMock()
    repository.create = AsyncMock()
    repository.get_by_id = AsyncMock()
    repository.get_all = AsyncMock()
    repository.update = AsyncMock()
    repository.delete = AsyncMock()
    return repository


@pytest.fixture
def mock_file_storage(tmp_path):
    storage = MagicMock()
    storage.upload_dir = tmp_path
    storage.save = AsyncMock()
    storage.delete = MagicMock()
    return storage


@pytest.fixture
def mock_embedding_provider():
    provider = MagicMock()
    provider.embed = AsyncMock()
    return provider


@pytest.fixture
def mock_vector_repository():
    return MagicMock()


@pytest.fixture
def mock_llm_provider():
    provider = MagicMock()
    provider.generate_answer = AsyncMock()
    return provider


@pytest.fixture
def document_service(
    mock_repository,
    mock_file_storage,
    mock_embedding_provider,
    mock_vector_repository,
    mock_llm_provider,
):
    return DocumentService(
        repository=mock_repository,
        file_storage=mock_file_storage,
        embedding_provider=mock_embedding_provider,
        vector_repository=mock_vector_repository,
        llm_provider=mock_llm_provider,
    )


from collections.abc import AsyncGenerator

import pytest_asyncio
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db.models import Base


@pytest_asyncio.fixture
async def test_db_session() -> AsyncGenerator[AsyncSession]:
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    test_session_factory = async_sessionmaker(
        bind=test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )

    async with test_engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    async with test_session_factory() as session:
        yield session

    async with test_engine.begin() as connection:
        await connection.run_sync(Base.metadata.drop_all)

    await test_engine.dispose()
