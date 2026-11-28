from unittest.mock import MagicMock, patch

from chromadb.errors import ChromaError

from app.db.vector_database import VectorDatabase


@patch("app.db.vector_database.chromadb.PersistentClient")
def test_vector_database_initialization(mock_client_class, tmp_path):
    mock_client = MagicMock()
    mock_collection = MagicMock()

    mock_client_class.return_value = mock_client
    mock_client.get_or_create_collection.return_value = mock_collection

    database = VectorDatabase(persist_directory=str(tmp_path / "chroma"))

    mock_client_class.assert_called_once_with(path=str(tmp_path / "chroma"))

    mock_client.get_or_create_collection.assert_called_once_with(
        name="document_chunks",
        metadata={"hnsw:space": "cosine"},
    )

    assert database.client is mock_client
    assert database.collection is mock_collection


@patch("app.db.vector_database.chromadb.PersistentClient")
def test_check_health_returns_true(mock_client_class):
    mock_client = MagicMock()
    mock_collection = MagicMock()

    mock_client_class.return_value = mock_client
    mock_client.get_or_create_collection.return_value = mock_collection

    database = VectorDatabase()

    mock_collection.count.return_value = 5

    assert database.check_health() is True

    mock_collection.count.assert_called_once()


@patch("app.db.vector_database.chromadb.PersistentClient")
def test_check_health_returns_true_when_collection_is_empty(
    mock_client_class,
):
    mock_client = MagicMock()
    mock_collection = MagicMock()

    mock_client_class.return_value = mock_client
    mock_client.get_or_create_collection.return_value = mock_collection

    database = VectorDatabase()

    mock_collection.count.return_value = 0

    assert database.check_health() is True


@patch("app.db.vector_database.chromadb.PersistentClient")
def test_check_health_returns_false_on_chroma_error(
    mock_client_class,
):
    mock_client = MagicMock()
    mock_collection = MagicMock()

    mock_client_class.return_value = mock_client
    mock_client.get_or_create_collection.return_value = mock_collection

    database = VectorDatabase()

    mock_collection.count.side_effect = ChromaError("ChromaDB unavailable")

    assert database.check_health() is False
