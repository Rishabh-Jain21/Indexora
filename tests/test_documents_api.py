from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.core.exceptions import DocumentNotFoundError, LLMUnavailableError
from app.db.models import DocumentStatus
from app.dependencies import get_document_service
from app.main import app


def sample_document():
    return {
        "id": "doc-123",
        "filename": "sample.pdf",
        "stored_filename": "stored-file.pdf",
        "file_extension": ".pdf",
        "content_type": "application/pdf",
        "file_size": 100,
        "status": DocumentStatus.PENDING,
        "page_count": None,
        "chunk_count": None,
        "metadata_": {},
        "error_message": None,
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }


@pytest.fixture
def mock_document_service():
    service = MagicMock()

    service.list_documents = AsyncMock()
    service.get_document = AsyncMock()
    service.upload_document = AsyncMock()
    service.process_document = AsyncMock()
    service.search_documents = AsyncMock()
    service.answer_question = AsyncMock()
    service.delete_document = AsyncMock()

    return service


@pytest_asyncio.fixture
async def client(mock_document_service):
    app.dependency_overrides[get_document_service] = lambda: mock_document_service

    transport = ASGITransport(
        app=app,
        raise_app_exceptions=False,
    )

    async with AsyncClient(
        transport=transport,
        base_url="http://test",
    ) as test_client:
        yield test_client

    app.dependency_overrides.clear()


# --------------------------------------------------
# List documents
# --------------------------------------------------


@pytest.mark.asyncio
async def test_list_documents(client, mock_document_service):
    mock_document_service.list_documents.return_value = [sample_document()]

    response = await client.get("/api/v1/documents/")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["filename"] == "sample.pdf"

    mock_document_service.list_documents.assert_awaited_once_with(
        offset=0,
        limit=20,
    )


@pytest.mark.asyncio
async def test_list_documents_with_pagination(client, mock_document_service):
    mock_document_service.list_documents.return_value = []

    response = await client.get("/api/v1/documents/?offset=10&limit=5")

    assert response.status_code == 200

    mock_document_service.list_documents.assert_awaited_once_with(
        offset=10,
        limit=5,
    )


@pytest.mark.asyncio
async def test_list_documents_rejects_invalid_pagination(client):
    response = await client.get("/api/v1/documents/?offset=-1")

    assert response.status_code == 422


# --------------------------------------------------
# Get document
# --------------------------------------------------


@pytest.mark.asyncio
async def test_get_document(client, mock_document_service):
    mock_document_service.get_document.return_value = sample_document()

    response = await client.get("/api/v1/documents/doc-123")

    assert response.status_code == 200
    assert response.json()["id"] == "doc-123"


@pytest.mark.asyncio
async def test_get_document_not_found(client, mock_document_service):
    mock_document_service.get_document.side_effect = DocumentNotFoundError(
        "Document not found"
    )

    response = await client.get("/api/v1/documents/missing-id")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}


# --------------------------------------------------
# Upload document
# --------------------------------------------------


@pytest.mark.asyncio
async def test_upload_document(client, mock_document_service):
    mock_document_service.upload_document.return_value = sample_document()

    response = await client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.pdf",
                b"%PDF- sample content",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201
    assert response.json()["filename"] == "sample.pdf"

    mock_document_service.upload_document.assert_awaited_once()


@pytest.mark.asyncio
async def test_upload_document_requires_file(client):
    response = await client.post("/api/v1/documents/upload")

    assert response.status_code == 422


# --------------------------------------------------
# Process document
# --------------------------------------------------


@pytest.mark.asyncio
async def test_process_document(client, mock_document_service):
    document = sample_document()
    document["status"] = DocumentStatus.COMPLETED
    document["page_count"] = 2
    document["chunk_count"] = 5

    mock_document_service.process_document.return_value = document

    response = await client.post("/api/v1/documents/doc-123/process")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["page_count"] == 2

    mock_document_service.process_document.assert_awaited_once_with("doc-123")


# --------------------------------------------------
# Search documents
# --------------------------------------------------


@pytest.mark.asyncio
async def test_search_documents(client, mock_document_service):
    mock_document_service.search_documents.return_value = [
        {
            "text": "Sample document content",
            "metadata": {
                "filename": "sample.pdf",
                "page_number": 1,
                "chunk_index": 0,
            },
            "distance": 0.2,
        }
    ]

    response = await client.post(
        "/api/v1/documents/search",
        json={
            "question": "What is this document about?",
            "n_results": 5,
        },
    )

    assert response.status_code == 200
    assert len(response.json()["results"]) == 1
    assert response.json()["results"][0]["text"] == ("Sample document content")


@pytest.mark.asyncio
async def test_search_documents_rejects_empty_question(client):
    response = await client.post(
        "/api/v1/documents/search",
        json={
            "question": "",
            "n_results": 5,
        },
    )

    assert response.status_code == 422


# --------------------------------------------------
# Ask question
# --------------------------------------------------


@pytest.mark.asyncio
async def test_ask_question(client, mock_document_service):
    mock_document_service.answer_question.return_value = {
        "answer": "Python is a programming language.",
        "sources": [
            {
                "source_id": 1,
                "filename": "python.pdf",
                "page_number": 2,
                "chunk_index": 0,
                "distance": 0.15,
            }
        ],
    }

    response = await client.post(
        "/api/v1/documents/ask",
        json={
            "question": "What is Python?",
            "n_results": 5,
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == ("Python is a programming language.")
    assert len(response.json()["sources"]) == 1


@pytest.mark.asyncio
async def test_ask_question_when_llm_unavailable(
    client,
    mock_document_service,
):
    mock_document_service.answer_question.side_effect = LLMUnavailableError(
        "LLM provider unavailable"
    )

    response = await client.post(
        "/api/v1/documents/ask",
        json={
            "question": "What is Python?",
        },
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "LLM provider unavailable"}


# --------------------------------------------------
# Delete document
# --------------------------------------------------


@pytest.mark.asyncio
async def test_delete_document(client, mock_document_service):
    mock_document_service.get_document.return_value = sample_document()

    response = await client.delete("/api/v1/documents/doc-123")

    assert response.status_code == 204
    assert response.content == b""

    mock_document_service.get_document.assert_awaited_once_with("doc-123")
    mock_document_service.delete_document.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_document_not_found(
    client,
    mock_document_service,
):
    mock_document_service.get_document.side_effect = DocumentNotFoundError(
        "Document not found"
    )

    response = await client.delete("/api/v1/documents/missing-id")

    assert response.status_code == 404
    assert response.json() == {"detail": "Document not found"}
