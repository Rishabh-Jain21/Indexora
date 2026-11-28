from unittest.mock import MagicMock

import numpy as np

from app.repositories.vector_repository import VectorRepository


def create_repository():
    vector_database = MagicMock()
    repository = VectorRepository(vector_database)
    return repository, vector_database.collection


def test_add_chunks():
    repository, collection = create_repository()

    chunks = [
        {
            "text": "First chunk",
            "page_number": 1,
            "chunk_index": 0,
        },
        {
            "text": "Second chunk",
            "page_number": 2,
            "chunk_index": 1,
        },
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    repository.add_chunks(
        document_id="doc-123",
        filename="sample.pdf",
        chunks=chunks,
        embeddings=embeddings,
    )

    collection.upsert.assert_called_once()

    call_kwargs = collection.upsert.call_args.kwargs

    assert call_kwargs["ids"] == ["doc-123_0", "doc-123_1"]
    assert call_kwargs["documents"] == [
        "First chunk",
        "Second chunk",
    ]

    assert call_kwargs["metadatas"] == [
        {
            "document_id": "doc-123",
            "filename": "sample.pdf",
            "page_number": 1,
            "chunk_index": 0,
        },
        {
            "document_id": "doc-123",
            "filename": "sample.pdf",
            "page_number": 2,
            "chunk_index": 1,
        },
    ]

    assert isinstance(call_kwargs["embeddings"], np.ndarray)
    assert call_kwargs["embeddings"].dtype == np.float32
    np.testing.assert_array_equal(
        call_kwargs["embeddings"],
        np.asarray(embeddings, dtype=np.float32),
    )


def test_add_chunks_with_empty_list():
    repository, collection = create_repository()

    repository.add_chunks(
        document_id="doc-123",
        filename="sample.pdf",
        chunks=[],
        embeddings=[],
    )

    collection.upsert.assert_called_once()

    call_kwargs = collection.upsert.call_args.kwargs

    assert call_kwargs["ids"] == []
    assert call_kwargs["documents"] == []
    assert call_kwargs["metadatas"] == []
    assert call_kwargs["embeddings"].shape == (0,)


def test_search_chunks():
    repository, collection = create_repository()

    collection.query.return_value = {
        "ids": [["doc-123_0", "doc-123_1"]],
        "documents": [["First chunk", "Second chunk"]],
        "metadatas": [
            [
                {
                    "document_id": "doc-123",
                    "filename": "sample.pdf",
                    "page_number": 1,
                    "chunk_index": 0,
                },
                {
                    "document_id": "doc-123",
                    "filename": "sample.pdf",
                    "page_number": 2,
                    "chunk_index": 1,
                },
            ]
        ],
        "distances": [[0.1, 0.2]],
    }

    result = repository.search_chunks(
        query_embedding=[0.1, 0.2, 0.3],
        n_results=2,
    )

    assert len(result) == 2

    assert result[0] == {
        "text": "First chunk",
        "metadata": {
            "document_id": "doc-123",
            "filename": "sample.pdf",
            "page_number": 1,
            "chunk_index": 0,
        },
        "distance": 0.1,
    }

    assert result[1]["text"] == "Second chunk"
    assert result[1]["distance"] == 0.2

    collection.query.assert_called_once_with(
        query_embeddings=[[0.1, 0.2, 0.3]],
        n_results=2,
        include=["documents", "metadatas", "distances"],
    )


def test_search_chunks_returns_empty_list():
    repository, collection = create_repository()

    collection.query.return_value = {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }

    result = repository.search_chunks(
        query_embedding=[0.1, 0.2],
    )

    assert result == []


def test_delete_document_chunks():
    repository, collection = create_repository()

    repository.delete_document_chunks("doc-123")

    collection.delete.assert_called_once_with(where={"document_id": "doc-123"})
