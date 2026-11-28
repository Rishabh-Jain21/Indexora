import pytest

from app.db.models import Document, DocumentStatus
from app.repositories.document_repository import DocumentRepository


def create_document(
    document_id: str,
    filename: str = "sample.pdf",
) -> Document:
    return Document(
        id=document_id,
        filename=filename,
        stored_filename=f"{document_id}.pdf",
        file_extension=".pdf",
        content_type="application/pdf",
        file_size=100,
        status=DocumentStatus.PENDING,
        metadata_={},
    )


@pytest.mark.asyncio
async def test_create_document(test_db_session):
    repository = DocumentRepository(test_db_session)
    document = create_document("doc-1")

    await repository.create(document)
    await test_db_session.commit()

    saved_document = await repository.get_by_id("doc-1")

    assert saved_document is not None
    assert saved_document.id == "doc-1"
    assert saved_document.filename == "sample.pdf"


@pytest.mark.asyncio
async def test_get_document_by_id(test_db_session):
    repository = DocumentRepository(test_db_session)

    document = create_document("doc-1")
    test_db_session.add(document)
    await test_db_session.commit()

    result = await repository.get_by_id("doc-1")

    assert result is not None
    assert result.id == "doc-1"


@pytest.mark.asyncio
async def test_get_document_by_id_returns_none_when_missing(
    test_db_session,
):
    repository = DocumentRepository(test_db_session)

    result = await repository.get_by_id("missing-id")

    assert result is None


@pytest.mark.asyncio
async def test_get_all_documents(test_db_session):
    repository = DocumentRepository(test_db_session)

    test_db_session.add_all(
        [
            create_document("doc-1", "first.pdf"),
            create_document("doc-2", "second.pdf"),
            create_document("doc-3", "third.pdf"),
        ]
    )
    await test_db_session.commit()

    documents = await repository.get_all(
        offset=0,
        limit=20,
    )

    assert len(documents) == 3
    assert {document.id for document in documents} == {
        "doc-1",
        "doc-2",
        "doc-3",
    }


@pytest.mark.asyncio
async def test_get_all_documents_with_pagination(test_db_session):
    repository = DocumentRepository(test_db_session)

    test_db_session.add_all(
        [
            create_document("doc-1"),
            create_document("doc-2"),
            create_document("doc-3"),
        ]
    )
    await test_db_session.commit()

    documents = await repository.get_all(
        offset=1,
        limit=1,
    )

    assert len(documents) == 1


@pytest.mark.asyncio
async def test_update_document(test_db_session):
    repository = DocumentRepository(test_db_session)

    document = create_document("doc-1")
    test_db_session.add(document)
    await test_db_session.commit()

    document.status = DocumentStatus.COMPLETED
    document.page_count = 5
    document.chunk_count = 10

    await repository.update(document)
    await test_db_session.commit()

    updated_document = await repository.get_by_id("doc-1")

    assert updated_document.status == DocumentStatus.COMPLETED
    assert updated_document.page_count == 5
    assert updated_document.chunk_count == 10


@pytest.mark.asyncio
async def test_delete_document(test_db_session):
    repository = DocumentRepository(test_db_session)

    document = create_document("doc-1")
    test_db_session.add(document)
    await test_db_session.commit()

    await repository.delete(document)
    await test_db_session.commit()

    deleted_document = await repository.get_by_id("doc-1")

    assert deleted_document is None


@pytest.mark.asyncio
async def test_rollback_discards_uncommitted_changes(test_db_session):
    repository = DocumentRepository(test_db_session)

    document = create_document("doc-1")
    await repository.create(document)
    await test_db_session.rollback()

    result = await repository.get_by_id("doc-1")

    assert result is None
