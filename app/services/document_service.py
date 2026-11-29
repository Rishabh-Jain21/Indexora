from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.exceptions import (
    DocumentAlreadyProcessingError,
    DocumentNotFoundError,
    LLMUnavailableError,
    ValidationError,
)
from app.db.models import Document, DocumentStatus
from app.repositories.document_repository import DocumentRepository
from app.repositories.vector_repository import VectorRepository
from app.services.embedding_service import EmbeddingProvider
from app.services.file_storage import FileStorage
from app.services.llm_service import LLMProvider
from app.services.pdf_extractor import extract_text_from_pdf
from app.services.text_chunker import chunk_pages


class DocumentService:
    def __init__(
        self,
        repository: DocumentRepository,
        file_storage: FileStorage,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        llm_provider: LLMProvider | None,
    ):
        self.repository = repository
        self.file_storage = file_storage
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.llm_provider = llm_provider

    async def create_document(
        self,
        *,
        filename: str,
        stored_filename: str,
        file_extension: str,
        content_type: str,
        file_size: int,
        metadata: dict[str, str] | None = None,
    ) -> Document:
        document = Document(
            filename=filename,
            stored_filename=stored_filename,
            file_extension=file_extension,
            content_type=content_type,
            file_size=file_size,
            status=DocumentStatus.PENDING,
            metadata_=metadata or {},
        )

        try:
            await self.repository.create(document)
            await self.repository.session.commit()
            return document
        except Exception:
            await self.repository.session.rollback()
            raise

    async def get_document(self, document_id: str) -> Document:
        document = await self.repository.get_by_id(document_id)

        if not document:
            raise DocumentNotFoundError("Document not found")

        return document

    async def list_documents(
        self,
        offset: int = 0,
        limit: int = 20,
    ) -> list[Document]:
        return await self.repository.get_all(offset=offset, limit=limit)

    async def update_status(
        self,
        document: Document,
        status: DocumentStatus,
    ) -> Document:
        try:
            document.status = status
            await self.repository.update(document)
            await self.repository.session.commit()
            return document
        except Exception:
            await self.repository.session.rollback()
            raise

    async def delete_document(self, document: Document) -> None:
        await self.repository.delete(document)
        await self.repository.session.commit()

        await run_in_threadpool(
            self.vector_repository.delete_document_chunks,
            document.id,
        )
        self.file_storage.delete(document.stored_filename)

    async def upload_document(self, file: UploadFile) -> Document:
        # 1. Validate the uploaded PDF
        await self.validate_upload(file)

        # 2. Save PDF to local storage
        stored_filename, _, file_size = await self.file_storage.save(file)

        try:
            # 3. Create document record in the database
            document = await self.create_document(
                filename=file.filename,  # type: ignore
                stored_filename=stored_filename,
                file_extension=".pdf",
                content_type=file.content_type,  # type: ignore
                file_size=file_size,
            )

            return document

        except Exception:
            # 4. Remove saved PDF if database operation fails
            self.file_storage.delete(stored_filename)
            raise

    async def validate_upload(self, file: UploadFile) -> None:
        if not file:
            raise ValidationError("No file uploaded")

        # Validate filename and extension
        if not file.filename:
            raise ValidationError("Filename is required")

        if not file.filename.lower().endswith(".pdf"):
            raise ValidationError("Only PDF files are supported")

        # Validate MIME type
        if file.content_type != "application/pdf":
            raise ValidationError("Invalid content type. Only PDF files are supported")

        # Validate file size
        if file.size is not None and file.size > settings.max_upload_size:
            raise ValidationError("File exceeds the maximum allowed size of 10 MB")

        # Validate PDF signature
        file_header = await file.read(5)

        # Reset file position so subsequent operations can read from the beginning
        await file.seek(0)

        if file_header != b"%PDF-":
            raise ValidationError("Invalid PDF file")

    async def process_document(self, document_id: str) -> Document:
        document = await self.repository.get_by_id(document_id)

        if not document:
            raise DocumentNotFoundError("Document not found")

        if document.status == DocumentStatus.COMPLETED:
            return document

        if document.status == DocumentStatus.PROCESSING:
            raise DocumentAlreadyProcessingError("Document is already being processed")

        try:
            document.status = DocumentStatus.PROCESSING
            await self.repository.update(document)
            await self.repository.session.commit()

            file_path = self.file_storage.upload_dir / document.stored_filename

            pages = await run_in_threadpool(
                extract_text_from_pdf,
                str(file_path),
            )
            chunks = chunk_pages(pages)
            embeddings = await self.embedding_provider.embed(
                [chunk["text"] for chunk in chunks]
            )
            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    "Number of embeddings does not match number of chunks."
                )
            await run_in_threadpool(
                self.vector_repository.add_chunks,
                document.id,
                document.filename,
                chunks,
                embeddings,
            )
            document.page_count = len(pages)
            document.chunk_count = len(chunks)
            document.status = DocumentStatus.COMPLETED
            document.error_message = None

            await self.repository.update(document)
            await self.repository.session.commit()

            return document

        except Exception:
            await self.repository.session.rollback()

            document = await self.repository.get_by_id(document_id)

            if document is not None:
                document.status = DocumentStatus.FAILED
                document.error_message = "Document processing failed. Please try again."

                await self.repository.update(document)
                await self.repository.session.commit()

            raise

    async def search_documents(
        self,
        question: str,
        n_results: int = 5,
    ) -> list[dict]:

        if not question.strip():
            raise ValidationError("Question cannot be empty")

        embeddings = await self.embedding_provider.embed([question])

        results = await run_in_threadpool(
            self.vector_repository.search_chunks,
            embeddings[0],
            n_results,
        )

        return results

    async def answer_question(
        self,
        question: str,
        n_results: int = 5,
    ) -> dict:

        if self.llm_provider is None:
            raise LLMUnavailableError(
                "Question answering is unavailable because no LLM provider is configured."
            )

        # 1. Retrieve relevant chunks from ChromaDB
        chunks = await self.search_documents(
            question=question,
            n_results=n_results,
        )

        # 2. Handle cases where no relevant chunks are found
        if not chunks:
            return {
                "answer": "I couldn't find relevant information in the uploaded documents.",
                "sources": [],
            }

        # 3. Build context and attach source identifiers
        context_parts = []
        sources = []

        for index, chunk in enumerate(chunks, start=1):
            metadata = chunk["metadata"]

            source = {
                "source_id": index,
                "filename": metadata["filename"],
                "page_number": metadata["page_number"],
                "chunk_index": metadata["chunk_index"],
                "distance": chunk["distance"],
            }

            sources.append(source)

            context_parts.append(
                f"[Source {index}]\n"
                f"Filename: {source['filename']}\n"
                f"Page: {source['page_number']}\n"
                f"Content:\n{chunk['text']}"
            )

        context = "\n\n".join(context_parts)

        # 4. Generate an answer using the LLM provider
        answer = await self.llm_provider.generate_answer(
            question=question,
            context=context,
        )

        # 5. Return the answer along with its source references
        return {
            "answer": answer,
            "sources": sources,
        }

    async def get_document_summary(self) -> dict[str, int]:
        return await self.repository.get_document_summary()
