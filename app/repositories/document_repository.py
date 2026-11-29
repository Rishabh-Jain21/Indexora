from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.enums import DocumentStatus
from app.db.models import Document


class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.flush()
        return document

    async def get_by_id(self, document_id: str) -> Document | None:
        result = await self.session.execute(
            select(Document).where(Document.id == document_id)
        )
        return result.scalar_one_or_none()

    async def get_all(
        self,
        offset: int = 0,
        limit: int = 20,
    ) -> list[Document]:
        result = await self.session.execute(
            select(Document)
            .order_by(Document.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def update(self, document: Document) -> Document:
        await self.session.flush()
        return document

    async def delete(self, document: Document) -> None:
        await self.session.delete(document)
        await self.session.flush()

    async def get_document_summary(self) -> dict[str, int]:
        result = await self.session.execute(
            select(
                func.count(Document.id).label("total"),
                func.count()
                .filter(Document.status == DocumentStatus.COMPLETED)
                .label("completed"),
                func.count()
                .filter(Document.status == DocumentStatus.PROCESSING)
                .label("processing"),
                func.count()
                .filter(Document.status == DocumentStatus.FAILED)
                .label("failed"),
            )
        )

        row = result.one()

        return {
            "total": row.total,
            "completed": row.completed,
            "processing": row.processing,
            "failed": row.failed,
        }
