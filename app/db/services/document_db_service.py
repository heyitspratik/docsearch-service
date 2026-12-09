"""Queries on document_master and document_chunk."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.constants import DocumentStatus
from app.db.models import DocumentChunk, DocumentMaster
from app.schemas.response import ReadyDocument


class DocumentDBService:
    """Reads and writes ``document_master`` rows. No business rules here."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_document(
        self,
        *,
        uuid: UUID,
        user_uuid: str,
        filename: str,
        mime_type: str,
        size_bytes: int,
        storage_key: str,
        content_hash: str,
    ) -> DocumentMaster:
        """Insert a new document with status ``queued``.

        Flushes so the row gets its ``id``; the request's session commits it.
        Runs in a savepoint, so a failed insert undoes only this row.

        Raises:
            IntegrityError: The user already has a live document with this hash.
        """
        document = DocumentMaster(
            uuid=uuid,
            user_uuid=user_uuid,
            filename=filename,
            mime_type=mime_type,
            size_bytes=size_bytes,
            storage_key=storage_key,
            content_hash=content_hash,
        )
        async with self.session.begin_nested():
            self.session.add(document)
        return document

    async def get_live_by_hash(
        self, user_uuid: str, content_hash: str
    ) -> DocumentMaster | None:
        """The user's document with these exact bytes, unless failed or deleted."""
        result = await self.session.execute(
            select(DocumentMaster).where(
                DocumentMaster.user_uuid == user_uuid,
                DocumentMaster.content_hash == content_hash,
                DocumentMaster.status.not_in(
                    [DocumentStatus.FAILED, DocumentStatus.DELETED]
                ),
            )
        )
        return result.scalar_one_or_none()

    async def list_documents(self, user_uuid: str) -> Sequence[DocumentMaster]:
        """A user's documents, newest first. Deleted ones are left out."""
        result = await self.session.execute(
            select(DocumentMaster)
            .where(
                DocumentMaster.user_uuid == user_uuid,
                DocumentMaster.status != DocumentStatus.DELETED,
            )
            .order_by(DocumentMaster.created_at.desc(), DocumentMaster.id.desc())
        )
        return result.scalars().all()

    async def get_document(
        self, user_uuid: str, document_uuid: UUID
    ) -> DocumentMaster | None:
        """One document, only if this user owns it and it is not deleted."""
        result = await self.session.execute(
            select(DocumentMaster).where(
                DocumentMaster.uuid == document_uuid,
                DocumentMaster.user_uuid == user_uuid,
                DocumentMaster.status != DocumentStatus.DELETED,
            )
        )
        return result.scalar_one_or_none()

    async def list_live_uuids(
        self, user_uuid: str, document_uuids: Sequence[UUID]
    ) -> set[UUID]:
        """Which of these documents the user owns and has not deleted."""
        result = await self.session.execute(
            select(DocumentMaster.uuid).where(
                DocumentMaster.user_uuid == user_uuid,
                DocumentMaster.uuid.in_(document_uuids),
                DocumentMaster.status != DocumentStatus.DELETED,
            )
        )
        return set(result.scalars())

    async def list_ready(
        self, user_uuid: str, document_uuids: Sequence[UUID] | None = None
    ) -> list[tuple[UUID, datetime]]:
        """The user's ``ready`` documents as (uuid, updated_at), limited if given."""
        query = select(DocumentMaster.uuid, DocumentMaster.updated_at).where(
            DocumentMaster.user_uuid == user_uuid,
            DocumentMaster.status == DocumentStatus.READY,
        )
        if document_uuids:
            query = query.where(DocumentMaster.uuid.in_(document_uuids))
        result = await self.session.execute(query)
        return [(row.uuid, row.updated_at) for row in result]

    async def list_all_ready(
        self, changed_since: datetime | None = None
    ) -> list[ReadyDocument]:
        """Every user's ``ready`` documents, oldest first; for re-indexing.

        Plain columns, not ORM objects, so a second call sees fresh
        ``updated_at`` values. With ``changed_since``, only documents updated at
        or after it.
        """
        query = select(
            DocumentMaster.id,
            DocumentMaster.uuid,
            DocumentMaster.user_uuid,
            DocumentMaster.filename,
            DocumentMaster.updated_at,
        ).where(DocumentMaster.status == DocumentStatus.READY)
        if changed_since is not None:
            query = query.where(DocumentMaster.updated_at >= changed_since)
        result = await self.session.execute(query.order_by(DocumentMaster.id))
        return [
            ReadyDocument(
                id=row.id,
                uuid=row.uuid,
                user_uuid=row.user_uuid,
                filename=row.filename,
                updated_at=row.updated_at,
            )
            for row in result
        ]

    async def list_stuck_queued(self, minutes: int) -> list[UUID]:
        """Documents still ``queued`` ``minutes`` after their last update, oldest first.

        Compared with the database clock, so worker and database clocks may differ.
        """
        result = await self.session.execute(
            select(DocumentMaster.uuid)
            .where(
                DocumentMaster.status == DocumentStatus.QUEUED,
                DocumentMaster.updated_at < func.now() - timedelta(minutes=minutes),
            )
            .order_by(DocumentMaster.updated_at)
        )
        return list(result.scalars())

    async def update_document(self, document_uuid: UUID, **values: Any) -> bool:
        """Set columns on a document, unless it was deleted meanwhile.

        Returns:
            False when the document is deleted (or gone), so nothing changed.
        """
        result = await self.session.execute(
            update(DocumentMaster)
            .where(
                DocumentMaster.uuid == document_uuid,
                DocumentMaster.status != DocumentStatus.DELETED,
            )
            .values(**values)
        )
        return bool(result.rowcount)  # type: ignore[attr-defined]

    async def replace_chunks(
        self, document_id: int, chunks: list[DocumentChunk]
    ) -> None:
        """Delete a document's chunk rows and insert ``chunks`` in their place."""
        await self.delete_chunks(document_id)
        self.session.add_all(chunks)
        await self.session.flush()

    async def delete_chunks(self, document_id: int) -> None:
        """Delete every chunk row of a document. None at all is fine."""
        await self.session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
