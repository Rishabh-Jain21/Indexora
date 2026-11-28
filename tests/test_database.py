from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.db import database


@pytest.fixture
async def temporary_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    yield engine

    await engine.dispose()


@pytest.mark.asyncio
async def test_create_tables(monkeypatch, temporary_engine):
    monkeypatch.setattr(database, "engine", temporary_engine)

    await database.create_tables()

    async with temporary_engine.connect() as connection:
        table_names = await connection.run_sync(
            lambda sync_connection: inspect(sync_connection).get_table_names()
        )

    assert "documents" in table_names


@pytest.mark.asyncio
async def test_get_db(monkeypatch, temporary_engine):
    session_factory = async_sessionmaker(
        bind=temporary_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    monkeypatch.setattr(database, "AsyncSessionLocal", session_factory)

    generator = database.get_db()
    session = await anext(generator)

    assert isinstance(session, AsyncSession)

    await generator.aclose()


@pytest.mark.asyncio
async def test_check_database_health_success(
    monkeypatch,
    temporary_engine,
):
    monkeypatch.setattr(database, "engine", temporary_engine)

    result = await database.check_database_health()

    assert result is True


@pytest.mark.asyncio
async def test_check_database_health_failure(monkeypatch):
    connection = MagicMock()
    connection.__aenter__ = AsyncMock(
        side_effect=OperationalError(
            "SELECT 1",
            {},
            Exception("Database unavailable"),
        )
    )
    connection.__aexit__ = AsyncMock(return_value=False)

    engine_mock = MagicMock()
    engine_mock.connect.return_value = connection

    monkeypatch.setattr(database, "engine", engine_mock)

    result = await database.check_database_health()

    assert result is False
