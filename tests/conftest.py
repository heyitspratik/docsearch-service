"""Shared test fixtures."""

import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pymongo import AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.application import Application
from app.clients.mongo.client import MongoDocument
from app.constants import Environment
from app.settings import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings for a service with no external dependencies.

    ``_env_file=None`` keeps the suite independent of a developer's local
    .env, so tests do not pass or fail depending on the machine.
    """
    return Settings(
        _env_file=None,
        APP_NAME="Test Service",
        APP_VERSION="0.0.0-test",
        APP_ENVIRONMENT=Environment.TEST,
        DB_ENABLED=False,
        REDIS_ENABLED=False,
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    """An application instance wired from the test settings."""
    return Application.get_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    """HTTP client driving the app in-process, with the lifespan running.

    The real lifespan runs, so startup bugs surface here rather than in
    production.
    """
    async with (
        app.router.lifespan_context(app),
        AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as http_client,
    ):
        yield http_client


@pytest.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """A real Postgres session whose work is rolled back when the test ends.

    CI provides Postgres with migrations applied; locally the test is skipped
    unless the ``DB_*`` variables point at a migrated database.
    """
    engine = create_async_engine(Settings().db_dsn)
    try:
        connection = await engine.connect()
    except Exception as e:
        await engine.dispose()
        if os.environ.get("CI"):
            raise
        pytest.skip(f"Postgres not reachable ({e.__class__.__name__}); set DB_*")
    transaction = await connection.begin()
    # Commits inside a test end a savepoint; the outer rollback still undoes them.
    session = AsyncSession(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    try:
        yield session
    finally:
        await session.close()
        await transaction.rollback()
        await connection.close()
        await engine.dispose()


@pytest.fixture
async def mongo_db() -> AsyncIterator[AsyncDatabase[MongoDocument]]:
    """A throwaway MongoDB database, dropped when the test ends.

    Skipped unless the ``MONGO_*`` variables point at a running MongoDB.
    """
    settings = Settings()
    client: AsyncMongoClient[MongoDocument] = AsyncMongoClient(
        settings.mongo_dsn,
        serverSelectionTimeoutMS=1000,
        tz_aware=True,
        uuidRepresentation="standard",
    )
    try:
        # Needs a login, unlike ping, so missing credentials skip too.
        await client.list_database_names()
    except Exception as e:
        await client.close()
        pytest.skip(f"MongoDB not reachable ({e.__class__.__name__}); set MONGO_*")
    name = f"test_{uuid4().hex[:12]}"
    try:
        yield client[name]
    finally:
        await client.drop_database(name)
        await client.close()
