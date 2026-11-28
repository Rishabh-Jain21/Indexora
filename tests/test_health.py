from unittest.mock import AsyncMock, Mock

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app


@pytest.fixture
def health_components():
    app.state.vector_database = Mock()
    app.state.vector_database.check_health.return_value = True

    app.state.embedding_provider = Mock()
    app.state.embedding_provider.check_health.return_value = True

    app.state.llm_provider = Mock()

    return app.state


@pytest.mark.asyncio
async def test_health_check_healthy(monkeypatch, health_components):
    monkeypatch.setattr(
        "app.main.check_database_health",
        AsyncMock(return_value=True),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "components": {
            "database": "healthy",
            "vector_database": "healthy",
            "embedding_provider": "healthy",
            "llm": "configured",
        },
    }


@pytest.mark.asyncio
async def test_health_check_degraded_without_llm(
    monkeypatch,
    health_components,
):
    health_components.llm_provider = None

    monkeypatch.setattr(
        "app.main.check_database_health",
        AsyncMock(return_value=True),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "degraded"
    assert data["components"]["llm"] == "not_configured"


@pytest.mark.asyncio
async def test_health_check_unhealthy_database(
    monkeypatch,
    health_components,
):
    monkeypatch.setattr(
        "app.main.check_database_health",
        AsyncMock(return_value=False),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "unhealthy"
    assert data["components"]["database"] == "unhealthy"


@pytest.mark.asyncio
async def test_health_check_unhealthy_vector_database(
    monkeypatch,
    health_components,
):
    health_components.vector_database.check_health.return_value = False

    monkeypatch.setattr(
        "app.main.check_database_health",
        AsyncMock(return_value=True),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "unhealthy"
    assert data["components"]["vector_database"] == "unhealthy"


@pytest.mark.asyncio
async def test_health_check_unhealthy_embedding_provider(
    monkeypatch,
    health_components,
):
    health_components.embedding_provider.check_health.return_value = False

    monkeypatch.setattr(
        "app.main.check_database_health",
        AsyncMock(return_value=True),
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "unhealthy"
    assert data["components"]["embedding_provider"] == "unhealthy"
